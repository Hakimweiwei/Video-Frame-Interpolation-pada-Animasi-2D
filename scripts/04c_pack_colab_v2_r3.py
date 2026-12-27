"""Rebuild filtered Train crops and the SDR R3 Colab bundle."""
import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

audit = importlib.import_module("scripts.04e_export_val1200_and_crop_audit")
OUT = ROOT / "06_CHECKPOINTS/colab_v2_r3"
V2 = ROOT / "04_TRIPLETS/v2"
VAL = ROOT / "05_PATCHES_576_V2/val_1080p"
VAL_CSV = "val_manifest_v2.csv"
CENSUS = ROOT / "09_FIGURES/eda_v2_calib/corpus_color_hdr_census.csv"
TRAIN_CSV = "train_v2_r3_crops_manifest.csv"
TAR_NAME = "vfi_colab_v2_r3.tar"
CROP = 576
GRID = 12
CORE = 456
TRAIN_DIR = ROOT / "05_PATCHES_576_V2/train"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    frozen = json.loads((V2 / "split_manifest_v2.json").read_text(encoding="utf-8-sig"))
    source = V2 / "train_triplets_v2.csv"
    if sha(source) != frozen["files_sha256"][source.name]:
        raise ValueError("Frozen train manifest changed")
    rows = [r for r in read(source) if "MotionAsymmetry" not in r["rejection_reason"]]
    colors = {r["clip_id"]: r for r in read(CENSUS)}
    if len(rows) != 44590 or len({r["triplet_id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected or duplicate Train IDs")
    if len({r["clip_id"] for r in rows}) != 3592:
        raise ValueError("Unexpected Train clip count")
    for r in rows:
        color = colors[r["clip_id"]]
        if (r["split"] != "train" or color["split"] != "train"
                or r["Series_Group_ID"] != color["franchise"] or r["video_path"] != color["path"]
                or color["status"] != "ok" or not color["color_policy"].startswith("sdr_")):
            raise ValueError(f"Ineligible Train row: {r['triplet_id']}")
    val = read(VAL / VAL_CSV)
    val_source = V2 / "val_triplets_v2.csv"
    if sha(val_source) != frozen["files_sha256"][val_source.name]:
        raise ValueError("Frozen validation manifest changed")
    val_anchor = {r["triplet_id"]: r for r in read(val_source)}
    cases = {r["triplet_id"] for r in val}
    if len(val) != 1200 or len(cases) != len(val) or not cases <= val_anchor.keys():
        raise ValueError("Val-1200 is not a unique subset of frozen Val")
    for r in val:
        anchor = val_anchor[r["triplet_id"]]
        if any(r[k] != anchor[k] for k in ("clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C")):
            raise ValueError(f"Val-1200 frame identity mismatch: {r['triplet_id']}")
        if not colors[r["clip_id"]]["color_policy"].startswith("sdr_"):
            raise ValueError(f"Ineligible Val row: {r['triplet_id']}")
    return rows, val, colors


def window_means(plane, width):
    cell = GRID // 2
    height, length = (size // cell for size in plane.shape)
    grid = plane[:height * cell, :length * cell].reshape(height, cell, length, cell).mean((1, 3))
    sat = cv2.integral(grid.astype(np.float32))
    n = width // GRID
    return (sat[n:, n:] - sat[:-n, n:] - sat[n:, :-n] + sat[:-n, :-n]) / (n*n)


def repeated_after_pan(a, b, c):
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in (a, b, c)]
    inset = 36
    for source, target in zip(gray, gray[1:]):
        (dx, dy), response = cv2.phaseCorrelate(source.astype(np.float32), target.astype(np.float32))
        if response < .25 or not np.isfinite((dx, dy)).all() or max(abs(dx), abs(dy)) > 32:
            continue
        x, y = round(dx), round(dy)
        target_core = target[inset:-inset, inset:-inset]
        source_core = source[inset-y:CORE-inset-y, inset-x:CORE-inset-x]
        if cv2.absdiff(source_core, target_core).mean() < .75:
            return True
    return False


def active_window(a, b, c, t_pts=0.5):
    height, width = a.shape[:2]
    if min(height, width) < CROP:
        raise ValueError("Source smaller than crop")
    if not 0 < t_pts < 1:
        raise ValueError("t_pts must be between 0 and 1")
    ga, gb, gc = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY),
                            (width // 2, height // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
                  for frame in (a, b, c)]
    ab, bc, ac = np.abs(ga-gb), np.abs(gb-gc), np.abs(ga-gc)
    w_ab, w_bc = max(2*t_pts, .2), max(2*(1-t_pts), .2)
    # Express half-resolution Sobel magnitude in units of a 510-level gradient.
    edge = cv2.magnitude(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)) / 510
    strong = (edge > .18).astype(np.float32)
    planes = (ab, bc, ac, edge, strong, ab*strong, bc*strong, gb-.5*(ga+gc))

    def evaluate(size):
        u, v, ac_mean, edge_mean, density, ea, eb, spike = (window_means(p, size) for p in planes)
        low = np.minimum(u/w_ab, v/w_bc)
        high = np.maximum(u/w_ab, v/w_bc)
        edge_low = np.minimum(ea/w_ab, eb/w_bc) / np.maximum(density, 1e-8)
        edge_high = np.maximum(ea/w_ab, eb/w_bc) / np.maximum(density, 1e-8)
        keep = ((low >= 2) & (high <= 2.4*low) & (ac_mean >= .70*np.maximum(u, v))
                & (edge_mean >= .045) & (density >= .035) & (edge_low >= 3.5)
                & (edge_high <= 2.4*edge_low) & (np.abs(spike) <= 22))
        return keep, low*edge_mean*(.5+5*density)

    keep, score = evaluate(CROP)
    core_keep, _ = evaluate(CORE)
    inset = (CROP - CORE) // 2
    offset = inset // GRID
    ny, nx = keep.shape
    keep &= core_keep[offset:offset+ny, offset:offset+nx]
    yy, xx = np.nonzero(keep)
    ordered = np.argsort(-score[yy, xx], kind="stable")
    finalists = []
    for index in ordered:
        x, y = int(xx[index])*GRID, int(yy[index])*GRID
        if any((CROP - min(CROP, abs(x-px))) * (CROP - min(CROP, abs(y-py)))
               > 2*CROP*CROP/3 for px, py in finalists):
            continue
        # Seven 64-pixel tiles along each axis fit inside the shared core.
        u, v, delta = [p[(y+inset+4)//2:(y+inset+4)//2+224,
                         (x+inset+4)//2:(x+inset+4)//2+224].reshape(7, 32, 7, 32).mean((1, 3))
                       for p in (ab, bc, ac)]
        active = delta >= 3
        if active.any() and max(np.mean((u[active] < 1) & (v[active] > 5)),
                                np.mean((v[active] < 1) & (u[active] > 5))) > .35:
            continue
        finalists.append((x, y))
        core = np.s_[y+inset:y+inset+CORE, x+inset:x+inset+CORE]
        cab, cbc, ratio = audit.pan_aligned_mae_and_ratio(a[core], b[core], c[core], t_pts)
        if min(cab, cbc) >= 2 and ratio <= 3.2 and not repeated_after_pan(a[core], b[core], c[core]):
            return x, y
        if len(finalists) == 3:
            break
    return None


def decode(color, frames):
    safe = (ROOT / "02_CLIPS_APPROVED/clips").resolve()
    path = (ROOT / color["path"]).resolve()
    if not path.is_relative_to(safe) or path.suffix.lower() != ".mp4":
        raise ValueError("Invalid approved clip path")
    width, height = int(color["width"]), int(color["height"])
    range_in = "full" if color["color_range"] == "pc" else "limited"
    selector = "+".join(f"eq(n\\,{frame})" for frame in frames)
    vf = (f"select={selector},zscale=matrix=709:matrixin=709:rangein={range_in}:range=full:"
          "dither=error_diffusion,format=yuv444p,scale=in_color_matrix=bt709:in_range=full:"
          "out_range=full,format=rgb24")
    with subprocess.Popen(
        [audit.resolve_ffmpeg(), "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1",
         "-i", str(path), "-map", "0:v:0", "-vf", vf, "-fps_mode", "passthrough",
         "-frames:v", str(len(frames)), "-an", "-sn", "-c:v", "rawvideo", "-threads:v", "1",
         "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            size = height * width * 3
            for index in frames:
                frame = proc.stdout.read(size)
                if len(frame) != size:
                    raise ValueError(f"Frame identity/count mismatch: {color['clip_id']}")
                yield index, np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
            if proc.wait(timeout=30):
                raise ValueError(f"FFmpeg failed: {color['clip_id']}")
        finally:
            if proc.poll() is None:
                proc.kill()


def frame_indices(row):
    return tuple(int(row[f"idx_{letter}"]) for letter in "ABC")


def encoded_core_valid(payload, t_pts):
    inset = (CROP - CORE) // 2
    decoded = []
    for rel, content in payload:
        patch = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if patch is None or patch.shape != (CROP, CROP, 3):
            raise ValueError(f"Invalid encoded crop: {rel}")
        decoded.append(cv2.cvtColor(patch[inset:inset+CORE, inset:inset+CORE], cv2.COLOR_BGR2RGB))
    a, b, c = decoded
    if any(np.array_equal(u, v) for u, v in ((a, b), (b, c), (a, c))):
        return False
    cab, cbc, ratio = audit.pan_aligned_mae_and_ratio(a, b, c, t_pts)
    return min(cab, cbc) >= 2 and ratio <= 3.2 and not repeated_after_pan(a, b, c)


def clip_crops(job):
    rows, color = job
    waiting = defaultdict(list)
    uses = Counter()
    results = []
    for row in rows:
        indices = frame_indices(row)
        waiting[max(indices)].append((row, indices))
        uses.update(indices)
    frames = {}
    for index, image in decode(color, sorted(uses)):
        frames[index] = image
        for row, indices in waiting[index]:
            images = [frames[i] for i in indices]
            for i in indices:
                uses[i] -= 1
                if uses[i] == 0:
                    del frames[i]
            xy = active_window(*images, float(row["t_pts"]))
            if xy is None:
                continue
            x, y = xy
            triplet_id = row["triplet_id"]
            if not re.fullmatch(r"CLIP_\d+_T\d+", triplet_id):
                raise ValueError(f"Invalid triplet ID {triplet_id}")
            record = {k: row[k] for k in ("triplet_id", "clip_id", "Series_Group_ID", "stratum_v2", "t_pts")}
            record.update(x0=x, y0=y, crop_size=CROP, shared_core=CORE)
            payload = []
            for letter, image in zip("ABC", images):
                rel = f"05_PATCHES_576_V2/train/{triplet_id}_{letter}.webp"
                record[f"rel_{letter}"] = rel
                buffer = io.BytesIO()
                Image.fromarray(image[y:y+CROP, x:x+CROP]).save(buffer, "WEBP", quality=92, method=0)
                content = buffer.getvalue()
                payload.append((rel, content))
            if encoded_core_valid(payload, float(row["t_pts"])):
                results.append((record, payload))

    return results


def add_bytes(archive, name, payload):
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


def add_sources(archive, val):
    allowed = {(VAL / VAL_CSV).relative_to(ROOT).as_posix()}
    allowed |= {r[f"frame_{key}_rel"] for r in val for key in "ABC"}
    if len(allowed) != 3*len(val)+1 or any(not (ROOT / rel).resolve().is_relative_to(VAL.resolve()) for rel in allowed):
        raise ValueError("Validation allowlist mismatch")
    allowed.update({
        "04_TRIPLETS/v2/train_triplets_v2.csv", "04_TRIPLETS/v2/val_triplets_v2.csv",
        "04_TRIPLETS/v2/derived_train_val_strata_v2.csv", "06_CHECKPOINTS/pretrained/flownet.pkl",
        "08_VISUAL_COMPARISON/stage_a_gate/dists_metric.py", "scripts/config.py",
        "scripts/05_train_rife_v2_r3.py",
    })
    for directory in ("model", "scripts/vfi_v2"):
        allowed.update(p.relative_to(ROOT).as_posix() for p in (ROOT / directory).glob("*.py"))
    if not (ROOT / "scripts/__init__.py").is_file():
        add_bytes(archive, "scripts/__init__.py", b'"""RIFE training scripts."""\n')
    else:
        allowed.add("scripts/__init__.py")
    for rel in sorted(allowed):
        path = ROOT / rel
        if (path.name in {"test_triplets.csv", "test_triplets_v2.csv"}
                or path.suffix.lower() not in {".py", ".csv", ".pkl", ".webp"} or not path.is_file()):
            raise ValueError(f"Unsafe/missing archive entry: {rel}")
        archive.add(path, arcname=rel, recursive=False)


def recheck_clip(job):
    rows, _ = job
    results = []
    for row in rows:
        payload = [(row[f"rel_{letter}"], (TRAIN_DIR / f"{row['triplet_id']}_{letter}.webp").read_bytes())
                   for letter in "ABC"]
        if encoded_core_valid(payload, float(row["t_pts"])):
            results.append((row, payload))
    return results


def pack(workers, recheck_encoded=False):
    start = time.monotonic()
    cv2.setNumThreads(1)
    train, val, colors = inputs()
    clips = defaultdict(list)
    for row in train:
        clips[row["clip_id"]].append(row)
    jobs = [(rows, colors[clip_id]) for clip_id, rows in sorted(clips.items())]
    OUT.mkdir(parents=True, exist_ok=True)
    archive_path = OUT / TAR_NAME
    manifest_path = OUT / TRAIN_CSV
    summary_path = OUT / "colab_v2_r3_bundle_manifest.json"
    source = train
    worker = clip_crops
    if recheck_encoded:
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        source = read(manifest_path)
        source_ids = {r["triplet_id"] for r in train}
        ids = {r["triplet_id"] for r in source}
        if (previous.get("crop_shared_core") != CORE
                or previous.get("sobel_gradient_scale") != 510
                or sha(manifest_path) != previous["train_crop_manifest_sha256"]
                or len(source) != len(ids) or not ids <= source_ids):
            raise ValueError("Recheck requires the matching clean crop manifest and files")
        clips = defaultdict(list)
        for row in source:
            expected_dir = TRAIN_DIR.relative_to(ROOT).as_posix()
            if any(row[f"rel_{letter}"] != f"{expected_dir}/{row['triplet_id']}_{letter}.webp" for letter in "ABC"):
                raise ValueError("Unexpected cached crop filename")
            clips[row["clip_id"]].append(row)
        jobs = [(rows, colors[clip_id]) for clip_id, rows in sorted(clips.items())]
        worker = recheck_clip
    with tempfile.TemporaryDirectory(dir=OUT, prefix="crop_rebuild_") as tmp:
        stage = Path(tmp)
        staged_archive, staged_csv, staged_summary = (stage / p.name for p in (
            archive_path, manifest_path, summary_path))
        staged_train = stage / "train"
        staged_train.mkdir()
        retained = Counter()
        with staged_archive.open("xb") as file:
            with tarfile.open(fileobj=file, mode="w|", bufsize=1024 * 1024) as archive:
                buffer = io.StringIO(newline="")
                writer = None
                count = 0
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    processed = 0
                    for first in range(0, len(jobs), workers):
                        group = jobs[first:first + workers]
                        for results in pool.map(worker, group):
                            for record, payload in results:
                                if writer is None:
                                    writer = csv.DictWriter(buffer, fieldnames=list(record))
                                    writer.writeheader()
                                writer.writerow(record)
                                for rel, content in payload:
                                    add_bytes(archive, rel, content)
                                    staged_file = staged_train / Path(rel).name
                                    if recheck_encoded:
                                        os.link(TRAIN_DIR / staged_file.name, staged_file)
                                    else:
                                        staged_file.write_bytes(content)
                                retained[record["clip_id"]] += 1
                                count += 1
                        processed += sum(len(rows) for rows, _ in group)
                        if first % (workers * 25) == 0:
                            print(f"{processed}/{len(source)} checked, {count} retained | "
                                  f"{time.monotonic()-start:.0f}s", flush=True)
                if not count:
                    raise ValueError("No crops passed")
                csv_bytes = buffer.getvalue().encode("utf-8")
                add_bytes(archive, manifest_path.relative_to(ROOT).as_posix(), csv_bytes)
                add_sources(archive, val)
        staged_csv.write_bytes(csv_bytes)
        summary = {
            "sha256": sha(staged_archive), "bytes": staged_archive.stat().st_size,
            "train_triplets": count, "train_clips": len(retained), "val_triplets": len(val),
            "train_candidates": len(train), "train_rejected": len(train) - count,
            "train_multi_t": sum(abs(float(r["t_pts"]) - .5) > .02 for r in read(staged_csv)),
            "crop_shared_core": CORE, "sobel_gradient_scale": 510, "encoded_pan_checked": True,
            "val_manifest": (VAL / VAL_CSV).relative_to(ROOT).as_posix(),
            "test_leakage": 0, "hdr_clips": 0, "crop_size": CROP, "webp_quality": 92,
            "train_crop_manifest_sha256": sha(staged_csv),
        }
        staged_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        publish(stage, ((staged_train, TRAIN_DIR), (staged_archive, archive_path),
                        (staged_csv, manifest_path), (staged_summary, summary_path)))
        print(json.dumps(summary, indent=2), flush=True)


def publish(stage, updates):
    if TRAIN_DIR.resolve() != TRAIN_DIR or (
        TRAIN_DIR.exists() and any(not p.is_file() or p.suffix != ".webp" for p in TRAIN_DIR.iterdir())
    ):
        raise ValueError("Train crop destination contains unexpected content")
    upload = ROOT / "12_UPLOAD_KE_GOOGLE_DRIVE/VFI_Animasi_2D"
    if upload.is_dir():
        for index, (source, dest) in enumerate(updates[1:]):
            if dest.name not in {TAR_NAME, "colab_v2_r3_bundle_manifest.json"}:
                continue
            alias = stage / f"upload-{index}"
            os.link(source, alias)
            updates += ((alias, upload / dest.name),)
    backups = []
    installed = []
    try:
        for index, (source, dest) in enumerate(updates):
            if dest.exists():
                backup = stage / f"previous-{index}"
                os.replace(dest, backup)
                backups.append((backup, dest))
            os.replace(source, dest)
            installed.append((dest, source))
    except BaseException:
        for dest, source in reversed(installed):
            os.replace(dest, source)
        for backup, dest in reversed(backups):
            os.replace(backup, dest)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--recheck-encoded", action="store_true",
                        help="Recheck and package the existing clean crops without decoding source videos")
    args = parser.parse_args()
    pack(args.workers, args.recheck_encoded)
