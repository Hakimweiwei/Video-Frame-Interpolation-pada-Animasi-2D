"""Produksi dataset Train bersih v3: triplet A/B/C 576x576 berbasis karakter (step-1 + step-2 on-2s).

Filter per triplet memakai ulang gerbang v4 dari ``04f_pilot_triplet_filter_20.py`` (deteksi karakter,
framing, gerak non-rigid, flow, segmentasi opsional). Skrip ini menambahkan:
  * validasi sumber zero-leakage (SHA-256 manifest Train + sensus warna SDR 1080p);
  * decode klip penuh BT.709 dalam satu pipe ffmpeg;
  * penggalian kandidat step=1 (t, t+1, t+2) dan step=2 (t, t+2, t+4) untuk adegan on-2s;
  * output ``train/<Series_Group_ID>/<clip_id>/<triplet_id>_{A,B,C}.webp``, checkpoint per klip
    (``clip_progress.jsonl``) untuk ``--resume``, manifest CSV, dan lembar audit visual per anime.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = Path("04_TRIPLETS/v2/train_triplets_v2.csv")
SPLIT_MANIFEST = Path("04_TRIPLETS/v2/split_manifest_v2.json")
CENSUS_CSV = Path("09_FIGURES/eda_v2_calib/corpus_color_hdr_census.csv")
SDR_PREFIX = "sdr_bt709_"  # same policy prefix as 04f.read_train_manifest
CLIPS_DIR = Path("02_CLIPS_APPROVED/clips")
DEFAULT_OUTPUT = ROOT / "05_PATCHES_576_V3_CLEAN"
PROGRESS_NAME = "clip_progress.jsonl"
MANIFEST_NAME = "train_v3_clean_manifest.csv"
OUTPUT_MARKERS = (PROGRESS_NAME, MANIFEST_NAME)
MANIFEST_EVERY = 25
DEFAULT_MIN_GAP = 4         # frames between C of one triplet and A of the next inside a clip

# Cheap pre-filters on 160x90 thumbnails, applied before the full (expensive) v4 assessment.
THUMB_SIZE = (160, 90)
MIN_THUMB_STEP = 2.5        # mean abs gray difference per step of a candidate triplet
HOLD_THUMB = 3.5            # adjacent pair below this counts as an on-2s / on-3s hold
MAX_HSV_STEP = 0.65         # hard scene cut between triplet frames
MAX_HSV_SKIPPED = 0.60      # hard cut on any adjacent pair inside a step-2 window
STEP2_REASONS = ("hold_", "rigid_pan_", "rigid_inlier_", "flow_rigid_", "flow_static_",
                 "thin_or_static_core_", "motion_asymmetry", "flow_asymmetry", "fg_hold_",
                 "fg_motion_asymmetry")

MANIFEST_COLUMNS = [
    "triplet_id", "clip_id", "Series_Group_ID", "step", "idx_A", "idx_B", "idx_C", "x0", "y0", "crop_size",
    "rel_A", "rel_B", "rel_C", "tracks_considered", "box_bridge", "min_box_coverage", "min_box_containment",
    "deform_mae_ab", "deform_mae_bc", "flow_nr_p75_ab", "flow_nr_p75_bc", "core_flow_p50_ab",
    "core_flow_p50_bc", "core_solid_ab", "core_solid_bc", "flow_asym_p50", "flow_asym_solid", "seg_status",
]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pilot = _load_module("pilot_triplet_filter_v4", ROOT / "scripts/04f_pilot_triplet_filter_20.py")
CROP = pilot.CROP
DEVICES = pilot.DEVICES


def resolve_ffmpeg():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return _load_module("val1200_audit_04e", ROOT / "scripts/04e_export_val1200_and_crop_audit.py").resolve_ffmpeg()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


# ---------------------------------------------------------------------------------------------- sources
def load_eligible_train_clips(root=ROOT):
    """Train clips that pass the frozen-manifest hash and the SDR 1080p colour census.

    Returns ``(clips, rejected)``: clips sorted by (Series_Group_ID, clip_id), and ``{clip_id: reason}``.
    """
    root = Path(root)
    manifest = json.loads((root / SPLIT_MANIFEST).read_text(encoding="utf-8"))
    expected = manifest.get("files_sha256", {}).get(TRAIN_CSV.name)
    actual = sha256_file(root / TRAIN_CSV)
    if not expected or actual != expected:
        raise ValueError(f"SHA-256 {TRAIN_CSV.name} tidak cocok dengan {SPLIT_MANIFEST.name}: {actual} != {expected}")
    census_expected = manifest.get("source_sha256", {}).get(CENSUS_CSV.as_posix())
    if census_expected is not None:
        census_actual = sha256_file(root / CENSUS_CSV)
        if census_actual != census_expected:
            raise ValueError(f"SHA-256 {CENSUS_CSV.name} tidak cocok dengan {SPLIT_MANIFEST.name}: "
                             f"{census_actual} != {census_expected}")
    census = {row["clip_id"]: row for row in read_csv(root / CENSUS_CSV)}
    safe_dir = (root / CLIPS_DIR).resolve()

    per_clip = {}
    rejected = {}
    for row in read_csv(root / TRAIN_CSV):
        clip_id = row["clip_id"]
        if clip_id in rejected:
            continue
        reason = None
        if row.get("split") != "train" or not row.get("color_policy_v2", "").startswith(SDR_PREFIX):
            reason = "manifest_not_train_sdr"
        elif clip_id in per_clip:
            if (row["Series_Group_ID"], row["video_path"]) != (per_clip[clip_id]["Series_Group_ID"],
                                                              per_clip[clip_id]["path"]):
                reason = "manifest_inconsistent"
            else:
                continue
        if reason is None:
            color = census.get(clip_id)
            if color is None:
                reason = "missing_census"
            elif color["split"] != "train":
                reason = "census_not_train"
            elif color["status"] != "ok":
                reason = "census_status"
            elif not color["color_policy"].startswith(SDR_PREFIX):
                reason = "not_sdr"
            elif (color["width"], color["height"]) != ("1920", "1080"):
                reason = "not_1080p"
            elif row["Series_Group_ID"] != color["franchise"]:
                reason = "franchise_mismatch"
            elif row["video_path"] != color["path"]:
                reason = "path_mismatch"
            else:
                path = (root / color["path"]).resolve()
                if not path.is_relative_to(safe_dir) or path.suffix.lower() != ".mp4":
                    reason = "path_outside_clips"
                elif not path.is_file():
                    reason = "missing_file"
        if reason:
            rejected[clip_id] = reason
            per_clip.pop(clip_id, None)
            continue
        per_clip[clip_id] = {"clip_id": clip_id, "Series_Group_ID": row["Series_Group_ID"],
                             "path": color["path"], "abs_path": str((root / color["path"]).resolve()),
                             "color_range": color["color_range"], "width": 1920, "height": 1080}
    clips = sorted(per_clip.values(), key=lambda c: (c["Series_Group_ID"], c["clip_id"]))
    return clips, rejected


# ---------------------------------------------------------------------------------------------- decode
def decode_clip_bt709(clip, ffmpeg=None, root=ROOT):
    """Decode every frame of an approved clip in one ffmpeg pipe (BT.709, full-range RGB24)."""
    safe_dir = (Path(root) / CLIPS_DIR).resolve()
    path = Path(clip["abs_path"]).resolve()
    if not path.is_relative_to(safe_dir) or path.suffix.lower() != ".mp4":
        raise ValueError(f"Invalid approved clip path: {path}")
    width, height = int(clip["width"]), int(clip["height"])
    range_in = "full" if clip.get("color_range") == "pc" else "limited"
    vf = (f"zscale=matrix=709:matrixin=709:rangein={range_in}:range=full:dither=error_diffusion,"
          "format=yuv444p,scale=in_color_matrix=bt709:in_range=full:out_range=full,format=rgb24")
    cmd = [ffmpeg or resolve_ffmpeg(), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", vf,
           "-fps_mode", "passthrough", "-an", "-sn", "-c:v", "rawvideo", "-pix_fmt", "rgb24",
           "-f", "rawvideo", "pipe:1"]
    size = width * height * 3
    frames = []
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            while True:
                chunk = proc.stdout.read(size)
                if not chunk:
                    break
                if len(chunk) != size:
                    raise ValueError(f"Frame terpotong ({len(chunk)}/{size} B) pada {clip['clip_id']}")
                frames.append(np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3))
            err = proc.stderr.read().decode("utf-8", "replace").strip()
            if proc.wait(timeout=60):
                raise ValueError(f"FFmpeg gagal ({proc.returncode}) pada {clip['clip_id']}: {err[-400:]}")
        finally:
            if proc.poll() is None:
                proc.kill()
    if not frames:
        raise ValueError(f"Tidak ada frame terdekode dari {clip['clip_id']}")
    return frames


# ---------------------------------------------------------------------------------------------- mining
class ClipFeatures:
    """Per-frame thumbnails / HSV histograms computed once, plus lazy per-frame caches.

    Lazy caches (each 1080p frame converted at most once per clip): detections, ``gray`` (RGB->gray),
    ``med`` (medianBlur 5 of gray) and ``hsv320`` (the exact 320x180 histogram of ``04f.histogram_distances``).
    """

    def __init__(self, frames, detector):
        self.frames, self.detector = frames, detector
        self.thumbs, self.hists = [], []
        for frame in frames:
            small = cv2.resize(frame, THUMB_SIZE, interpolation=cv2.INTER_AREA)
            self.thumbs.append(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32))
            hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
            self.hists.append(cv2.normalize(hist, hist, norm_type=cv2.NORM_L1))
        self.det_cache = {}
        self._gray, self._med, self._hsv320 = {}, {}, {}

    def gray(self, i):
        if i not in self._gray:
            self._gray[i] = cv2.cvtColor(self.frames[i], cv2.COLOR_RGB2GRAY)
        return self._gray[i]

    def med(self, i):
        if i not in self._med:
            self._med[i] = cv2.medianBlur(self.gray(i), 5)
        return self._med[i]

    def hsv320(self, i):
        if i not in self._hsv320:
            self._hsv320[i] = pilot.frame_histogram(self.frames[i])
        return self._hsv320[i]

    def precomputed(self, idx):
        """``precomputed`` argument for ``04f.assess`` on frames ``idx``."""
        return {"hsv": pilot.hist_distances([self.hsv320(i) for i in idx]),
                "gray": lambda: [self.gray(i) for i in idx],
                "med": lambda: [self.med(i) for i in idx]}

    def mae(self, i, j):
        return float(np.abs(self.thumbs[i] - self.thumbs[j]).mean())

    def hsv(self, i, j):
        return float(cv2.compareHist(self.hists[i], self.hists[j], cv2.HISTCMP_BHATTACHARYYA))

    def scene_ok(self, a, b, c):
        d_ab, d_bc, d_ac = self.hsv(a, b), self.hsv(b, c), self.hsv(a, c)
        if max(d_ab, d_bc) > MAX_HSV_STEP:
            return False
        return not (min(d_ab, d_bc) > 0.25 and d_ac < 0.55 * min(d_ab, d_bc))

    def moving(self, a, b, c):
        return self.mae(a, b) >= MIN_THUMB_STEP and self.mae(b, c) >= MIN_THUMB_STEP

    def detections(self, i):
        if i not in self.det_cache:
            self.det_cache[i] = self.detector(self.frames[i])
        return self.det_cache[i]


def mine_clip_triplets(frames, detector, segmenter=None, max_per_clip=6, min_gap=0, enable_step2=True,
                       assess_fn=None):
    """Greedy, non-overlapping search for clean triplets. Returns ``(accepted, stats)``.

    ``accepted`` items: ``{"step", "idx": (a, b, c), "result"}``. Step 1 is tried first at every ``t``;
    step 2 (t, t+2, t+4) only when the window shows an on-2s hold or step 1 failed for hold/rigid reasons.
    """
    use_cache = assess_fn is None  # custom assess_fn keeps the plain (triple, detections, segmenter) call
    assess_fn = assess_fn or pilot.assess
    feats = ClipFeatures(frames, detector)
    n = len(frames)
    accepted = []
    stats = {"n_frames": n, "assessed_step1": 0, "assessed_step2": 0, "accepted_step1": 0, "accepted_step2": 0}

    def run_assess(idx):
        triple = [frames[i] for i in idx]
        detections = [feats.detections(i) for i in idx]
        if use_cache:
            return assess_fn(triple, detections, segmenter, precomputed=feats.precomputed(idx))
        return assess_fn(triple, detections, segmenter)

    t = 0
    while t + 2 < n and len(accepted) < max_per_clip:
        step1_reason = "prefilter"
        idx1 = (t, t + 1, t + 2)
        if feats.moving(*idx1) and feats.scene_ok(*idx1):
            stats["assessed_step1"] += 1
            result = run_assess(idx1)
            step1_reason = result["reason"]
            if step1_reason == "accepted":
                accepted.append({"step": 1, "idx": idx1, "result": result})
                stats["accepted_step1"] += 1
                t = t + 2 + min_gap
                continue
        if enable_step2 and t + 4 < n:
            window = range(t, t + 4)
            held = any(feats.mae(i, i + 1) < HOLD_THUMB for i in window)
            step1_holdlike = step1_reason.startswith(STEP2_REASONS)
            idx2 = (t, t + 2, t + 4)
            if ((held or step1_holdlike) and feats.moving(*idx2) and feats.scene_ok(*idx2)
                    and all(feats.hsv(i, i + 1) <= MAX_HSV_SKIPPED for i in window)):
                stats["assessed_step2"] += 1
                result = run_assess(idx2)
                if result["reason"] == "accepted":
                    accepted.append({"step": 2, "idx": idx2, "result": result})
                    stats["accepted_step2"] += 1
                    t = t + 4 + min_gap
                    continue
        t += 1
    stats["detector_calls"] = len(feats.det_cache)
    return accepted, stats


# ---------------------------------------------------------------------------------------------- output
def prepare_output(output, resume=False, overwrite=False):
    output = Path(output)
    if resume and overwrite:
        raise ValueError("--resume dan --overwrite tidak boleh dipakai bersamaan.")
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(f"Output bukan direktori: {output}")
        has_marker = any((output / name).is_file() for name in OUTPUT_MARKERS)
        if any(output.iterdir()):
            if overwrite:
                if not has_marker:
                    raise FileExistsError(f"Menolak menimpa {output}: bukan keluaran 04g "
                                          f"(tidak ada {' / '.join(OUTPUT_MARKERS)}).")
                shutil.rmtree(output)
            elif resume:
                if not has_marker:
                    raise FileExistsError(f"--resume ditolak: {output} bukan keluaran 04g.")
            else:
                raise FileExistsError(f"Output sudah berisi berkas: {output}. Pakai --resume atau --overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    return output


def triplet_id(clip_id, step, idx):
    return f"{clip_id}_S{step}_F{idx[0]:04d}_{idx[1]:04d}_{idx[2]:04d}"


def _fmt(value):
    if isinstance(value, float):
        return round(value, 6)
    return "" if value is None else value


def manifest_row(clip, item, rels):
    r = item["result"]
    a, b, c = item["idx"]
    x0, y0 = r["crop"]
    row = {"triplet_id": triplet_id(clip["clip_id"], item["step"], item["idx"]), "clip_id": clip["clip_id"],
           "Series_Group_ID": clip["Series_Group_ID"], "step": item["step"], "idx_A": a, "idx_B": b, "idx_C": c,
           "x0": x0, "y0": y0, "crop_size": CROP, "rel_A": rels[0], "rel_B": rels[1], "rel_C": rels[2]}
    for key in MANIFEST_COLUMNS:
        if key not in row:
            row[key] = _fmt(r.get(key))
    return row


def write_clip_crops(output, clip, frames, accepted, webp_quality=0):
    rows = []
    dest = output / "train" / clip["Series_Group_ID"] / clip["clip_id"]
    for item in accepted:
        dest.mkdir(parents=True, exist_ok=True)
        tid = triplet_id(clip["clip_id"], item["step"], item["idx"])
        crops = pilot.display_crops([frames[i] for i in item["idx"]], item["result"])
        rels = []
        for name, crop in zip("ABC", crops):
            path = dest / f"{tid}_{name}.webp"
            tmp = path.with_suffix(".tmp.webp")
            image = Image.fromarray(np.ascontiguousarray(crop))
            if webp_quality > 0:
                image.save(tmp, "WEBP", quality=int(webp_quality), method=1)
            else:
                # Still pixel-exact; quality/method 0 = fastest lossless encoder effort (bigger files).
                image.save(tmp, "WEBP", lossless=True, quality=0, method=0)
            os.replace(tmp, path)
            rels.append(path.relative_to(output).as_posix())
        rows.append(manifest_row(clip, item, rels))
    return rows


def append_progress(output, record):
    path = Path(output) / PROGRESS_NAME
    with open(path, "ab") as file:
        if file.tell() > 0:
            with open(path, "rb") as tail:
                tail.seek(-1, os.SEEK_END)
                if tail.read(1) != b"\n":
                    file.write(b"\n")  # seal a torn last line so this record starts on its own line
        file.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
        file.flush()
        os.fsync(file.fileno())


def filter_fingerprint():
    """Short hash of every scalar threshold in 04f: changes whenever a gate is retuned."""
    consts = {k: v for k, v in sorted(vars(pilot).items())
              if k.isupper() and isinstance(v, (int, float, str)) and not isinstance(v, bool)}
    return hashlib.sha256(json.dumps(consts, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_config(segmenter, max_per_clip, min_gap, enable_step2, webp_quality):
    """Settings that change which triplets / pixels a clip yields; stored per clip for --resume."""
    return {"filter": filter_fingerprint(), "seg": segmenter is not None, "max_per_clip": int(max_per_clip),
            "min_gap": int(min_gap), "step2": bool(enable_step2), "webp_quality": int(webp_quality)}


def load_progress(output, config=None):
    """Latest complete record per clip whose crops are all still on disk.

    With ``config``, records produced under other settings (or before configs were recorded) are dropped,
    so ``--resume`` redoes those clips instead of mixing filter versions.
    """
    path = Path(output) / PROGRESS_NAME
    latest = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn last line from a crash
        latest[record["clip_id"]] = record
    complete = {}
    for clip_id, record in latest.items():
        if config is not None and record.get("config") != config:
            continue
        rels = [row[f"rel_{k}"] for row in record["rows"] for k in "ABC"]
        if all((Path(output) / rel).is_file() for rel in rels):
            complete[clip_id] = record
    return complete


def write_manifest(output, records):
    rows = [row for clip_id in sorted(records) for row in records[clip_id]["rows"]]
    path = Path(output) / MANIFEST_NAME
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return len(rows)


def write_audit_sheets(output, records, seed=20261211, per_anime=12, summary=20):
    output = Path(output)
    sheet_dir = output / "audit_sheets"
    sheet_dir.mkdir(exist_ok=True)
    rng = random.Random(seed)
    by_anime = defaultdict(list)
    for record in records.values():
        for row in record["rows"]:
            by_anime[row["Series_Group_ID"]].append(row)

    def card(row):
        tiles = [Image.open(output / row[f"rel_{k}"]).convert("RGB") for k in "ABC"]
        return f"{row['triplet_id']}", tiles

    written, picks = [], {}
    for anime in sorted(by_anime):
        rows = sorted(by_anime[anime], key=lambda r: r["triplet_id"])
        picks[anime] = rng.sample(rows, min(per_anime, len(rows)))
        path = sheet_dir / f"00_AUDIT_{anime}.png"
        pilot.write_sheet(path, [card(r) for r in picks[anime]])
        written.append(path)
    pool, round_robin = {a: list(p) for a, p in picks.items()}, []
    while len(round_robin) < summary and any(pool.values()):
        for anime in sorted(pool):
            if pool[anime] and len(round_robin) < summary:
                round_robin.append(pool[anime].pop(0))
    if round_robin:
        path = sheet_dir / "00_AUDIT_ALL_SUMMARY.png"
        pilot.write_sheet(path, [card(r) for r in round_robin])
        written.append(path)
    return written


def run_build(clips, output, detector, segmenter=None, decode_fn=None, assess_fn=None, resume=False,
              max_per_clip=6, min_gap=DEFAULT_MIN_GAP, enable_step2=True, webp_quality=0, seed=20261211, log=print):
    """Process clips into crops + checkpoint + manifest + audit sheets. Returns the final records."""
    output = Path(output)
    decode_fn = decode_fn or decode_clip_bt709
    config = build_config(segmenter, max_per_clip, min_gap, enable_step2, webp_quality)
    records = load_progress(output) if resume else {}
    current = load_progress(output, config) if resume else {}
    stale = sorted(set(records) - set(current))
    records = current
    todo = [c for c in clips if c["clip_id"] not in records]
    log(f"[04g] klip: {len(clips)} total, {len(clips) - len(todo)} sudah selesai, {len(todo)} diproses"
        + (f" ({len(stale)} klip lama beda setelan/filter diproses ulang)" if stale else ""), flush=True)
    started = time.time()
    for k, clip in enumerate(todo, 1):
        frames = decode_fn(clip)
        clip_dir = output / "train" / clip["Series_Group_ID"] / clip["clip_id"]
        if clip_dir.is_dir():
            shutil.rmtree(clip_dir)  # crops from an interrupted or outdated run of this clip
        accepted, stats = mine_clip_triplets(frames, detector, segmenter, max_per_clip, min_gap, enable_step2,
                                             assess_fn)
        rows = write_clip_crops(output, clip, frames, accepted, webp_quality)
        del frames
        record = {"clip_id": clip["clip_id"], "Series_Group_ID": clip["Series_Group_ID"], "rows": rows,
                  "stats": stats, "config": config, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        append_progress(output, record)
        records[clip["clip_id"]] = record
        if k % MANIFEST_EVERY == 0:
            write_manifest(output, records)
        elapsed = time.time() - started
        eta = elapsed / k * (len(todo) - k)
        total = sum(len(r["rows"]) for r in records.values())
        log(f"[04g] {k}/{len(todo)} {clip['Series_Group_ID']}/{clip['clip_id']}: +{len(rows)} "
            f"(s1={stats['accepted_step1']}, s2={stats['accepted_step2']}, frame={stats['n_frames']}) | "
            f"total {total} | ETA {eta / 60:.1f} menit", flush=True)
    n_rows = write_manifest(output, records)
    sheets = write_audit_sheets(output, records, seed)
    log(f"[04g] selesai: {n_rows} triplet bersih, {len(sheets)} lembar audit di {output / 'audit_sheets'}",
        flush=True)
    return records


# ---------------------------------------------------------------------------------------------- CLI
def sample_clips_per_anime(clips, n, seed):
    """Up to ``n`` clips per Series_Group_ID, chosen with ``random.Random(seed)``; interleaved round-robin
    across anime so a later ``--limit-clips`` stays balanced."""
    rng = random.Random(seed)
    by_anime = defaultdict(list)
    for clip in clips:
        by_anime[clip["Series_Group_ID"]].append(clip)
    picks = {}
    for anime in sorted(by_anime):
        group = sorted(by_anime[anime], key=lambda c: c["clip_id"])
        picks[anime] = sorted(rng.sample(group, min(n, len(group))), key=lambda c: c["clip_id"])
    out = []
    for k in range(max((len(p) for p in picks.values()), default=0)):
        out.extend(picks[anime][k] for anime in sorted(picks) if k < len(picks[anime]))
    return out


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--no-seg", action="store_true", help="Matikan gerbang segmentasi karakter (isnetis.onnx).")
    parser.add_argument("--resume", action="store_true", help="Lanjutkan dari clip_progress.jsonl.")
    parser.add_argument("--overwrite", action="store_true", help="Hapus keluaran 04g lama sebelum mulai.")
    parser.add_argument("--max-per-clip", type=int, default=6)
    parser.add_argument("--min-gap", type=int, default=DEFAULT_MIN_GAP,
                        help="Jarak frame minimal antara C satu triplet dan A triplet berikutnya dalam klip.")
    parser.add_argument("--step1-only", action="store_true", help="Matikan penggalian step=2 (on-2s).")
    parser.add_argument("--anime", action="append", default=[], help="Batasi ke Series_Group_ID (boleh berulang).")
    parser.add_argument("--sample-per-anime", type=int, default=0,
                        help="Ambil maksimal N klip acak (deterministik via --seed) per anime sebelum --limit-clips.")
    parser.add_argument("--limit-clips", type=int, default=0)
    parser.add_argument("--webp-quality", type=int, default=0, help="0 = lossless; 1..100 = WebP lossy.")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--cv-threads", type=int, default=0,
                        help="Thread OpenCV; 0 = biarkan default OpenCV (semua core).")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_per_clip < 1:
        parser.error("--max-per-clip minimal 1")
    if (min(args.min_gap, args.limit_clips, args.sample_per_anime, args.cv_threads) < 0
            or not 0 <= args.webp_quality <= 100):
        parser.error("--min-gap/--limit-clips/--sample-per-anime/--cv-threads tidak boleh negatif; "
                     "--webp-quality 0..100")
    if args.resume and args.overwrite:
        parser.error("--resume dan --overwrite tidak boleh dipakai bersamaan")
    clips, rejected = load_eligible_train_clips()
    if args.anime:
        unknown = set(args.anime) - {c["Series_Group_ID"] for c in clips}
        if unknown:
            parser.error(f"--anime tidak dikenal: {sorted(unknown)}")
        clips = [c for c in clips if c["Series_Group_ID"] in set(args.anime)]
    if args.sample_per_anime:
        clips = sample_clips_per_anime(clips, args.sample_per_anime, args.seed)
    if args.limit_clips:
        clips = clips[:args.limit_clips]
    print(f"[04g] klip Train layak: {len(clips)} (ditolak validasi sumber: {len(rejected)})", flush=True)
    # Models first: a failed --device cuda must not create or touch the output folder.
    detector = pilot.PersonDetector(args.model_path, args.device)
    segmenter = None if args.no_seg else pilot.load_segmenter(args.device)
    if segmenter is not None and args.device == "cuda":
        segmenter._session()  # fail fast if ISNet cannot run on CUDA
    output = prepare_output(args.output, args.resume, args.overwrite)
    if args.cv_threads > 0:
        cv2.setNumThreads(args.cv_threads)
    run_build(clips, output, detector, segmenter, resume=args.resume, max_per_clip=args.max_per_clip,
              min_gap=args.min_gap, enable_step2=not args.step1_only, webp_quality=args.webp_quality,
              seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
