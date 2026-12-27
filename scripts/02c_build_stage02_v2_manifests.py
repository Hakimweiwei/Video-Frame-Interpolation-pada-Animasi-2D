"""Build and freeze Stage 02 v2 from approved sources without rewriting v1."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

b1 = importlib.import_module("scripts.02a_eda_and_sample_audit")
ROOT = b1.ROOT
SOURCE = ROOT / "04_TRIPLETS"
OUT = SOURCE / "v2"
CALIB = ROOT / "09_FIGURES/eda_v2_calib"
SPLITS = b1.SPLITS
REASONS = {"MotionAsymmetry", "Asymmetry", "Asymmetry|MotionAsymmetry"}
CUTOFF_GRID = (20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0)


def command(args):
    return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                          check=True, timeout=90).stdout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefilter(row):
    return (row["rejection_reason"] in REASONS and max(int(row["gap_AB"]), int(row["gap_BC"])) <= 4
            and min(float(row["mae_AB"]), float(row["mae_BC"])) >= 5
            and float(row["p95_asym_ratio"]) <= 4 and float(row["motion_asym_ratio"]) <= 3)


def calibrate(rows):
    train = [row for row in rows if row["split"] == "train"]

    def evaluate(group, cutoff):
        counts = Counter(tp=0, fp=0, tn=0, fn=0, uncertain=0)
        for row in group:
            if row["target"] == "uncertain":
                counts["uncertain"] += 1
                continue
            hit = not row["pair_hit"] and row["asym"] is not None and row["asym"] <= cutoff
            if row["target"] == "eligible":
                counts["tp" if hit else "fn"] += 1
            else:
                counts["fp" if hit else "tn"] += 1
        return dict(counts)

    grid = [{"cutoff": cutoff, **evaluate(train, cutoff)} for cutoff in CUTOFF_GRID]
    viable = [row for row in grid if row["fp"] == 0 and row["tp"] > 0 and row["tn"] > 0]
    if not viable:
        raise ValueError("No train-only cutoff with hits and zero observed false positives")
    # Prefer the preassigned cutoff within ties, then the more conservative cutoff.
    winner = max(viable, key=lambda row: (row["tp"], -abs(row["cutoff"] - 35.0), -row["cutoff"]))
    cutoff = winner["cutoff"]
    return dict(cutoff=cutoff, train_grid=grid,
                evaluation={split: evaluate([row for row in rows if row["split"] == split], cutoff)
                            for split in SPLITS})


def visual_calibration():
    metrics = {r["sample_id"]: r for r in b1.read_csv(b1.OUT / "sample_audit_metrics.csv")}
    second = {r["sample_id"]: r for r in b1.read_csv(CALIB / "leticia_second_rater_visual_audit.csv")}
    joined = []
    for row in b1.read_csv(CALIB / "agent_visual_audit_labels.csv"):
        sample_id = row["sample_id"]
        metric = metrics[sample_id]
        if any(row[k] != metric[k] for k in ("group", "split", "franchise")):
            raise ValueError(f"B1 and labels differ for {sample_id}")
        if row["color_eligible"] != "True" or metric["sdr_screen_eligible"] != "True":
            continue
        labels = [row["global_label"], row["local_label"]]
        if sample_id in second:
            r2 = second[sample_id]
            if any(row[k] != r2[k] for k in ("group", "split", "clip_id", "idx_a", "idx_b", "idx_c")):
                raise ValueError(f"Reviewers differ in sample identity for {sample_id}")
            labels.extend([r2["rater2_global_label"], r2["rater2_local_label"]])
        if not set(labels) <= {"positive", "negative", "uncertain"}:
            raise ValueError(f"Unknown visual label for {sample_id}")
        target = "hold" if "positive" in labels else "eligible" if set(labels) == {"negative"} else "uncertain"
        asym = metric["local_block_asym_p95"]
        joined.append(dict(split=row["split"], target=target, pair_hit=any(
            metric[f"{pair}_pool_hold"] == "True" for pair in ("ab", "bc")),
            asym=float(asym) if asym else None))
    return calibrate(joined)


def is_regular(ticks, rate, time_base):
    if len(ticks) < 2 or any(b <= a for a, b in zip(ticks, ticks[1:])):
        return False
    try:
        tick_step = Fraction(1) / (Fraction(rate) * Fraction(time_base))
    except (ValueError, ZeroDivisionError):
        return False
    step = float(tick_step)
    first = ticks[0]
    return all(abs(tick - first - i * step) <= 1.0 + 1e-9 for i, tick in enumerate(ticks))


def read_clock(path, stream_type):
    ffprobe = ["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0"]
    entries = "stream=time_base,avg_frame_rate,r_frame_rate,nb_frames,width,height"
    payload = json.loads(command([*ffprobe, f"-show_{stream_type}", "-show_entries",
                                  f"{entries}:{stream_type[:-1]}=pts", "-of", "json", str(path)]))
    stream = payload["streams"][0]
    return stream, [int(item["pts"]) if "pts" in item else None for item in payload[stream_type]]


def clock(path, require_frames):
    if not require_frames:
        stream, packet_ticks = read_clock(path, "packets")
        if None not in packet_ticks and str(len(packet_ticks)) == stream.get("nb_frames"):
            ticks = sorted(packet_ticks)
            rate = stream.get("r_frame_rate", "0/0")
            if is_regular(ticks, rate, stream["time_base"]):
                return stream, ticks, "cfr_packet_pts"
    stream, ticks = read_clock(path, "frames")
    return stream, ticks, "decoded_frame_pts"


def indices(row):
    return tuple(int(row[f"idx_{letter}"]) for letter in "ABC")


def pts_fields(ticks, frame_ids, time_base, method):
    a, b, c = frame_ids
    if not 0 <= a < b < c < len(ticks):
        raise ValueError(f"Out-of-range triplet index {frame_ids}")
    window = ticks[a:c + 1]
    if None in window or any(next_tick <= tick for tick, next_tick in zip(window, window[1:])):
        raise ValueError(f"Missing or non-increasing PTS at {frame_ids}")
    pa, pb, pc = ticks[a], ticks[b], ticks[c]
    return dict(pts_a_tick=pa, pts_b_tick=pb, pts_c_tick=pc, pts_time_base=time_base,
                pts_source=method, t_pts=(pb - pa) / (pc - pa))


def decode(path, frames, stream, color):
    w, h = int(stream["width"]), int(stream["height"])
    color_range = "full" if color["color_range"] == "pc" else "limited"
    selector = "+".join(f"eq(n\\,{i})" for i in frames)
    filters = (f"select={selector},zscale=matrix=709:matrixin=709:rangein={color_range}:range=full:"
               "dither=error_diffusion,format=yuv444p,scale=in_color_matrix=bt709:in_range=full:"
               "out_range=full,format=rgb24")
    raw = command(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1",
                   "-i", str(path), "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough",
                   "-frames:v", str(len(frames)), "-an", "-sn", "-c:v", "rawvideo", "-threads:v", "1",
                   "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
    if len(raw) != len(frames) * w * h * 3:
        raise ValueError(f"Decoder returned wrong frame count for {path.name}")
    return dict(zip(frames, np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3)))


def features(a, b, c):
    height, width = (size // 8 * 8 for size in a.shape[:2])
    shape = (width // 8, height // 8)
    cropped = [frame[:height, :width] for frame in (a, b, c)]
    pooled = [cv2.resize(frame.astype(np.float32), shape, interpolation=cv2.INTER_AREA)
              for frame in cropped]
    flags, raw_maps = [], []
    for index in (0, 1):
        delta = cv2.absdiff(pooled[index], pooled[index + 1]).mean(axis=-1)
        flags.append(float(delta.mean()) <= 255 * b1.POOL_MEAN and
                     float(np.percentile(delta, 99.5)) <= 255 * b1.POOL_P995)
        raw = cv2.absdiff(cropped[index], cropped[index + 1]).astype(np.float32)
        raw_maps.append(cv2.resize(raw, shape, interpolation=cv2.INTER_AREA).mean(axis=-1))
    high, low = np.maximum(*raw_maps), np.minimum(*raw_maps)
    active = high >= 5
    asym = float(np.percentile(high[active] / np.maximum(low[active], 1.0), 95)) if active.any() else None
    return *flags, asym


def decode_batches(rows, max_frames=30):
    chunk, required = [], set()
    for row in rows:
        frames = set(indices(row))
        if len(required | frames) > max_frames:
            yield chunk, sorted(required)
            chunk, required = [], set()
        chunk.append(row)
        required.update(frames)
    if chunk:
        yield chunk, sorted(required)


def process_clip(job):
    color, clean, candidates, cutoff = job
    path = Path(b1.checked_path({"video_path": color["path"]}))
    require_frames = bool(candidates) or any(r["gap_AB"] != r["gap_BC"] for r in clean)
    stream, ticks, method = clock(path, require_frames)
    time_base = stream["time_base"]
    output = [dict(row, **pts_fields(ticks, indices(row), time_base, method),
                   stratum_v2="strict_clean", route_v2="retained_clean")
              for row in clean]
    usable, rejects = [], Counter()
    for row in candidates:
        try:
            pts = pts_fields(ticks, indices(row), time_base, method)
        except ValueError:
            rejects["invalid_pts"] += 1
            continue
        if 0.15 <= pts["t_pts"] <= 0.85:
            usable.append(dict(row, **pts))
        else:
            rejects["t_outside_window"] += 1
    for chunk, frame_ids in decode_batches(usable):
        frames = decode(path, frame_ids, stream, color)
        for row in chunk:
            ab, bc, asym = features(*(frames[i] for i in indices(row)))
            if ab or bc:
                rejects["pooled_hold_evidence"] += 1
            elif asym is None or asym > cutoff:
                rejects["local_asymmetry"] += 1
            else:
                output.append(dict(row, ab_pool_hold=ab, bc_pool_hold=bc, local_block_asym_p95=asym,
                                   stratum_v2="hard_nonlinear", route_v2="rescued_asymmetry"))
    for row in output:
        row.update(color_policy_v2=color["color_policy"], split=color["split"])
    return output, rejects


def load_jobs(cutoff):
    census = b1.read_csv(CALIB / "corpus_color_hdr_census.csv")
    color = {row["clip_id"]: row for row in census}
    if len(census) != len(color) or any(row["status"] != "ok" for row in census):
        raise ValueError("Color census is incomplete or ambiguous")
    clean_per_clip, candidates_per_clip = defaultdict(list), defaultdict(list)
    seen = set()
    for source, dest in (("clean", clean_per_clip), ("rejected", candidates_per_clip)):
        for row in b1.read_csv(SOURCE / f"{source}_triplets.csv"):
            meta = color[row["clip_id"]]
            if meta["franchise"] != row["Series_Group_ID"] or meta["path"] != row["video_path"].replace("\\", "/"):
                raise ValueError(f"Color census does not match {row['clip_id']}")
            if row["triplet_id"] in seen:
                raise ValueError(f"Duplicate source triplet {row['triplet_id']}")
            seen.add(row["triplet_id"])
            if meta["color_policy"].startswith("sdr_") and (source == "clean" or prefilter(row)):
                dest[row["clip_id"]].append(row)
    jobs = [(color[clip_id], clean_per_clip[clip_id], candidates_per_clip[clip_id], cutoff)
            for clip_id in sorted(clean_per_clip.keys() | candidates_per_clip.keys())]
    return census, jobs


def classify(parts):
    train = [row for row in parts["train"] if row["route_v2"] == "retained_clean"]
    cuts = {field: [float(x) for x in np.quantile([float(row[field]) for row in train],
                                                 (1 / 3, 2 / 3, 0.9))]
            for field in ("motion_score", "edge_score")}
    for rows in parts.values():
        for row in rows:
            for field in ("motion_score", "edge_score"):
                low, high, _ = cuts[field]
                value = float(row[field])
                row[field.replace("_score", "_tercile_v2")] = ("low" if value < low else
                                                              "middle" if value < high else "high")
            if row["route_v2"] == "retained_clean" and float(row["motion_score"]) >= cuts["motion_score"][2]:
                row["stratum_v2"] = "extreme_motion"
    return cuts


def publish(parts, quarantine, manifest):
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stage02_v2_") as directory:
        staging = Path(directory)
        b1.write_csv(staging / "hdr_quarantined_clips_v2.csv", quarantine)
        for split, rows in parts.items():
            b1.write_csv(staging / f"{split}_triplets_v2.csv", rows)
        manifest["files_sha256"] = {p.name: sha(p) for p in sorted(staging.iterdir())}
        marker = staging / "split_manifest_v2.json"
        marker.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # Validate all destinations before writing any, and publish the freeze marker last.
        ordered = [p for p in sorted(staging.iterdir()) if p != marker] + [marker]
        if any((OUT / p.name).exists() and sha(OUT / p.name) != sha(p) for p in ordered):
            raise FileExistsError("Existing v2 artifact differs from this build")
        for path in ordered:
            dest = OUT / path.name
            if not dest.exists():
                with path.open("rb") as source, dest.open("xb") as target:
                    shutil.copyfileobj(source, target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    frozen_sources = [SOURCE / name for name in ("test_triplets.csv", "split_manifest.json",
                                                 "clean_triplets.csv", "rejected_triplets.csv")]
    frozen_sources.extend([CALIB / name for name in ("corpus_color_hdr_census.csv",
                          "stage02_v2_calibrated_spec.json", "agent_visual_audit_labels.csv",
                          "leticia_second_rater_visual_audit.csv")])
    frozen_sources.append(b1.OUT / "sample_audit_metrics.csv")
    before = {p.relative_to(ROOT).as_posix(): sha(p) for p in frozen_sources}
    original = json.loads((SOURCE / "split_manifest.json").read_text(encoding="utf-8-sig"))
    policy = json.loads((CALIB / "stage02_v2_calibrated_spec.json").read_text(encoding="utf-8-sig"))
    if any(policy[k]["threshold"] is not None for k in ("local", "global")):
        raise ValueError("Expected null operational hold thresholds")
    calibration = visual_calibration()
    census, jobs = load_jobs(calibration["cutoff"])
    quarantine = [row for row in census if not row["color_policy"].startswith("sdr_")]
    clean_count, candidate_count = (sum(len(job[i]) for job in jobs) for i in (1, 2))
    print(f"Clean SDR {clean_count}; rescue candidates {candidate_count}; clips {len(jobs)}; "
          f"cutoff {calibration['cutoff']}; quarantine {len(quarantine)}", flush=True)
    parts = {split: [] for split in SPLITS}
    counters = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, (rows, rejects) in enumerate(pool.map(process_clip, jobs), 1):
            for row in rows:
                split = row["split"]
                if row["Series_Group_ID"] not in original[split]["groups"]:
                    raise ValueError(f"Split mismatch for {row['triplet_id']}")
                parts[split].append(row)
            counters.update(rejects)
            if n % 500 == 0:
                print(f"Processed {n}/{len(jobs)} clips", flush=True)
    ids = [r["triplet_id"] for rows in parts.values() for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Manifest triplet IDs are not unique")
    retained = sum(r["route_v2"] == "retained_clean" for rows in parts.values() for r in rows)
    if retained != clean_count or len(ids) - retained + sum(counters.values()) != candidate_count:
        raise ValueError("Triplet conservation failed")
    cuts = classify(parts)
    for rows in parts.values():
        rows.sort(key=lambda r: r["triplet_id"])
    if before != {p.relative_to(ROOT).as_posix(): sha(p) for p in frozen_sources}:
        raise ValueError("Input digest changed while building manifests")
    details = {
        split: dict(groups=original[split]["groups"], triplets=len(rows),
                    clips=len({r["clip_id"] for r in rows}),
                    strata=dict(Counter(r["stratum_v2"] for r in rows)),
                    pts_sources=dict(Counter(r["pts_source"] for r in rows)),
                    non_midpoint=sum(abs(r["t_pts"] - 0.5) > 0.02 for r in rows))
        for split, rows in parts.items()
    }
    manifest = dict(version=2, frozen=True, hold_policy="retain_clean_review_only",
                    pts_policy="Exact stored integer PTS. Decoded frame PTS for rescue, asymmetric gaps "
                               "and non-regular packet clocks; CFR regular unique presentation packets otherwise.",
                    rescue_calibration=calibration, rescue_candidate_count=candidate_count,
                    rescue_candidate_clips=sum(bool(job[2]) for job in jobs), rescue_rejected=dict(counters),
                    retained_clean_count=retained, train_sdr_score_quantiles=cuts,
                    quarantine_counts={split: sum(row["split"] == split for row in quarantine) for split in SPLITS},
                    census_counts=dict(Counter(row["split"] for row in census)),
                    source_sha256=before, **details)
    publish(parts, quarantine, manifest)
    print(json.dumps(details), flush=True)


if __name__ == "__main__":
    main()
