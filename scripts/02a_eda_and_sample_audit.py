"""Read-only Stage B1 audit of existing triplets, with CPU optical flow."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import subprocess

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "09_FIGURES" / "eda_v2"
GROUPS = {
    "accepted_strict_clean": "Strict clean diterima",
    "rej_hold_grain": "Kandidat hold / grain",
    "rej_nonlinear_accel": "Kandidat akselerasi",
    "mixed_cadence_probe": "Kandidat mixed cadence",
    "smear": "Smear / konteks smear",
    "impact_or_scenecut": "Impact / scene cut",
}
SPLITS = ("train", "val", "test")
FLOW_SIZE = (960, 540)
REFERENCE_SIZE = (1920, 1080)
POOL_MEAN = 0.009
POOL_P995 = 0.150


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not values:
        return {"n": 0, "p10": None, "median": None, "p90": None}
    p10, median, p90 = np.percentile(values, [10, 50, 90])
    return {"n": len(values), "p10": float(p10), "median": float(median), "p90": float(p90)}


def sample_rows(rows, limit, seed):
    rng = random.Random(seed)
    by_group = defaultdict(list)
    for row in sorted(rows, key=lambda item: item["triplet_id"]):
        by_group[row["Series_Group_ID"]].append(row)
    queues = []
    for group in sorted(by_group):
        options = by_group[group]
        rng.shuffle(options)
        queues.append(deque(options))
    rng.shuffle(queues)
    selected, seen = [], set()
    while len(selected) < limit and any(queues):
        for queue in queues:
            while queue:
                row = queue.popleft()
                if row["clip_id"] not in seen:
                    seen.add(row["clip_id"])
                    selected.append(row)
                    break
            if len(selected) == limit:
                break
    return selected


def rejection_group(row):
    reasons = set(row["rejection_reason"].split("|"))
    if reasons & {"Impact", "SceneCut"}:
        return "impact_or_scenecut"
    if "Smear_GT" in reasons:
        return "smear"
    if "MotionAsymmetry" in reasons:
        lo, hi = sorted((float(row["mae_AB"]), float(row["mae_BC"])))
        if lo < 3.5 and hi >= 6:
            return "rej_hold_grain"
        if lo >= 4:
            return "rej_nonlinear_accel"
    return None


def pts_metrics(ticks, time_base, indices):
    base = Fraction(time_base) if time_base else None
    missing = sum(value is None for value in ticks)
    differences = [
        b - a for a, b in zip(ticks, ticks[1:]) if a is not None and b is not None
    ]
    strict = bool(len(ticks) >= 2 and not missing and all(step > 0 for step in differences))
    median = float(np.median(differences)) if differences else None
    targeted = [ticks[i] if 0 <= i < len(ticks) else None for i in indices]
    a, b, c = targeted
    timestamp = (b - a) / (c - a) if None not in targeted and a < b < c and base else None
    return {
        "pts_strict": strict, "n_frames_probed": len(ticks), "n_missing_pts": missing,
        "n_nonpositive_steps": sum(step <= 0 for step in differences),
        "n_irregular_steps": sum(abs(step - median) > 1 for step in differences),
        "median_step_ms": float(median * base * 1000) if median is not None and base else None,
        "pts_a_tick": a, "pts_b_tick": b, "pts_c_tick": c, "t_pts": timestamp,
    }


def pair_metrics(a, b):
    h, w, channels = a.shape
    h8, w8 = h // 8, w // 8
    delta = a.astype(np.float32) - b
    pooled = np.abs(delta[:h8 * 8, :w8 * 8].reshape(h8, 8, w8, 8, channels).mean((1, 3)))
    block_delta = pooled.mean(2)
    mean, p995 = float(block_delta.mean()), float(np.percentile(block_delta, 99.5))
    return {
        "mse_raw": float(np.square(delta).mean()), "pool_mae": mean,
        "pool_p995": p995, "pool_hold": mean <= POOL_MEAN * 255 and p995 <= POOL_P995 * 255,
    }


def local_asymmetry(a, b, c):
    # Pair the two MAEs in the same 8x8 tiles before measuring the tail.
    h, w, channels = a.shape
    h8, w8 = h // 8, w // 8
    middle = b[:h8 * 8, :w8 * 8].astype(np.float32)
    frames = (a[:h8 * 8, :w8 * 8], c[:h8 * 8, :w8 * 8])
    ab, bc = [np.abs(middle - frame).reshape(h8, 8, w8, 8, channels).mean((1, 3, 4))
              for frame in frames]
    high, low = np.maximum(ab, bc), np.minimum(ab, bc)
    active = high >= 5
    return float(np.percentile(high[active] / np.maximum(low[active], 1.0), 95)) if active.any() else None

def coordinate_grid(shape):
    y, x = np.indices(shape, dtype=np.float32)
    return x, y


def fb_mask(flow, reverse):
    x, y = coordinate_grid(flow.shape[:2])
    mx, my = x + flow[..., 0], y + flow[..., 1]
    h, w = x.shape
    in_bounds = (0 <= mx) & (mx <= w - 1) & (0 <= my) & (my <= h - 1)
    backward = cv2.remap(reverse, mx, my, cv2.INTER_LINEAR)
    residual = np.square(flow + backward).sum(2)
    energy = np.square(flow).sum(2) + np.square(backward).sum(2)
    return in_bounds & (residual <= 0.5 + 0.01 * energy)


def motion_geometry(flow, mask, size, crop=None):
    width, height = size
    h, w = mask.shape
    if not mask.any():
        return {"p95_px": None, "crop_escape_pct": None, "n_crop_tracks": 0}
    sx, sy = width / w, height / h
    x, y = coordinate_grid(mask.shape)
    x, y = (x[mask] + 0.5) * sx - 0.5, (y[mask] + 0.5) * sy - 0.5
    dx, dy = flow[..., 0][mask] * sx, flow[..., 1][mask] * sy
    if crop is None:
        left = np.clip(np.median(x + dx / 2) - 256, 0, max(0, width - 512))
        top = np.clip(np.median(y + dy / 2) - 256, 0, max(0, height - 512))
        crop = (left, top, 512, 512)
    left, top, cw, ch = crop
    starts = (x >= left) & (x < left + cw) & (y >= top) & (y < top + ch)
    ends = (x + dx >= left) & (x + dx < left + cw) & (y + dy >= top) & (y + dy < top + ch)
    return {
        "p95_px": float(np.percentile(np.hypot(dx, dy), 95)),
        "crop_escape_pct": float(100 * (~ends[starts]).mean()) if starts.any() else None,
        "n_crop_tracks": int(starts.sum()),
    }


def flow_pair(estimator, a, b):
    forward, backward = estimator.calc(a, b, None), estimator.calc(b, a, None)
    valid = fb_mask(forward, backward)
    magnitude = np.linalg.norm(forward, axis=2)
    x, y = coordinate_grid(a.shape)
    # Fit dominant camera motion on sparse, textured, forward/backward-consistent points.
    texture = cv2.cornerMinEigenVal(a, blockSize=5)
    features = valid & (texture > 0.0001)
    feature_ids = np.flatnonzero(features[::8, ::8])
    affine, inliers = None, None
    if len(feature_ids) >= 24:
        points = np.stack((x[::8, ::8].ravel(), y[::8, ::8].ravel()), axis=1)[feature_ids]
        targets = points + forward[::8, ::8].reshape(-1, 2)[feature_ids]
        affine, inliers = cv2.estimateAffinePartial2D(points, targets, method=cv2.RANSAC,
                                                      ransacReprojThreshold=1.5, maxIters=500)
    foreground = np.zeros_like(valid)
    fit_pct = None
    if affine is not None and inliers is not None:
        fit_pct = float(100 * inliers.mean())
        if fit_pct >= 50:
            bg_x = (affine[0, 0] - 1) * x + affine[0, 1] * y + affine[0, 2]
            bg_y = affine[1, 0] * x + (affine[1, 1] - 1) * y + affine[1, 2]
            residual = np.hypot(forward[..., 0] - bg_x, forward[..., 1] - bg_y)
            foreground = valid & (residual >= 2) & (magnitude >= 1)
    result = motion_geometry(forward, foreground, REFERENCE_SIZE)
    result["valid_fb_pct"] = float(100 * valid.mean())
    result["scene_p95_px"] = float(np.percentile(magnitude[valid], 95) * 2) if valid.any() else None
    result["camera_fit_pct"] = fit_pct
    result["foreground_coverage_pct"] = float(100 * foreground.mean())
    return result


def command_output(args):
    completed = subprocess.run(args, capture_output=True, check=True, timeout=50)
    return completed.stdout


def checked_path(row):
    base = (ROOT / "02_CLIPS_APPROVED").resolve()
    path = (ROOT / row["video_path"]).resolve()
    if not path.is_relative_to(base) or path.suffix.lower() != ".mp4" or not path.is_file():
        raise ValueError("Invalid source video path")
    return str(path)


def probe(path):
    raw = command_output([
        "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "stream=width,height,pix_fmt,color_space,color_range,color_transfer,color_primaries,time_base:frame=pts,best_effort_timestamp",
        "-of", "json", path,
    ])
    doc = json.loads(raw)
    stream = doc["streams"][0]
    frames = doc.get("frames", [])
    ticks = [int(frame["pts"]) if frame.get("pts") not in (None, "N/A") else None for frame in frames]
    return stream, ticks


def decode(path, indices, width, height, color_range):
    selector = "+".join(f"eq(n\\,{i})" for i in indices)
    filters = (
        f"select={selector},zscale=matrix=709:matrixin=709:rangein={color_range}:range=full:"
        "dither=error_diffusion,format=yuv444p,scale=in_color_matrix=bt709:in_range=full:"
        "out_range=full,format=rgb24"
    )
    raw = command_output([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1",
        "-i", path, "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough",
        "-frames:v", str(len(indices)), "-an", "-sn", "-c:v", "rawvideo", "-threads:v", "1",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ])
    if len(raw) != len(indices) * width * height * 3:
        raise ValueError("Decoded frame count does not match requested indices")
    return np.frombuffer(raw, dtype=np.uint8).reshape(len(indices), height, width, 3)


def audit_row(item):
    sample_id, group, split, row = item
    base = {"sample_id": sample_id, "group": group, "split": split, "franchise": row["Series_Group_ID"]}
    tech, scores, thumbs = dict(base), dict(base), None
    try:
        indices = tuple(int(row[f"idx_{letter}"]) for letter in "ABC")
        if not 0 <= indices[0] < indices[1] < indices[2]:
            raise ValueError("Invalid triplet indices")
        path = checked_path(row)
        stream, ticks = probe(path)
        width, height = int(stream["width"]), int(stream["height"])
        tag = stream.get("color_range", "unknown")
        color_range = "full" if tag == "pc" else "limited"
        space = stream.get("color_space", "unknown")
        tech.update({key: stream.get(key, "unknown") for key in
                     ("pix_fmt", "color_space", "color_primaries", "color_transfer", "color_range", "time_base")})
        tech.update(width=width, height=height, decode_matrix="bt709",
                    decode_range=color_range, decode_range_assumed=tag not in ("tv", "pc"),
                    decode_matrix_assumed=space in ("unknown", "unspecified"),
                    decode_matrix_override=space not in ("bt709", "unknown", "unspecified"))
        tech.update(pts_metrics(ticks, stream.get("time_base"), indices))
        color_eligible = space in ("bt709", "unknown", "unspecified") and stream.get("color_transfer") not in ("smpte2084", "arib-std-b67")
        tech["sdr_screen_eligible"] = scores["sdr_screen_eligible"] = color_eligible
        scores["t_pts"] = tech["t_pts"]
        images = decode(path, indices, width, height, color_range)
        scores["local_block_asym_p95"] = local_asymmetry(*images)
        analysis = [cv2.cvtColor(cv2.resize(frame, FLOW_SIZE, interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_RGB2GRAY) for frame in images]
        estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        # A fixed CPU seed makes the dominant-motion RANSAC reproducible per sample.
        cv2.setRNGSeed(42)
        for pair, i, j in (("ab", 0, 1), ("bc", 1, 2), ("ac", 0, 2)):
            metrics = pair_metrics(images[i], images[j])
            metrics.update(flow_pair(estimator, analysis[i], analysis[j]))
            scores.update({f"{pair}_{name}": value for name, value in metrics.items()})
        raw, local = float(row["motion_asym_ratio"]), float(row["p95_asym_ratio"])
        scores.update(manifest_asym=raw, manifest_local_p95_asym=local,
                      pts_gap_asym=not np.isclose(tech["t_pts"], 0.5) if tech["t_pts"] is not None else None)
        thumbs = [cv2.resize(frame, (144, 81), interpolation=cv2.INTER_AREA) for frame in images]
        tech["status"] = scores["status"] = "ok"
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, IndexError, cv2.error) as exc:
        tech.update(status="error", error_type=type(exc).__name__)
        scores.update(status="error", error_type=type(exc).__name__)
    return tech, scores, thumbs


def load_sources():
    paths = {name: ROOT / "04_TRIPLETS" / f"{name}_triplets.csv" for name in
             ("clean", "rejected", "smear_context", *SPLITS)}
    paths["preflight"] = ROOT / "preflight_metadata.csv"
    paths["curation"] = ROOT / "kurasi_manual.csv"
    paths["manifest"] = ROOT / "04_TRIPLETS" / "split_manifest.json"
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    data = {name: read_csv(path) for name, path in paths.items() if name != "manifest"}
    data["manifest"] = json.loads(paths["manifest"].read_text(encoding="utf-8-sig"))
    return data, paths, hashes


def build_samples(data, count, seed):
    pools = defaultdict(list)
    for row in data["clean"]:
        pools["accepted_strict_clean"].append(row)
        if float(row["motion_asym_ratio"]) >= 1.5 or int(row["gap_AB"]) != int(row["gap_BC"]):
            pools["mixed_cadence_probe"].append(row)
    for row in data["rejected"]:
        group = rejection_group(row)
        if group:
            pools[group].append(row)
    pools["smear"].extend(data["smear_context"])
    split_by_group = {group: split for split in SPLITS for group in data["manifest"][split]["groups"]}
    output, sampled_ids = [], set()
    for index, group in enumerate(GROUPS, 1):
        candidates = [row for row in pools[group] if row["triplet_id"] not in sampled_ids]
        for number, row in enumerate(sample_rows(candidates, count, seed + index), 1):
            sampled_ids.add(row["triplet_id"])
            output.append((f"{index}-{number:02}", group, split_by_group.get(row["Series_Group_ID"], "unmapped"), row))
    return output, {group: len(pools[group]) for group in GROUPS}


def profile_dataset(data):
    franchise_rows, funnel_rows, distributions = [], [], {}
    source_formats = Counter(row["pix_fmt"] for row in data["preflight"])
    for key in ("curation", "preflight", "clean", "rejected", "smear_context", *SPLITS):
        rows = data[key]
        counter = Counter(row.get("clip_id", row.get("Nama_File")) for row in rows)
        funnel_rows.append({"section": "funnel", "set": key, "n_rows": len(rows), "n_clips": len(counter)})
        by_franchise = defaultdict(list)
        for row in rows:
            if row.get("Series_Group_ID"):
                by_franchise[row["Series_Group_ID"]].append(row)
        for franchise, subset in sorted(by_franchise.items()):
            franchise_rows.append({
                "section": "franchise", "set": key, "franchise": franchise, "n_rows": len(subset),
                "n_clips": len({row.get("clip_id", row.get("Nama_File")) for row in subset}),
                "share_pct": 100 * len(subset) / len(rows),
            })
        if key in SPLITS:
            distributions[key] = {
                "n": len(rows),
                "motion_score": quantiles([float(row["motion_score"]) for row in rows]),
                "edge_score": quantiles([float(row["edge_score"]) for row in rows]),
                "motion_asym_ratio": quantiles([float(row["motion_asym_ratio"]) for row in rows]),
                "unequal_frame_gaps": sum(row["gap_AB"] != row["gap_BC"] for row in rows),
                "franchises": dict(sorted(Counter(row["Series_Group_ID"] for row in rows).items())),
            }
    return franchise_rows + funnel_rows, {
        "source_pixel_formats": dict(source_formats),
        "preflight_status": dict(Counter(row["preflight_status"] for row in data["preflight"])),
        "curation_status": dict(Counter(row["Status"] for row in data["curation"])),
        "funnel": {row["set"]: {"rows": row["n_rows"], "clips": row["n_clips"]} for row in funnel_rows},
        "distributions": distributions,
        "rejection_reason_token_counts": dict(Counter(
            reason for row in data["rejected"] for reason in row["rejection_reason"].split("|")
        )),
    }


def summarize_groups(scores):
    result = {}
    for key in GROUPS:
        rows = [row for row in scores if row["group"] == key and row["status"] == "ok"]
        train_rows = [row for row in rows if row["split"] == "train"]
        def summarize(block):
            return {
                "n": len(block),
                "raw_hold_at_least_one": sum(min(row["ab_mse_raw"], row["bc_mse_raw"]) <= 2 for row in block),
                "pooled_hold_at_least_one": sum(row["ab_pool_hold"] or row["bc_pool_hold"] for row in block),
                "pooled_hold_exactly_one": sum(row["ab_pool_hold"] != row["bc_pool_hold"] for row in block),
                "raw_vs_pooled_disagreement_pairs": sum(
                    (row[f"{pair}_mse_raw"] <= 2) != row[f"{pair}_pool_hold"]
                    for row in block for pair in ("ab", "bc")
                ),
                "metrics": {name: quantiles([row[name] for row in block]) for name in (
                    "ac_p95_px", "ac_scene_p95_px", "ac_valid_fb_pct", "ac_foreground_coverage_pct",
                    "ac_crop_escape_pct", "manifest_asym", "local_block_asym_p95"
                )},
            }
        result[key] = {"all": summarize(rows), "train_only": summarize(train_rows)}
    return result


def empirical_screen(scores):
    train = [row for row in scores if row["split"] == "train" and row["status"] == "ok"
             and row.get("sdr_screen_eligible") not in (False, "False")]
    hold = [row for row in train if row["group"] == "rej_hold_grain"]
    accel = [row for row in train if row["group"] == "rej_nonlinear_accel"]

    def hit(row, mean):
        return any(float(row[f"{pair}_pool_mae"]) <= 255 * mean
                   and float(row[f"{pair}_pool_p995"]) <= 255 * POOL_P995 for pair in ("ab", "bc"))

    grid = []
    for mean in (0.003, 0.005, 0.007, POOL_MEAN, 0.012, 0.015, 0.020):
        hold_rate = sum(hit(row, mean) for row in hold) / len(hold) if hold else None
        accel_rate = sum(hit(row, mean) for row in accel) / len(accel) if accel else None
        grid.append({
            "mean_rgb_0_1_max": mean, "hold_candidate_flag_fraction": hold_rate,
            "accel_candidate_flag_fraction": accel_rate,
            "candidate_balanced_agreement": (hold_rate + 1 - accel_rate) / 2 if hold and accel else None,
        })
    observed = [item for item in grid if item["candidate_balanced_agreement"] is not None]
    best = max(observed, key=lambda item: (item["candidate_balanced_agreement"], -abs(item["mean_rgb_0_1_max"] - POOL_MEAN))) if observed else None
    return {
        "status": "heuristic label agreement only; audit candidate grid before operational adoption",
        "n_candidate_hold": len(hold), "n_candidate_accel": len(accel),
        "existing_pool_threshold": next(item for item in grid if item["mean_rgb_0_1_max"] == POOL_MEAN),
        "candidate_threshold_for_visual_audit": best,
        "threshold_sensitivity": grid,
        "foreground_1080p_p95_by_candidate": {
            label: quantiles([float(row["ac_p95_px"]) for row in rows if row.get("ac_p95_px") not in ("", None)])
            for label, rows in (("hold", hold), ("accel", accel))
        },
    }

def render_figures(funnel, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), layout="constrained")
    items = funnel["funnel"]
    sets = ("clean", "rejected", "smear_context")
    bars = axes[0].bar(("Strict clean", "Ditolak", "Konteks smear"), [items[k]["rows"] for k in sets],
                       color=("#327060", "#b65e45", "#b49c46"))
    axes[0].bar_label(bars, padding=4)
    axes[0].set(ylim=(0, max(items[k]["rows"] for k in sets) * 1.2),
                ylabel="Jumlah triplet", title="Hasil penyaringan triplet")
    for split, color in zip(SPLITS, ("#327060", "#5178a8", "#b65e45")):
        record = funnel["distributions"][split]
        shares = sorted((100 * value / record["n"] for value in record["franchises"].values()), reverse=True)
        axes[1].plot(range(1, 1 + len(shares)), shares, "o-", label=split, color=color)
    axes[1].set(xlabel="Peringkat waralaba dalam split", ylabel="% triplet per split",
                title="Konsentrasi triplet menurut waralaba")
    axes[1].legend()
    fig.savefig(OUT / "fig_eda01_funnel_and_franchises.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, layout="constrained")
    for i, (group, label) in enumerate(GROUPS.items()):
        subset = [row for row in scores if row["status"] == "ok" and row["group"] == group]
        rng = np.random.default_rng(420 + i)
        for axis, field in zip(ax, ("ac_p95_px", "local_block_asym_p95")):
            values = [row[field] for row in subset if row[field] is not None]
            axis.scatter(i + rng.uniform(-0.17, 0.17, len(values)), values, s=14, alpha=0.55, color="#327060")
            if values:
                axis.plot([i - 0.23, i + 0.23], [np.median(values)] * 2, color="#a94f39", lw=2)
    ax[0].set(ylabel="p95 perpindahan, px 1080p", title="Gerak A→C di area yang bergerak relatif terhadap kamera")
    ax[1].set(ylabel="p95 rasio MAE per tile", title="Asimetri lokal A–B terhadap B–C pada tile aktif 8×8")
    ax[1].set_xticks(range(len(GROUPS)), list(GROUPS.values()), rotation=19, ha="right")
    fig.savefig(OUT / "fig_eda02_displacement_and_asymmetry.png", dpi=170)
    plt.close(fig)


def render_contact(results):
    from PIL import Image, ImageDraw
    # All audit groups share one viewable deliverable. Each sample is one ABC strip.
    width, cell_w, cell_h = 1800, 448, 105
    per_row = 4
    groups = {key: [item for item in results if item[1]["group"] == key] for key in GROUPS}
    grid_height = sum(36 + ((len(items) + per_row - 1) // per_row) * cell_h for items in groups.values())
    canvas = Image.new("RGB", (width, grid_height + 40), "#f2f1eb")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 9), "Stage B1 | Potongan A / B / C, urutan waktu kiri ke kanan. Label kelompok adalah kandidat audit.",
              fill="#152d27")
    top = 40
    for key, items in groups.items():
        draw.text((8, top + 4), f"{GROUPS[key]} ({len(items)} sampel)", fill="#152d27")
        top += 36
        for i, (_, row, thumbs) in enumerate(items):
            x, y = 4 + (i % per_row) * cell_w, top + (i // per_row) * cell_h
            if thumbs is not None:
                for j, thumb in enumerate(thumbs):
                    canvas.paste(Image.fromarray(thumb), (x + j * 146, y))
            else:
                draw.text((x, y + 20), "Dekode gagal", fill="#ad3820")
            hold = f"{int(row['ab_pool_hold'])}/{int(row['bc_pool_hold'])}" if thumbs is not None else "--"
            draw.text((x, y + 83), f"{row['sample_id']} | {row['split']} | pooled hold AB/BC {hold}", fill="#152d27")
        top += ((len(items) + per_row - 1) // per_row) * cell_h
    canvas.save(OUT / "contact_sheet_hold_vs_accel.png", optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-group", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.per_group < 1 or args.workers < 1:
        parser.error("per-group and workers must be positive")
    cv2.setNumThreads(1)
    data, paths, hashes = load_sources()
    table, overview = profile_dataset(data)
    samples, pool_sizes = build_samples(data, args.per_group, args.seed)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(audit_row, samples), 1):
            results.append(result)
            if i % 25 == 0 or i == len(samples):
                print(f"{i}/{len(samples)} | successful: {sum(item[1]['status'] == 'ok' for item in results)}", flush=True)
    after = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if after != hashes:
        raise RuntimeError("Input changed during audit")
    tech = [item[0] for item in results]
    scores = [item[1] for item in results]
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "eda_franchise_and_funnel.csv", table)
    write_csv(OUT / "eda_pts_and_10bit_audit.csv", tech)
    write_csv(OUT / "sample_audit_metrics.csv", scores)
    render_figures(overview, scores)
    render_contact(results)
    successful = [row for row in tech if row["status"] == "ok"]
    summary = {
        **overview, "sample_seed": args.seed, "sample_per_group": args.per_group, "sample_pool_sizes": pool_sizes,
        "sample_requested": len(samples), "sample_succeeded": len(successful),
        "probed_franchises": len({row["franchise"] for row in successful}),
        "decode_metadata": {
            "pixel_formats_by_sample": dict(Counter(row["pix_fmt"] for row in successful)),
            "color_spaces_by_sample": dict(Counter(row["color_space"] for row in successful)),
            "range_tags_by_sample": dict(Counter(row["color_range"] for row in successful)),
            "monotonic_pts_samples": sum(row["pts_strict"] for row in successful),
            "missing_pts_samples": sum(row["n_missing_pts"] > 0 for row in successful),
            "non_sdr_color_override_samples": sum(not row["sdr_screen_eligible"] for row in successful),
            "off_midpoint_gt_0_02_samples": sum(row["t_pts"] is not None and abs(row["t_pts"] - 0.5) > 0.02
                                               for row in successful),
            "off_median_steps_samples": sum(row["n_irregular_steps"] > 0 for row in successful),
            "non_midpoint_pts_samples": sum(row["t_pts"] is not None and abs(row["t_pts"] - 0.5) > 0.001
                                          for row in successful),
        },
        "sample_group_metrics": summarize_groups(scores),
        "method": {
            "device": "CPU", "flow": "OpenCV DIS FAST bidirectional (960x540 full-frame -> 1080p units)",
            "foreground_proxy": "FB-valid tracks at least 2 work-grid px from dominant partial affine and motion >= 1 work-grid px",
            "crop_escape_denominator": "foreground and FB-valid source tracks within a shared 512x512 crop centered at median trajectory midpoint",
            "local_asymmetry": "p95 of max/min paired MAEs on 8x8 active tiles; active max >= 5, min floor 1",
            "pts": "original ffprobe presentation ticks, not nominal frame rate; irregular steps differ by more than one stream tick",
            "decode": "explicit BT.709 matrix, tagged range or limited fallback, zscale error diffusion to 8-bit before RGB",
        },
        "recommendations": {
            "raw_mse_2": "Compare as a legacy candidate signal. Do not use as a standalone reject rule.",
            "dedup_candidate": {"pool": 8, "mean_rgb_0_1_max": POOL_MEAN, "p995_rgb_0_1_max": POOL_P995,
                                "status": "existing heuristic, uncalibrated for B2"},
            "local_hold": "Review pooled flags with local motion and camera compensation; never label acceleration from asymmetry alone.",
            "motion_budget": "Use 1080p foreground displacement and expected in-crop track coverage. No validated universal threshold.",
            "timestep": "Use ordered PTS numerator and denominator and require valid decoded A/B/C indices.",
            "calibration_split": "train only after independent visual labels; retain val/test for reporting.",
        },
        "train_only_empirical_screen": empirical_screen(scores),
        "source_hashes": hashes, "sources_unchanged_during_run": True,
        "historical_test_hash_matches": hashes["test"] == data["manifest"]["test_csv_sha256"],
    }
    (OUT / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    if not successful:
        parser.exit(1, "No sample was successfully decoded and profiled.\n")


if __name__ == "__main__":
    main()



