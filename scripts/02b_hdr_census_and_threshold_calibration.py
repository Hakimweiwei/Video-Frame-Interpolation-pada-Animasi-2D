"""CPU color census, review panels, and train-only hold calibration."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

b1 = importlib.import_module("scripts.02a_eda_and_sample_audit")
ROOT = b1.ROOT
OUT = ROOT / "09_FIGURES/eda_v2_calib"
FIELDS = ("pix_fmt", "color_space", "color_transfer", "color_primaries", "color_range")
UNKNOWN = {None, "", "unknown", "unspecified", "reserved"}


def color_policy(stream):
    transfer = stream.get("color_transfer")
    if transfer == "smpte2084":
        return "quarantine_hdr_pq"
    if transfer == "arib-std-b67":
        return "quarantine_hdr_hlg"
    if any(str(stream.get(key, "")).startswith("bt2020") for key in FIELDS[1:4]):
        return "quarantine_bt2020_transfer_unconfirmed"
    if any(stream.get(key) not in UNKNOWN | {"bt709", "iec61966-2-1"}
           for key in FIELDS[1:4]):
        return "quarantine_other_color"
    if stream.get("color_space") == "bt709":
        return "sdr_bt709_explicit"
    return "sdr_bt709_assumed"


def probe_stream(path):
    data = json.loads(b1.command_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height," + ",".join(FIELDS), "-of", "json", str(path),
    ]))
    return data["streams"][0]


def census_job(item):
    path, franchise, split = item
    row = dict(clip_id=path.stem, path=path.relative_to(ROOT).as_posix(),
               franchise=franchise, split=split)
    try:
        stream = probe_stream(path)
        row.update({key: stream.get(key, "unknown") for key in (*FIELDS, "width", "height")})
        row.update(status="ok", color_policy=color_policy(stream))
    except (subprocess.SubprocessError, OSError, KeyError, IndexError, ValueError) as exc:
        row.update(status=type(exc).__name__, color_policy="quarantine_probe_failure")
    return row


def census(workers):
    base = (ROOT / "02_CLIPS_APPROVED/clips").resolve()
    manifest = json.loads((ROOT / "04_TRIPLETS/split_manifest.json").read_text(encoding="utf-8-sig"))
    split_by_group = {g: split for split in b1.SPLITS for g in manifest[split]["groups"]}
    approved = {r["approved_path"].replace("\\", "/").lower(): r["Series_Group_ID"]
                for r in b1.read_csv(ROOT / "02_CLIPS_APPROVED/metadata.csv")}
    jobs = []
    for path in sorted(base.rglob("*.mp4")):
        if not path.resolve().is_relative_to(base):
            raise ValueError("Approved video resolves outside corpus")
        franchise = approved.get(path.relative_to(ROOT).as_posix().lower(), path.parent.name)
        jobs.append((path, franchise, split_by_group.get(franchise, "unmapped")))
    if not jobs:
        raise ValueError("Approved corpus is empty")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(census_job, jobs))
    b1.write_csv(OUT / "corpus_color_hdr_census.csv", rows)
    print(json.dumps(Counter(r["color_policy"] for r in rows)), flush=True)


def local_score(pair, other, textured):
    """Largest connected patch with stable edges in one interval and visible change in the other."""
    support = (pair <= 2.5) & (other >= 7.0) & textured
    _, _, components, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), connectivity=8)
    return int(components[1:, cv2.CC_STAT_AREA].max(initial=0))


def tile_features(frames):
    h, w = (dimension // 8 * 8 for dimension in frames.shape[1:3])
    tiles = frames[:, :h, :w].astype(np.float32).reshape(3, h // 8, 8, w // 8, 8, 3)
    pooled = np.abs(np.diff(tiles.mean(axis=(2, 4)), axis=0)).mean(axis=-1)
    texture = np.ptp(tiles[1].mean(axis=-1), axis=(1, 3)) >= 18
    return pooled, texture


def selected_samples():
    data, _, _ = b1.load_sources()
    items, _ = b1.build_samples(data, 50, 42)
    score_rows = b1.read_csv(b1.OUT / "sample_audit_metrics.csv")
    scores = {r["sample_id"]: r for r in score_rows}
    if set(scores) != {item[0] for item in items}:
        raise ValueError("B1 sample IDs changed")
    for sample_id, group, split, row in items:
        score = scores[sample_id]
        if (group, split, row["Series_Group_ID"]) != (score["group"], score["split"], score["franchise"]):
            raise ValueError("Reconstructed B1 group or split differs")
        hit = any(score[f"{p}_pool_hold"] == "True" for p in ("ab", "bc"))
        contextual = group in {"rej_nonlinear_accel", "mixed_cadence_probe"}
        if group == "rej_hold_grain" or (contextual and int(sample_id.split("-")[1]) <= 18) or (
                group == "accepted_strict_clean" and hit):
            yield sample_id, group, split, row, score


def panel(frames, pooled, sample_id):
    # Pick a region of maximum paired change. Use native pixels in the second row.
    activity = np.max(pooled, axis=0)
    interest = cv2.boxFilter(activity, -1, (32, 18))
    y, x = np.unravel_index(interest.argmax(), interest.shape)
    width, height = 244, 138
    x0 = min(max(0, x * 8 - width // 2), frames.shape[2] - width)
    y0 = min(max(0, y * 8 - height // 2), frames.shape[1] - height)
    diffs = np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=3)
    maps = [cv2.applyColorMap(np.uint8(np.clip(d * 5, 0, 255)), cv2.COLORMAP_INFERNO)[:, :, ::-1]
            for d in diffs]
    sheet = Image.new("RGB", (width * 5, height * 2 + 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), f"{sample_id}  |  A / B / C / |A-B| / |B-C|  |  top overview, bottom native detail", fill="white")
    for index, image in enumerate([*frames, *maps]):
        sheet.paste(Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS),
                    (width * index, 22))
        sheet.paste(Image.fromarray(image[y0:y0 + height, x0:x0 + width]),
                    (width * index, 22 + height))
    return sheet


def review_job(args):
    item, temp = args
    sample_id, group, split, row, scores = item
    path = b1.checked_path(row)
    stream = probe_stream(path)
    indices = tuple(int(row[f"idx_{letter}"]) for letter in "ABC")
    frames = b1.decode(path, indices, int(stream["width"]), int(stream["height"]),
                       "full" if stream.get("color_range") == "pc" else "limited")
    pooled, texture = tile_features(frames)
    local_ab = local_score(pooled[0], pooled[1], texture)
    local_bc = local_score(pooled[1], pooled[0], texture)
    global_score = min((float(scores[f"{p}_pool_mae"]) / 255 for p in ("ab", "bc")
                        if float(scores[f"{p}_pool_p995"]) <= 255 * b1.POOL_P995), default=1.0)
    target = group == "accepted_strict_clean" or (group == "rej_hold_grain" and
                                                  not any(scores[f"{p}_pool_hold"] == "True" for p in ("ab", "bc")))
    panel(frames, pooled, sample_id).save(temp / f"{sample_id}.jpg", quality=90)
    return dict(sample_id=sample_id, group=group, split=split, franchise=row["Series_Group_ID"],
                clip_id=row["clip_id"], idx_a=indices[0], idx_b=indices[1], idx_c=indices[2],
                color_eligible=color_policy(stream).startswith("sdr_"), evidence_panel=target,
                global_score=global_score, local_score=max(local_ab, local_bc),
                local_ab_tiles=local_ab, local_bc_tiles=local_bc)


def prepare(temp, workers):
    temp.mkdir(parents=True, exist_ok=True)
    stages = [(item, temp) for item in selected_samples()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(review_job, stages))
    (temp / "review.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"Prepared {len(rows)} visual samples", flush=True)


def evaluate(rows, name, threshold):
    counts = Counter(tp=0, fp=0, tn=0, fn=0)
    clips = set()
    for row in rows:
        label = row[f"{name}_label"]
        if not row["color_eligible"] or label not in ("positive", "negative"):
            continue
        score = row[f"{name}_score"]
        if name == "global":
            hit = score <= threshold
        else:
            hit = score >= threshold
        key = ("tp" if hit else "fn") if label == "positive" else ("fp" if hit else "tn")
        counts[key] += 1
        clips.add(row.get("clip_id", row["sample_id"]))
    n_pos, n_neg = counts["tp"] + counts["fn"], counts["tn"] + counts["fp"]
    return dict(counts, n_scored=n_pos + n_neg, n_clips=len(clips), n_abstained=len(rows) - n_pos - n_neg,
                sensitivity=counts["tp"] / n_pos if n_pos else None,
                specificity=counts["tn"] / n_neg if n_neg else None)


def fit_rule(rows, name, candidates):
    train = [row for row in rows if row["split"] == "train"]
    grid = [{"threshold": t, **evaluate(train, name, t)} for t in candidates]
    viable = [r for r in grid if r["tp"] > 0 and r["specificity"] is not None and r["fp"] == 0]
    if not viable:
        scored = [r for r in grid if r["sensitivity"] is not None and r["specificity"] is not None]
        diagnostic = max(scored, key=lambda r: (
            r["sensitivity"] + r["specificity"], -r["fp"]
        ), default=None)
        return dict(threshold=None, status="review_only", train_grid=grid, diagnostic_train=diagnostic)
    # False merges are costly. Among zero observed train FPs, prefer recall then a stricter cutoff.
    chosen = max(viable, key=lambda r: (r["tp"], -r["threshold"] if name == "global" else r["threshold"]))
    return dict(threshold=chosen["threshold"], status="candidate_for_b2", train=chosen, train_grid=grid)


def finalize(temp, annotation):
    rows = json.loads((temp / "review.json").read_text(encoding="utf-8"))
    if annotation.suffix.lower() == ".csv":
        labels = {row["sample_id"]: (row["global_label"], row["local_label"], row["visual_evidence"])
                  for row in b1.read_csv(annotation)}
    else:
        labels = json.loads(annotation.read_text(encoding="utf-8-sig"))
    expected = {item[0] for item in selected_samples()}
    rows = [row for row in rows if row["sample_id"] in expected]
    if set(labels) != expected or len(rows) != len(expected) or {r["sample_id"] for r in rows} != expected:
        raise ValueError("Annotations must cover the full visual review selection")
    for row in rows:
        global_label, local_label, note = labels[row["sample_id"]]
        if {global_label, local_label} - {"positive", "negative", "uncertain"} or not note.strip():
            raise ValueError(f"Invalid visual label for {row['sample_id']}")
        row.update(global_label=global_label, local_label=local_label, visual_evidence=note,
                   reviewer="Codex (agent)", source="A/B/C overview, native-pixel detail and paired difference maps")
    b1.write_csv(OUT / "agent_visual_audit_labels.csv", rows)
    panels = [row["sample_id"] for row in rows if row["evidence_panel"]]
    canvas = Image.new("RGB", (1220, 298 * len(panels)))
    for index, sample_id in enumerate(panels):
        with Image.open(temp / f"{sample_id}.jpg") as img:
            canvas.paste(img, (0, index * 298))
    canvas.save(OUT / "zoom_panels_clean7_and_hold19.png")
    fit = {"global": fit_rule(rows, "global", (0.003, 0.005, 0.007, 0.009, 0.012, 0.015, 0.020)),
           "local": fit_rule(rows, "local", (1, 2, 3, 4, 6, 8, 12, 16, 24))}
    census_rows = b1.read_csv(OUT / "corpus_color_hdr_census.csv")
    for name, rule in fit.items():
        cutoff = rule["threshold"]
        if cutoff is None and rule["diagnostic_train"] is not None:
            cutoff = rule["diagnostic_train"]["threshold"]
        if cutoff is not None:
            rule["held_out_threshold"] = cutoff
            rule["held_out"] = {split: evaluate([r for r in rows if r["split"] == split], name, cutoff)
                                for split in ("val", "test")}
    spec = dict(selection="Train only; zero train false positives, maximize train recall, conservative cutoff on ties. Diagnostic fallback maximizes train balanced accuracy and then minimizes false positives.",
                deployment="Null threshold disables automated merge or rejection. A diagnostic threshold only queues review and cannot modify frame eligibility. Local signals use triplets, and uncertain or quarantined observations are excluded from fitting.",
                global_feature="Minimum normalized 8x8 pooled RGB MAE over AB/BC, requiring pooled p99.5 <= 0.150 for that pair",
                local_feature="Largest 8-connected set of 8x8 native tiles, pooled RGB delta <=2.5/255 in one interval and >=7/255 in the other, middle-frame tile luma span >=18/255",
                census=dict(total=len(census_rows), policies=dict(Counter(r["color_policy"] for r in census_rows))),
                labels=dict(Counter(r["global_label"] + "/" + r["local_label"] for r in rows)),
                evidence_panels=len(panels), **fit)
    (OUT / "stage02_v2_calibrated_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {k: v for k,v in rule.items() if k != "train_grid"} for name, rule in fit.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("census", "prepare", "finalize"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "census":
        census(args.workers)
    elif args.action == "prepare":
        prepare(args.scratch, args.workers)
    else:
        finalize(args.scratch, args.annotations)


if __name__ == "__main__":
    main()
