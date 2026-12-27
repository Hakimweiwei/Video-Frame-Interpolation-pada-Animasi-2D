"""Build read-only joins and a diagnostic motion proxy for frozen Stage 02 v2."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "04_TRIPLETS/v2"
VISUAL = ROOT / "08_VISUAL_COMPARISON"
DENSE = VISUAL / "stage_ab_calib/b1_300_raft_dense_flow_metrics.csv"
VAL600 = ROOT / "05_PATCHES_384/val_1080p/val_manifest.csv"
NOHEAD = VISUAL / "stage_c_prep/val600_raft_splat_nohead.csv"
ARTIFACT_ROOTS = (VISUAL, ROOT / "10_TEST_INPUT", ROOT / "11_TEST_OUTPUT")
MEDIA_SUFFIXES = {".avi", ".gif", ".jpg", ".jpeg", ".mkv", ".mov", ".mp4", ".png", ".webm", ".webp"}
CLIP_RE = re.compile(r"(?<![A-Z0-9])CLIP_\d+(?![0-9])", re.IGNORECASE)
EPISODE_KEYS = ("Series_Group_ID", "Series_ID", "Episode_ID")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index(rows, key="triplet_id"):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key} in source table")
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_frame_join(left, right, triplet_id):
    keys = ("clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C")
    if any(left[key] != right[key] for key in keys):
        raise ValueError(f"Frame identity mismatch: {triplet_id}")


def media_exposure():
    evidence = defaultdict(set)
    for folder in ARTIFACT_ROOTS:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in folder.rglob("*"):
            if path.suffix.lower() not in MEDIA_SUFFIXES or not path.is_file():
                continue
            relpath = path.relative_to(ROOT).as_posix()
            for match in CLIP_RE.findall(relpath):
                evidence[match.upper()].add(relpath)
    return evidence


def exposure_fields(rows, seen):
    clips = {}
    for row in rows:
        clip_id = row["clip_id"]
        key = tuple(row[name] for name in EPISODE_KEYS)
        if clip_id in clips and clips[clip_id] != key:
            raise ValueError(f"Clip maps to multiple episodes: {clip_id}")
        clips[clip_id] = key
    seen_keys = {clips[clip_id] for clip_id in clips.keys() & seen}
    seen_episode_ids = {key[-1] for key in seen_keys}
    return {clip_id: dict(
        is_unseen_clip_visual_diag=clip_id not in seen,
        is_unseen_episode_visual_diag=key[-1] not in seen_episode_ids,
        is_unseen_series_episode_visual_diag=key not in seen_keys,
    ) for clip_id, key in clips.items()}


def conservative_rescue(row):
    if row["route_v2"] != "rescued_asymmetry":
        return None
    value = float(row["local_block_asym_p95"])
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid rescue score")
    return value <= 30.0


def fit_motion(points):
    grouped = defaultdict(list)
    for score, pixels in points:
        if not math.isfinite(score) or not math.isfinite(pixels) or score < 0 or pixels < 0:
            raise ValueError("Invalid motion calibration pair")
        grouped[score].append(pixels)
    scores = sorted(grouped)
    if len(scores) < 2:
        raise ValueError("Need at least two distinct motion scores")
    means = [float(np.mean(grouped[score])) for score in scores]
    weights = [len(grouped[score]) for score in scores]
    return scores, isotonic_regression(means, weights=weights).x


def predict(model, score):
    scores, values = model
    if not scores[0] <= score <= scores[-1]:
        return None
    return float(np.interp(score, scores, values))


def flow_observations(dense, partitions):
    observations = {split: {} for split in ("train", "val")}
    for row in dense:
        split = row["split"]
        if split not in observations or row["sdr_screen_eligible"] != "True":
            continue
        anchor = partitions[split].get(row["triplet_id"])
        if anchor is None:
            continue
        if (row["clip_id"], row["franchise"]) != (anchor["clip_id"], anchor["Series_Group_ID"]):
            raise ValueError(f"Dense flow identity mismatch: {row['triplet_id']}")
        if row["triplet_id"] in observations[split]:
            raise ValueError(f"Duplicate dense flow: {row['triplet_id']}")
        observations[split][row["triplet_id"]] = row
    return observations


def comparable_points(rows, observed):
    return [(float(rows[triplet_id]["motion_score"]), float(flow["ac_fg_p95_px"]))
            for triplet_id, flow in observed.items() if flow["ac_fg_mask_mode"] == "strict_fg"]


def fit_diagnostics(points, model):
    preds = [(pred, y) for x, y in points if (pred := predict(model, x)) is not None]
    mae = float(np.mean([abs(pred - y) for pred, y in preds])) if preds else None
    return len(preds), mae


def main():
    manifest_path = V2 / "split_manifest_v2.json"
    frozen = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    protected = {V2 / name: value for name, value in frozen["files_sha256"].items()}
    protected[manifest_path] = digest(manifest_path)
    old_test = ROOT / "04_TRIPLETS/test_triplets.csv"
    protected[old_test] = frozen["source_sha256"]["04_TRIPLETS/test_triplets.csv"]

    def assert_sources_frozen():
        if any(digest(path) != value for path, value in protected.items()):
            raise ValueError("Frozen source digest mismatch")

    assert_sources_frozen()
    parts = {split: index(read(V2 / f"{split}_triplets_v2.csv")) for split in ("train", "val", "test")}
    old_ids = set(index(read(old_test)))
    c4_csv = ROOT / "07_EVALUATION/_arsip_v1/summary_metrics_finetuned.csv"
    if not c4_csv.is_file():
        c4_csv = ROOT / "07_EVALUATION/summary_metrics_finetuned.csv"
    c4_ids = set(index(read(c4_csv)))
    if c4_ids != old_ids or not old_ids <= parts["test"].keys():
        raise ValueError("Expected complete historical C4 test ID provenance")

    dense = read(DENSE)
    evidence = media_exposure()
    for row in dense:
        evidence[row["clip_id"]].add("09_FIGURES/eda_v2/contact_sheet_hold_vs_accel.png#" + row["sample_id"])
    exposures = exposure_fields(parts["test"].values(), set(evidence))

    observed = flow_observations(dense, parts)
    train = comparable_points(parts["train"], observed["train"])
    val = comparable_points(parts["val"], observed["val"])
    model = fit_motion(train)

    val600 = index(read(VAL600))
    nohead = index(read(NOHEAD))
    if val600.keys() != nohead.keys() or len(val600) != 600:
        raise ValueError("Val-600 controls lack exact bijection")
    for triplet_id, row in val600.items():
        anchor = parts["val"][triplet_id]
        validate_frame_join(row, anchor, triplet_id)
        control = nohead[triplet_id]
        if (row["clip_id"], row["Series_Group_ID"]) != (control["clip_id"], control["Series_Group_ID"]):
            raise ValueError(f"Val-600 RAFT identity mismatch: {triplet_id}")
    val_mean = {tid: float(row["mean_flow_px_raft"]) for tid, row in nohead.items()}

    def derive(row):
        triplet_id, split = row["triplet_id"], row["split"]
        flow = observed.get(split, {}).get(triplet_id)
        measured = float(flow["ac_fg_p95_px"]) if flow and flow["ac_fg_mask_mode"] == "strict_fg" else None
        return dict(
            triplet_id=triplet_id, clip_id=row["clip_id"], split=split,
            **{key: row[key] for key in (*EPISODE_KEYS, "idx_A", "idx_B", "idx_C",
                                         "t_pts", "stratum_v2", "route_v2", "motion_score")},
            pass_conservative_rescue_30=conservative_rescue(row),
            ac_fg_p95_px_measured=measured,
            ac_fg_valid_fb_pct=flow["ac_valid_fb_pct"] if flow else None,
            ac_fg_mask_mode=flow["ac_fg_mask_mode"] if flow else None,
            is_extreme_motion_400_px_measured=measured >= 400 if measured is not None else None,
            is_extreme_motion_900_px_measured=measured >= 900 if measured is not None else None,
            ac_fg_p95_px_train_proxy=predict(model, float(row["motion_score"])),
            ac_mean_bidir_px_val600=val_mean.get(triplet_id),
        )

    test, fit_table = [], []
    for row in parts["test"].values():
        record = derive(row)
        tid, clip_id = row["triplet_id"], row["clip_id"]
        record.update(exposures[clip_id], visual_diag_evidence=" | ".join(sorted(evidence.get(clip_id, ()))),
                      is_in_historical_c4_quantitative_eval=tid in c4_ids,
                      is_new_v2_rescue_not_in_v1=tid not in old_ids and row["route_v2"] == "rescued_asymmetry")
        test.append(record)
    for split in ("train", "val"):
        fit_table.extend(derive(row) for row in parts[split].values())

    assert_sources_frozen()
    write(V2 / "derived_test_evaluation_strata_v2.csv", test)
    write(V2 / "derived_train_val_strata_v2.csv", fit_table)
    summary = {
        "calibration_train": len(train), "calibration_test_samples_used": 0, "check_val": len(val),
        "train_support_motion_score": list(map(float, (model[0][0], model[0][-1]))),
        "train_proxy_max_px": float(max(model[1])),
        "val_measurement_mae_n_and_px": fit_diagnostics(val, model),
        "rank_check_val600_score_vs_bidir_mean": float(spearmanr(
            [float(parts["val"][tid]["motion_score"]) for tid in val_mean], list(val_mean.values())).statistic),
        "val600_max_bidir_mean": max(val_mean.values()),
        "train_val_measured_at_400": {split: sum(r["split"] == split and r["is_extreme_motion_400_px_measured"]
                                              is True for r in fit_table) for split in ("train", "val")},
        "conservative_rescue": {split: sum(r["split"] == split and r["pass_conservative_rescue_30"] is True
                                         for r in test + fit_table) for split in parts},
        "unseen_episode_ids": sorted({r["Episode_ID"] for r in test if r["is_unseen_episode_visual_diag"]}),
        "unseen_episode_clips": len({r["clip_id"] for r in test if r["is_unseen_episode_visual_diag"]}),
        "unseen_episode_triplets": sum(r["is_unseen_episode_visual_diag"] for r in test),
        "unseen_full_episode_keys": len({tuple(r[key] for key in EPISODE_KEYS) for r in test
                                        if r["is_unseen_series_episode_visual_diag"]}),
        "unseen_full_episode_clips": len({r["clip_id"] for r in test if r["is_unseen_series_episode_visual_diag"]}),
        "unseen_full_episode_triplets": sum(r["is_unseen_series_episode_visual_diag"] for r in test),
        "unseen_clips": len({r["clip_id"] for r in test if r["is_unseen_clip_visual_diag"]}),
        "new_rescues": sum(r["is_new_v2_rescue_not_in_v1"] for r in test),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
