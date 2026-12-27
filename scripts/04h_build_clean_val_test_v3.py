"""Val v3 bersih (frame penuh 1080p) dan Test-Clean-v3 (manifest saja) dengan filter karakter-gerak v5.

Skrip ini memakai ulang 04g (decode BT.709, penggalian step-1/step-2, append_progress,
sample_clips_per_anime, filter_fingerprint) dan 04f (PersonDetector, load_segmenter, write_sheet) secara
read-only lewat importlib. Bedanya dengan 04g:
  * sumber adalah ``val_triplets_v2.csv`` / ``test_triplets_v2.csv`` beku (SHA-256 + sensus SDR 1080p);
  * ``--split val`` menyimpan frame penuh 1920x1080 (WebP lossless) karena evaluasi dilakukan di 1080p;
    ROI karakter 576x576 (``x0``, ``y0``) tetap dicatat di manifest;
  * ``--split test`` default hanya menulis manifest (Test v2 beku tidak disentuh);
  * kolom ``in_v2_manifest`` menandai triplet yang juga ada di manifest v2 split yang sama.
"""
import argparse
import csv
import importlib.util
import json
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load_module("build_clean_train_v3", ROOT / "scripts/04g_build_clean_train_dataset_v3.py")
pilot = build.pilot
CROP = build.CROP
DEVICES = build.DEVICES

SPLIT_MANIFEST = build.SPLIT_MANIFEST
CENSUS_CSV = build.CENSUS_CSV
CLIPS_DIR = build.CLIPS_DIR
SDR_PREFIX = build.SDR_PREFIX
SPLIT_CSVS = {s: Path(f"04_TRIPLETS/v2/{s}_triplets_v2.csv") for s in ("train", "val", "test")}
# Val lives beside (not inside) the 04g Train output: `04g --overwrite` removes 05_PATCHES_576_V3_CLEAN wholesale.
SPLITS = {
    "val": {"output": ROOT / "05_PATCHES_V3_EVAL/val_1080p_v3", "save_frames": True,
            "manifest": "val_v3_clean_manifest.csv"},
    "test": {"output": ROOT / "04_TRIPLETS/v3_eval/test_v3_clean", "save_frames": False,
             "manifest": "test_v3_clean_manifest.csv",
             # --save-frames writes 1080p WebPs: keep them out of 04_TRIPLETS/
             "output_frames": ROOT / "05_PATCHES_V3_EVAL/test_1080p_v3"},
}
MARKER_NAME = ".04h_split_marker.json"
FRAMES_DIR = "frames"
PROGRESS_NAME = build.PROGRESS_NAME
MANIFEST_EVERY = build.MANIFEST_EVERY
DEFAULT_MIN_GAP = build.DEFAULT_MIN_GAP
FRAME_W, FRAME_H = 1920, 1080
MANIFEST_COLUMNS = build.MANIFEST_COLUMNS + ["video_path", "color_range", "frame_width", "frame_height",
                                             "in_v2_manifest"]


# ---------------------------------------------------------------------------------------------- sources
def _verified_csv(root, rel, manifest):
    expected = manifest.get("files_sha256", {}).get(rel.name)
    actual = build.sha256_file(root / rel)
    if not expected or actual != expected:
        raise ValueError(f"SHA-256 {rel.name} tidak cocok dengan {SPLIT_MANIFEST.name}: {actual} != {expected}")
    return build.read_csv(root / rel)


def load_eligible_split_clips(split, root=ROOT):
    """Clips of ``split`` (val/test) that pass the frozen-manifest hashes and the SDR 1080p census.

    Returns ``(clips, rejected, v2_triplets)``; ``v2_triplets`` = {(clip_id, idx_A, idx_B, idx_C)} of the
    split's v2 manifest. Any clip that also appears in another split's manifest is rejected (zero leakage).
    """
    if split not in SPLITS:
        raise ValueError(f"split harus salah satu dari {sorted(SPLITS)}, didapat {split!r}")
    root = Path(root)
    manifest = json.loads((root / SPLIT_MANIFEST).read_text(encoding="utf-8"))
    census_expected = manifest.get("source_sha256", {}).get(CENSUS_CSV.as_posix())
    census_actual = build.sha256_file(root / CENSUS_CSV)
    if not census_expected or census_actual != census_expected:
        raise ValueError(f"SHA-256 {CENSUS_CSV.name} tidak cocok dengan {SPLIT_MANIFEST.name}: "
                         f"{census_actual} != {census_expected}")
    rows = _verified_csv(root, SPLIT_CSVS[split], manifest)
    other_ids = set()
    for other in SPLIT_CSVS:
        if other != split:
            other_ids |= {r["clip_id"] for r in _verified_csv(root, SPLIT_CSVS[other], manifest)}
    census = {row["clip_id"]: row for row in build.read_csv(root / CENSUS_CSV)}
    safe_dir = (root / CLIPS_DIR).resolve()

    per_clip, rejected, v2_triplets = {}, {}, set()
    for row in rows:
        clip_id = row["clip_id"]
        if clip_id in rejected:
            continue
        reason = None
        if row.get("split") != split or not row.get("color_policy_v2", "").startswith(SDR_PREFIX):
            reason = "manifest_wrong_split_or_not_sdr"
        elif clip_id in other_ids:
            reason = "leak_other_split"
        elif clip_id in per_clip:
            if (row["Series_Group_ID"], row["video_path"]) != (per_clip[clip_id]["Series_Group_ID"],
                                                              per_clip[clip_id]["video_path"]):
                reason = "manifest_inconsistent"
            else:
                v2_triplets.add((clip_id, int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])))
                continue
        if reason is None:
            color = census.get(clip_id)
            if color is None:
                reason = "missing_census"
            elif color["split"] != split:
                reason = "census_wrong_split"
            elif color["status"] != "ok":
                reason = "census_status"
            elif not color["color_policy"].startswith(SDR_PREFIX):
                reason = "not_sdr"
            elif (color["width"], color["height"]) != (str(FRAME_W), str(FRAME_H)):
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
            v2_triplets = {t for t in v2_triplets if t[0] != clip_id}
            continue
        per_clip[clip_id] = {"clip_id": clip_id, "Series_Group_ID": row["Series_Group_ID"],
                             "video_path": row["video_path"], "path": color["path"],
                             "abs_path": str((root / color["path"]).resolve()),
                             "color_range": color["color_range"], "width": FRAME_W, "height": FRAME_H}
        v2_triplets.add((clip_id, int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])))
    clips = sorted(per_clip.values(), key=lambda c: (c["Series_Group_ID"], c["clip_id"]))
    return clips, rejected, v2_triplets


# ---------------------------------------------------------------------------------------------- output
def default_output(split, save_frames):
    spec = SPLITS[split]
    if save_frames and "output_frames" in spec:
        return spec["output_frames"]
    return spec["output"]


def _read_marker(output):
    try:
        return json.loads((Path(output) / MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def prepare_split_output(output, split, resume=False, overwrite=False):
    """Create/validate a 04h output folder for ``split``.

    Refuses the 04g Train output (or any folder inside/around it, or one holding a Train manifest), and only
    resumes / overwrites folders carrying this tool's marker for the same split, so val, test and Train
    results can never be mixed or deleted by mistake.
    """
    if split not in SPLITS:
        raise ValueError(f"split harus salah satu dari {sorted(SPLITS)}, didapat {split!r}")
    if resume and overwrite:
        raise ValueError("--resume dan --overwrite tidak boleh dipakai bersamaan.")
    output = Path(output)
    target = output.resolve()
    train_out = Path(build.DEFAULT_OUTPUT).resolve()
    if target.is_relative_to(train_out) or train_out.is_relative_to(target):
        raise ValueError(f"Menolak output {target}: tumpang tindih dengan keluaran Train 04g ({train_out}).")
    expected = {"tool": "04h", "split": split}
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(f"Output bukan direktori: {output}")
        if (output / build.MANIFEST_NAME).exists():
            raise ValueError(f"Menolak output {output}: berisi manifest Train 04g ({build.MANIFEST_NAME}).")
        if any(output.iterdir()):
            marker = _read_marker(output)
            if marker != expected:
                raise FileExistsError(f"Menolak {output}: bukan keluaran 04h split {split} "
                                      f"(penanda {MARKER_NAME} = {marker}).")
            if overwrite:
                shutil.rmtree(output)
            elif not resume:
                raise FileExistsError(f"Output sudah berisi berkas: {output}. Pakai --resume atau --overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    marker_path = output / MARKER_NAME
    if _read_marker(output) != expected:
        tmp = marker_path.with_name(marker_path.name + ".tmp")
        tmp.write_text(json.dumps(expected), encoding="utf-8")
        os.replace(tmp, marker_path)
    return output


def _safe_component(name):
    if not name or name in (".", "..") or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError(f"Nama komponen path tidak aman: {name!r}")
    return name


def clip_frames_dir(output, clip):
    return (Path(output) / FRAMES_DIR / _safe_component(clip["Series_Group_ID"])
            / _safe_component(clip["clip_id"]))


def remove_clip_frames(output, clip):
    """Delete this clip's previous frames (interrupted/outdated run). Refuses symlinks and escapes."""
    target = clip_frames_dir(output, clip)
    if target.is_symlink():
        raise ValueError(f"Menolak menghapus symlink: {target}")
    if not target.exists():
        return False
    base = (Path(output) / FRAMES_DIR).resolve()
    resolved = target.resolve()
    if resolved == base or not resolved.is_relative_to(base) or not target.is_dir():
        raise ValueError(f"Menolak menghapus di luar {base}: {resolved}")
    shutil.rmtree(target)
    return True


def _save_webp(path, array, webp_quality):
    tmp = path.with_suffix(".tmp.webp")
    image = Image.fromarray(np.ascontiguousarray(array))
    if webp_quality > 0:
        image.save(tmp, "WEBP", quality=int(webp_quality), method=1)
    else:
        image.save(tmp, "WEBP", lossless=True, quality=0, method=0)
    os.replace(tmp, path)


def clip_rows(output, clip, frames, accepted, v2_triplets, save_frames, webp_quality=0):
    rows = []
    for item in accepted:
        rels = ["", "", ""]
        if save_frames:
            dest = clip_frames_dir(output, clip)
            dest.mkdir(parents=True, exist_ok=True)
            tid = build.triplet_id(clip["clip_id"], item["step"], item["idx"])
            rels = []
            for name, i in zip("ABC", item["idx"]):
                path = dest / f"{tid}_{name}.webp"
                _save_webp(path, frames[i], webp_quality)
                rels.append(path.relative_to(output).as_posix())
        row = build.manifest_row(clip, item, rels)
        h, w = frames[item["idx"][0]].shape[:2]
        row.update(video_path=clip["video_path"], color_range=clip["color_range"], frame_width=w,
                   frame_height=h, in_v2_manifest=(clip["clip_id"], *item["idx"]) in v2_triplets)
        rows.append(row)
    return rows


def build_config(split, save_frames, segmenter, max_per_clip, min_gap, enable_step2, webp_quality):
    config = build.build_config(segmenter, max_per_clip, min_gap, enable_step2, webp_quality)
    config.update(split=split, save_frames=bool(save_frames), prefilter={
        "THUMB_SIZE": build.THUMB_SIZE, "MIN_THUMB_STEP": build.MIN_THUMB_STEP, "HOLD_THUMB": build.HOLD_THUMB,
        "MAX_HSV_STEP": build.MAX_HSV_STEP, "MAX_HSV_SKIPPED": build.MAX_HSV_SKIPPED,
        "STEP2_REASONS": build.STEP2_REASONS})
    return json.loads(json.dumps(config))  # tuples -> lists, identical to what the progress file stores


def load_progress(output, config=None):
    """Latest record per clip made under ``config`` whose saved frames (if any) are all on disk."""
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
            continue  # torn last line from a crash
        latest[record["clip_id"]] = record
    complete = {}
    for clip_id, record in latest.items():
        if config is not None and record.get("config") != config:
            continue
        rels = [row[f"rel_{k}"] for row in record["rows"] for k in "ABC" if row[f"rel_{k}"]]
        if all((Path(output) / rel).is_file() for rel in rels):
            complete[clip_id] = record
    return complete


def write_manifest(output, records, name):
    rows = [row for clip_id in sorted(records) for row in records[clip_id]["rows"]]
    path = Path(output) / name
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return len(rows)


def _roi_tiles(frames, row):
    x, y = int(row["x0"]), int(row["y0"])
    return [np.ascontiguousarray(f[y:y + CROP, x:x + CROP]) for f in frames]


def write_audit_sheets(output, records, split, clips_by_id, decode_fn, seed=20261211, per_anime=12, summary=20):
    """ROI (576x576) cards per anime + one summary. Frames come from saved WebPs, or are re-decoded only for
    the sampled clips when running ``--manifest-only``."""
    output = Path(output)
    sheet_dir = output / "audit_sheets"
    sheet_dir.mkdir(exist_ok=True)
    rng = random.Random(seed)
    by_anime = defaultdict(list)
    for record in records.values():
        for row in record["rows"]:
            by_anime[row["Series_Group_ID"]].append(row)
    picks = {a: rng.sample(sorted(rows, key=lambda r: r["triplet_id"]), min(per_anime, len(rows)))
             for a, rows in sorted(by_anime.items())}

    tiles = {}
    for anime in sorted(picks):
        need_decode = defaultdict(list)
        for row in picks[anime]:
            if all(row[f"rel_{k}"] and (output / row[f"rel_{k}"]).is_file() for k in "ABC"):
                frames = []
                for k in "ABC":
                    with Image.open(output / row[f"rel_{k}"]) as image:
                        frames.append(np.asarray(image.convert("RGB")))
                tiles[row["triplet_id"]] = _roi_tiles(frames, row)
            else:
                need_decode[row["clip_id"]].append(row)
        for clip_id, rows in sorted(need_decode.items()):
            frames = decode_fn(clips_by_id[clip_id])
            for row in rows:
                idx = (int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"]))
                tiles[row["triplet_id"]] = _roi_tiles([frames[i] for i in idx], row)
            del frames

    def cards(rows):
        return [(r["triplet_id"], [Image.fromarray(t) for t in tiles[r["triplet_id"]]]) for r in rows]

    tag = split.upper()
    written = []
    for anime in sorted(picks):
        path = sheet_dir / f"00_AUDIT_{tag}_{anime}.png"
        pilot.write_sheet(path, cards(picks[anime]))
        written.append(path)
    pool, round_robin = {a: list(p) for a, p in picks.items()}, []
    while len(round_robin) < summary and any(pool.values()):
        for anime in sorted(pool):
            if pool[anime] and len(round_robin) < summary:
                round_robin.append(pool[anime].pop(0))
    if round_robin:
        path = sheet_dir / f"00_AUDIT_{tag}_ALL_SUMMARY.png"
        pilot.write_sheet(path, cards(round_robin))
        written.append(path)
    return written


def run_split(clips, output, split, detector, segmenter=None, v2_triplets=frozenset(), save_frames=None,
              decode_fn=None, assess_fn=None, resume=False, max_per_clip=6, min_gap=DEFAULT_MIN_GAP,
              enable_step2=True, webp_quality=0, seed=20261211, log=print):
    """Mine clean triplets for a val/test split. Returns the final records."""
    output = Path(output)
    save_frames = SPLITS[split]["save_frames"] if save_frames is None else bool(save_frames)
    decode_fn = decode_fn or build.decode_clip_bt709
    manifest_name = SPLITS[split]["manifest"]
    config = build_config(split, save_frames, segmenter, max_per_clip, min_gap, enable_step2, webp_quality)
    records = load_progress(output, config) if resume else {}
    stale = len(load_progress(output)) - len(records) if resume else 0
    todo = [c for c in clips if c["clip_id"] not in records]
    log(f"[04h:{split}] klip: {len(clips)} total, {len(clips) - len(todo)} sudah selesai, {len(todo)} diproses"
        + (f" ({stale} klip lama beda setelan/filter diproses ulang)" if stale > 0 else "")
        + f" | simpan frame 1080p: {'ya' if save_frames else 'tidak (manifest saja)'}", flush=True)
    started = time.time()
    for k, clip in enumerate(todo, 1):
        frames = decode_fn(clip)
        accepted, stats = build.mine_clip_triplets(frames, detector, segmenter, max_per_clip, min_gap,
                                                   enable_step2, assess_fn)
        remove_clip_frames(output, clip)  # only after mining succeeded
        rows = clip_rows(output, clip, frames, accepted, v2_triplets, save_frames, webp_quality)
        del frames
        record = {"clip_id": clip["clip_id"], "Series_Group_ID": clip["Series_Group_ID"], "rows": rows,
                  "stats": stats, "config": config, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        build.append_progress(output, record)
        records[clip["clip_id"]] = record
        if k % MANIFEST_EVERY == 0:
            write_manifest(output, records, manifest_name)
        elapsed = time.time() - started
        eta = elapsed / k * (len(todo) - k)
        total = sum(len(r["rows"]) for r in records.values())
        log(f"[04h:{split}] {k}/{len(todo)} {clip['Series_Group_ID']}/{clip['clip_id']}: +{len(rows)} "
            f"(s1={stats['accepted_step1']}, s2={stats['accepted_step2']}, frame={stats['n_frames']}) | "
            f"total {total} | ETA {eta / 60:.1f} menit", flush=True)
    n_rows = write_manifest(output, records, manifest_name)
    clips_by_id = {c["clip_id"]: c for c in clips}
    audit_records = {cid: r for cid, r in records.items() if cid in clips_by_id or save_frames}
    sheets = write_audit_sheets(output, audit_records, split, clips_by_id, decode_fn, seed)
    log(f"[04h:{split}] selesai: {n_rows} triplet bersih, {len(sheets)} lembar audit di "
        f"{output / 'audit_sheets'}", flush=True)
    return records


# ---------------------------------------------------------------------------------------------- CLI
def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument("--output", type=Path, help="Default: val -> 05_PATCHES_V3_EVAL/val_1080p_v3, "
                                                    "test -> 04_TRIPLETS/v3_eval/test_v3_clean "
                                                    "(test --save-frames -> 05_PATCHES_V3_EVAL/test_1080p_v3)")
    frames = parser.add_mutually_exclusive_group()
    frames.add_argument("--save-frames", dest="save_frames", action="store_true", default=None,
                        help="Simpan frame penuh 1920x1080 (default untuk val).")
    frames.add_argument("--manifest-only", dest="save_frames", action="store_false",
                        help="Hanya manifest + lembar audit (default untuk test).")
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--no-seg", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-per-clip", type=int, default=6)
    parser.add_argument("--min-gap", type=int, default=DEFAULT_MIN_GAP)
    parser.add_argument("--step1-only", action="store_true")
    parser.add_argument("--anime", action="append", default=[])
    parser.add_argument("--sample-per-anime", type=int, default=0)
    parser.add_argument("--limit-clips", type=int, default=0)
    parser.add_argument("--webp-quality", type=int, default=0, help="0 = lossless; 1..100 = WebP lossy.")
    parser.add_argument("--cv-threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--model-path", type=Path)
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
    save_frames = SPLITS[args.split]["save_frames"] if args.save_frames is None else args.save_frames
    output = args.output or default_output(args.split, save_frames)
    clips, rejected, v2_triplets = load_eligible_split_clips(args.split)
    if args.anime:
        unknown = set(args.anime) - {c["Series_Group_ID"] for c in clips}
        if unknown:
            parser.error(f"--anime tidak dikenal untuk split {args.split}: {sorted(unknown)}")
        clips = [c for c in clips if c["Series_Group_ID"] in set(args.anime)]
    if args.sample_per_anime:
        clips = build.sample_clips_per_anime(clips, args.sample_per_anime, args.seed)
    if args.limit_clips:
        clips = clips[:args.limit_clips]
    print(f"[04h:{args.split}] klip layak: {len(clips)} (ditolak validasi sumber: {len(rejected)})", flush=True)
    detector = pilot.PersonDetector(args.model_path, args.device)
    segmenter = None if args.no_seg else pilot.load_segmenter(args.device)
    if segmenter is not None and args.device == "cuda":
        segmenter._session()  # fail fast before touching the output folder
    output = prepare_split_output(output, args.split, args.resume, args.overwrite)
    if args.cv_threads > 0:
        cv2.setNumThreads(args.cv_threads)
    run_split(clips, output, args.split, detector, segmenter, v2_triplets, save_frames, resume=args.resume,
              max_per_clip=args.max_per_clip, min_gap=args.min_gap, enable_step2=not args.step1_only,
              webp_quality=args.webp_quality, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
