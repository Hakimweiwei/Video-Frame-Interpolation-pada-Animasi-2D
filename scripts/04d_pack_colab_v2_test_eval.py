"""Build portable Colab code/EDA and Test/showcase archives."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
OUT = "06_CHECKPOINTS/colab_v2_r3"
CODE_TAR = "vfi_colab_v2_code_and_eda.tar"
CODE_MANIFEST = "colab_v2_code_and_eda_manifest.json"
MEDIA_TAR = "vfi_colab_v2_test_eval.tar"
MEDIA_MANIFEST = "colab_v2_test_eval_bundle_manifest.json"
TEST = "04_TRIPLETS/v2/test_triplets_v2.csv"
TEST_SHA256 = "adb481e377127d7fb824596a7efd4b04303f95010fbf07dc4a39b37290133108"
CENSUS = "09_FIGURES/eda_v2_calib/corpus_color_hdr_census.csv"
SHOWCASE = "08_VISUAL_COMPARISON/ALL_METHODS_VIDEO_SHOWCASE"
VAL_IDS = ("CLIP_0400", "CLIP_1993", "CLIP_4613", "CLIP_4514")
TEST_FRANCHISES = ("BLACK_CLOVER", "CLASSROOM_OF_THE_ELITE", "MUSHOKU_TENSEI", "UNDEAD_UNLUCK")
CODE_FILES = (
    "kurasi_manual.csv", "preflight_metadata.csv", "README_STRUKTUR_PROYEK.md",
    "AI_AGENT_GUIDE/VERIFIED_JOURNAL_REFERENCES_V2.md",
    "09_FIGURES/v2_r3/fig01_v2_dataset_split_and_hdr_curation.png",
    "09_FIGURES/v2_r3/fig02_v2_stage_a_c1_c2_ablation_progression.png",
    "08_VISUAL_COMPARISON/stage_a_gate/stage_a_summary.json",
    "08_VISUAL_COMPARISON/stage_a_gate/dists_metric.py",
    "08_VISUAL_COMPARISON/stage_c_pilot/stage_c_factorial_summary.json",
    "08_VISUAL_COMPARISON/stage_c2_rife_ablation/stage_c2_summary.json",
    "06_CHECKPOINTS/pretrained/flownet.pkl", "scripts/README_URUTAN_RUN_V2.md",
)
CODE_DIRS = ("04_TRIPLETS/v2", "09_FIGURES/eda_v2", "09_FIGURES/eda_v2_calib")
CODE_GLOBS = ("model/*.py", "scripts/*.py", "scripts/vfi_v2/*.py")
BUFFER_SIZE = 8 * 1024 * 1024


def sha256(path):
    with path.open("rb", buffering=BUFFER_SIZE) as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def tree_files(root, directory, exclude=()):
    folder = root / directory
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return {
        path.relative_to(root).as_posix()
        for path in folder.rglob("*")
        if path.is_file() and not set(path.relative_to(folder).parts) & set(exclude)
    }


def code_members(root):
    names = set(CODE_FILES)
    for directory in CODE_DIRS:
        names.update(tree_files(root, directory, ("__pycache__",)))
    for pattern in CODE_GLOBS:
        files = {path.relative_to(root).as_posix() for path in root.glob(pattern) if path.is_file()}
        if not files:
            raise ValueError(f"No sources match {pattern}")
        names.update(files)
    if TEST not in names or CENSUS not in names:
        raise ValueError("Missing Test manifest or color census")
    return names | {"scripts/__init__.py"}


def approved_clip(row, split):
    relative = PurePosixPath(row["path"])
    policy = {"sdr_bt709_explicit", "sdr_bt709_assumed"}
    if (len(relative.parts) != 4 or relative.parts[:2] != ("02_CLIPS_APPROVED", "clips")
            or relative.parts[2] in {"..", "."} or "\\" in row["path"]
            or relative.name != f"{row['clip_id']}.mp4" or row["split"] != split
            or row["status"] != "ok" or row["color_policy"] not in policy
            or (row["width"], row["height"]) != ("1920", "1080")):
        raise ValueError(f"Invalid approved {split} clip: {row['clip_id']}")
    return relative.as_posix()


def media_members(root, expected_count):
    census_rows = read_rows(root / CENSUS)
    census = {row["clip_id"]: row for row in census_rows}
    if len(census) != len(census_rows):
        raise ValueError("Duplicate clip ID in color census")
    test = {}
    franchises = set()
    for row in read_rows(root / TEST):
        clip = row["clip_id"]
        if clip not in test:
            test[clip] = approved_clip(census[clip], "test")
        if row["split"] != "test" or row["video_path"] != test[clip]:
            raise ValueError(f"Test manifest path or split differs from census: {clip}")
        franchise = row["Series_Group_ID"]
        if franchise != census[clip]["franchise"]:
            raise ValueError(f"Test franchise differs from census: {clip}")
        franchises.add(franchise)
    val = {approved_clip(census[clip], "val") for clip in VAL_IDS}
    approved = set(test.values()) | val
    if (len(test) != expected_count or len(approved) != expected_count + len(VAL_IDS)
            or franchises != set(TEST_FRANCHISES)):
        raise ValueError("Unexpected Test/Val media roster")
    names = (approved | tree_files(root, "10_TEST_INPUT")
             | tree_files(root, SHOWCASE, ("BY_METHOD",)))
    return names, dict(test_clips_count=len(test), val_showcase_clips_count=len(val),
                       total_approved_clips_count=len(approved), test_franchises=sorted(franchises))


def temporary_path(out, filename):
    with tempfile.NamedTemporaryFile(dir=out, prefix=filename + ".", suffix=".tmp", delete=False) as file:
        return Path(file.name)


def pack(root, out, archive, manifest, names, metadata):
    ordered = sorted(names)
    archive_tmp = temporary_path(out, archive)
    manifest_tmp = None
    try:
        with tarfile.open(archive_tmp, "w", dereference=True, bufsize=BUFFER_SIZE) as tar:
            for name in ordered:
                path = root / name
                if name == "scripts/__init__.py" and not path.exists():
                    tar.addfile(tarfile.TarInfo(name), io.BytesIO())
                else:
                    if not path.resolve().is_relative_to(root) or not path.is_file():
                        raise ValueError(f"Missing or unsafe archive input: {path}")
                    tar.add(path, arcname=name, recursive=False)
        with tarfile.open(archive_tmp, "r:") as tar:
            headers = [(member.name, member.isfile()) for member in tar]
            if headers != [(name, True) for name in ordered]:
                raise ValueError(f"Archive verification failed: {archive}")
            if TEST in names and hashlib.file_digest(tar.extractfile(TEST), "sha256").hexdigest() != metadata["test_triplets_v2_sha256"]:
                raise ValueError("Archived Test manifest digest differs")
        record = dict(metadata, sha256=sha256(archive_tmp), bytes=archive_tmp.stat().st_size,
                      member_count=len(ordered))
        manifest_tmp = temporary_path(out, manifest)
        manifest_tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(archive_tmp, out / archive)
        os.replace(manifest_tmp, out / manifest)
        print(f"{archive}: {record['member_count']} members, {record['bytes']} bytes, "
              f"SHA-256 {record['sha256']}", flush=True)
    finally:
        archive_tmp.unlink(missing_ok=True)
        if manifest_tmp is not None:
            manifest_tmp.unlink(missing_ok=True)


def build(root, out, *, code_only=False, expected_sha=TEST_SHA256, test_count=657):
    root = root.resolve()
    digest = sha256(root / TEST)
    if digest != expected_sha:
        raise ValueError("Frozen Test manifest digest differs")
    metadata = {"test_triplets_v2_sha256": digest}
    code = code_members(root)
    media, roster = (None, None) if code_only else media_members(root, test_count)
    out.mkdir(parents=True, exist_ok=True)
    pack(root, out, CODE_TAR, CODE_MANIFEST, code, metadata)
    if media is not None:
        pack(root, out, MEDIA_TAR, MEDIA_MANIFEST, media, metadata | roster)


def fixture_write(root, name, contents):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def smoke(root, out):
    for path in (*CODE_FILES, "model/sample.py", "scripts/sample.py", "scripts/vfi_v2/sample.py",
                 "scripts/_legacy_v1/old.py", "09_FIGURES/eda_v2/summary.json",
                 "10_TEST_INPUT/videos/demo.mp4", f"{SHOWCASE}/BY_METHOD/a.mp4",
                 f"{SHOWCASE}/BY_CLIP_SAME_SCENE/a.mp4"):
        fixture_write(root, path, "fixture")
    test = ["clip_id,video_path,split,Series_Group_ID"]
    census = ["clip_id,path,franchise,split,status,color_policy,width,height"]
    for number, (clip, split) in enumerate(zip(
            (*VAL_IDS, "CLIP_9001", "CLIP_9002", "CLIP_9003", "CLIP_9004"),
            ("val",) * 4 + ("test",) * 4)):
        franchise = "VAL" if split == "val" else TEST_FRANCHISES[number - 4]
        path = f"02_CLIPS_APPROVED/clips/{franchise}/{clip}.mp4"
        fixture_write(root, path, "fixture")
        census.append(f"{clip},{path},{franchise},{split},ok,sdr_bt709_explicit,1920,1080")
        if split == "test":
            test.append(f"{clip},{path},test,{franchise}")
    fixture_write(root, TEST, "\n".join(test) + "\n")
    fixture_write(root, CENSUS, "\n".join(census) + "\n")
    build(root, out, expected_sha=sha256(root / TEST), test_count=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--code-only", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="vfi_colab_test_eval_") as directory:
            work = Path(directory)
            smoke(work / "input", work / "out")
        print("Stage 04d SMOKE OK")
    else:
        build(ROOT, ROOT / OUT, code_only=args.code_only)


if __name__ == "__main__":
    main()
