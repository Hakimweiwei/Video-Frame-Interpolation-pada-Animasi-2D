import errno
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config


def _link_or_copy(src: Path, dst: Path) -> str:
    """Buat NTFS hardlink (0 byte ekstra); fallback copy2 hanya jika lintas drive."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            shutil.copy2(src, dst)
            return "copy"
        raise


def organize_clips() -> None:
    """Validasi kurasi_manual.csv, tautkan hardlink ke 02_CLIPS_APPROVED/clips, dan tulis metadata.csv."""
    config.set_seed()
    if not config.CSV_KURASI_MANUAL.exists():
        print(f"Error: {config.CSV_KURASI_MANUAL} tidak ditemukan. Jalankan 00a_sync_curation_csv.py atau 00_clip_curator.py.")
        return

    df = pd.read_csv(config.CSV_KURASI_MANUAL, keep_default_na=False)
    approved_df = df[df["Status"] == "APPROVED"].copy()
    if approved_df.empty:
        print("Tidak ada klip dengan status APPROVED.")
        return

    config.APPROVED_DIR.mkdir(parents=True, exist_ok=True)
    config.CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(config.CLIPS_DIR.iterdir()):
        if old.name == ".gitkeep":
            continue
        if old.is_dir():
            shutil.rmtree(old)
        elif old.suffix.lower() == ".mp4":
            old.unlink()

    approved_df.sort_values(by=["Series_Group_ID", "Series_ID", "Episode_ID", "Nama_File"], inplace=True)

    new_metadata = []
    n_hardlink = 0
    n_copy = 0
    clip_counter = 1

    for _, row in approved_df.iterrows():
        original_name = str(row["Nama_File"]).replace("\\", "/")
        original_path = config.CANDIDATE_DIR / original_name
        if not original_path.exists():
            print(f"Warning: File {original_name} tidak ditemukan di {config.CANDIDATE_DIR}. Melewati...")
            continue

        clip_id = f"CLIP_{clip_counter:04d}"
        ext = original_path.suffix
        group_id = str(row["Series_Group_ID"]).strip() or "UNGROUPED"
        group_dir = config.CLIPS_DIR / group_id
        group_dir.mkdir(parents=True, exist_ok=True)
        approved_path = group_dir / f"{clip_id}{ext}"

        mode = _link_or_copy(original_path, approved_path)
        if mode == "hardlink":
            n_hardlink += 1
        else:
            n_copy += 1

        new_metadata.append({
            "clip_id": clip_id,
            "original_name": original_name,
            "original_path": original_path.relative_to(config.ROOT_DIR).as_posix(),
            "approved_path": approved_path.relative_to(config.ROOT_DIR).as_posix(),
            "Series_Group_ID": row["Series_Group_ID"],
            "Series_ID": row["Series_ID"],
            "Episode_ID": row["Episode_ID"],
            "Duration_Sec": row["Duration_Sec"],
            "Resolution": row["Resolution"],
            "FPS": row["FPS"],
            "K1": row["K1"], "K2": row["K2"], "K3": row["K3"], "K4": row["K4"],
            "D1": row["D1"], "D2": row["D2"], "D3": row["D3"], "D4": row["D4"],
            "E3": row["E3"], "E4": row["E4"], "E5": row["E5"], "E6": row["E6"],
            "E7": row["E7"], "E8": row["E8"], "E9": row["E9"],
            "status": row["Status"],
            "reviewer_notes": row["Catatan"],
        })
        clip_counter += 1

    if new_metadata:
        meta_df = pd.DataFrame(new_metadata)
        meta_df.to_csv(config.CSV_METADATA, index=False)
        print(
            f"Berhasil mengorganisir {len(new_metadata)} klip ke {config.CLIPS_DIR} "
            f"(hardlink={n_hardlink} [0 GB ekstra], copy={n_copy}, Series_Group_ID={meta_df['Series_Group_ID'].nunique()})"
        )
        print(f"Metadata tersimpan di {config.CSV_METADATA}")
    else:
        print("Tidak ada file yang ditautkan.")


if __name__ == "__main__":
    organize_clips()
