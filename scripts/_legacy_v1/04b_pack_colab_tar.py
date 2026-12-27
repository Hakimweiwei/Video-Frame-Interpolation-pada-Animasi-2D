import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path
from typing import List

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config


def collect_bundle_files() -> List[Path]:
    """Kumpulkan hanya artefak training + val 1080p + kode model untuk Colab (test set tetap steril lokal)."""
    files: List[Path] = []

    if config.PATCHES_TRAIN_DIR.exists():
        for ext in ("*.webp", "*.png"):
            files.extend(sorted(p for p in config.PATCHES_TRAIN_DIR.rglob(ext) if p.is_file()))

    if config.VAL_1080P_DIR.exists():
        files.extend(
            sorted(p for p in config.VAL_1080P_DIR.rglob("*") if p.is_file() and p.name != ".gitkeep")
        )

    for p in (
        config.CSV_TRAIN_TRIPLETS,
        config.CSV_VAL_TRIPLETS,
        config.JSON_SPLIT_THRESHOLDS,
        config.PRETRAINED_DIR / "flownet.pkl",
    ):
        if p.exists():
            files.append(p)

    model_dir = config.ROOT_DIR / "model"
    if model_dir.exists():
        files.extend(
            sorted(
                p for p in model_dir.rglob("*.py")
                if "__pycache__" not in p.parts
            )
        )

    for script_name in ("config.py", "05_train_rife.py", "__init__.py"):
        sp = config.ROOT_DIR / "scripts" / script_name
        if sp.exists():
            files.append(sp)

    return files


def pack_colab_tar(output_path: Path) -> None:
    """Kemas arsip .tar uncompressed siap unggah ke Google Drive untuk training di Colab Pro A100/L4."""
    config.set_seed()
    files = collect_bundle_files()
    if not files:
        raise RuntimeError("Tidak ada berkas yang dapat dikemas ke tar. Pastikan 04_make_patches.py sudah dijalankan.")

    rel_paths = [p.relative_to(config.ROOT_DIR).as_posix() for p in files]
    forbidden_prefixes = ("01_CLIPS_CANDIDATE/", "02_CLIPS_APPROVED/", "04_TRIPLETS/test_triplets.csv")
    for rp in rel_paths:
        if any(rp.startswith(fp) or rp == fp for fp in forbidden_prefixes):
            raise AssertionError(f"Kebocoran bundel terdeteksi! Berkas terlarang masuk daftar: {rp}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_files = len(files)
    print(f"Memulai pengemasan {total_files:,} berkas ke {output_path} ...")
    with tarfile.open(output_path, "w") as tf:
        for idx, (abs_p, rel_p) in enumerate(zip(files, rel_paths), start=1):
            tf.add(abs_p, arcname=rel_p)
            if idx % 25000 == 0 or idx == total_files:
                cur_gb = output_path.stat().st_size / (1024 ** 3)
                print(f"  [{idx:,}/{total_files:,}] ({idx * 100.0 / total_files:.1f}%) -> {cur_gb:.2f} GiB", flush=True)

    print("Mengaudit ulang arsip .tar untuk memastikan zero test leakage ...", flush=True)

    # Audit ulang isi .tar
    with tarfile.open(output_path, "r") as tf:
        names = tf.getnames()
    assert "04_TRIPLETS/test_triplets.csv" not in names, "test_triplets.csv tidak boleh ada dalam bundel Colab!"
    assert not any(n.startswith("01_CLIPS_CANDIDATE") or n.startswith("02_CLIPS_APPROVED") for n in names), "Video sumber tidak boleh dikemas!"

    size_mb = output_path.stat().st_size / (1024 * 1024)
    n_train = sum(1 for n in names if n.startswith("05_PATCHES_384/train/"))
    n_val = sum(1 for n in names if n.startswith("05_PATCHES_384/val_1080p/"))
    print(f"Bundel Colab berhasil dikemas: {output_path} ({size_mb:.2f} MB)")
    print(f"  Total entri={len(names):,} | train_files={n_train:,}, val_1080p_files={n_val:,} | Zero test leakage: PASS")


def split_tar_archive(tar_path: Path, parts_dir: Path, part_size_gb: float = 5.0) -> Path:
    """Pecah file .tar besar menjadi potongan seragam (default 5 GiB) + manifest SHA-256 untuk upload Drive tahan putus."""
    if not tar_path.is_file():
        raise FileNotFoundError(f"File .tar tidak ditemukan: {tar_path}")
    if part_size_gb <= 0:
        raise ValueError("--part-size-gb harus > 0.")

    total_bytes = tar_path.stat().st_size
    part_bytes = max(1, int(round(part_size_gb * (1024 ** 3))))
    parts_dir.mkdir(parents=True, exist_ok=True)

    free_bytes = shutil.disk_usage(parts_dir).free
    if free_bytes < total_bytes + (512 * 1024 * 1024):
        raise RuntimeError(
            f"Ruang kosong di {parts_dir} hanya {free_bytes / (1024 ** 3):.2f} GiB, "
            f"tidak cukup untuk memecah arsip {total_bytes / (1024 ** 3):.2f} GiB. "
            f"Gunakan drive dengan ruang lebih lega (mis. ./colab_parts)."
        )

    n_expected = (total_bytes + part_bytes - 1) // part_bytes
    print(
        f"Memecah {tar_path} ({total_bytes / (1024 ** 3):.2f} GiB) -> {n_expected} bagian "
        f"(@{part_size_gb:g} GiB) di {parts_dir} ...",
        flush=True,
    )

    # Bersihkan sisa part lama agar tidak tercampur
    for old_p in parts_dir.glob(f"{tar_path.name}.part_*"):
        old_p.unlink()

    chunk_size = 16 * 1024 * 1024  # 16 MiB buffer sequential I/O cepat
    parts_meta = []
    written_total = 0

    with open(tar_path, "rb") as src:
        part_idx = 0
        while written_total < total_bytes:
            part_name = f"{tar_path.name}.part_{part_idx:02d}"
            part_path = parts_dir / part_name
            h = hashlib.sha256()
            part_written = 0
            rem = min(part_bytes, total_bytes - written_total)

            with open(part_path, "wb") as dst:
                while part_written < rem:
                    buf = src.read(min(chunk_size, rem - part_written))
                    if not buf:
                        break
                    dst.write(buf)
                    h.update(buf)
                    part_written += len(buf)

            written_total += part_written
            parts_meta.append({
                "name": part_name,
                "size": part_written,
                "sha256": h.hexdigest(),
            })
            print(
                f"  [{part_idx + 1}/{n_expected}] {part_name} "
                f"({part_written / (1024 ** 3):.2f} GiB) | sha256={parts_meta[-1]['sha256'][:12]}...",
                flush=True,
            )
            part_idx += 1

    assert written_total == total_bytes, f"Mismatch ukuran total: {written_total} != {total_bytes}"

    manifest = {
        "source_name": tar_path.name,
        "total_bytes": total_bytes,
        "part_size_bytes": part_bytes,
        "num_parts": len(parts_meta),
        "parts": parts_meta,
    }
    manifest_path = parts_dir / f"{tar_path.name}.parts.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Selesai! {len(parts_meta)} bagian + manifest tersimpan di: {parts_dir}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Kemas/pecah patch train WebP lossless + val 1080p untuk Colab Pro")
    parser.add_argument("-o", "--output", type=Path, default=config.COLAB_TAR_PATH, help="Path file output .tar")
    parser.add_argument(
        "--split-existing",
        type=Path,
        default=None,
        help="Pecah file .tar yang sudah ada (tanpa mengemas ulang) menjadi potongan N GiB + manifest SHA-256.",
    )
    parser.add_argument(
        "--parts-dir",
        type=Path,
        default=None,
        help="Folder tujuan potongan .part_XX (gunakan drive dengan ruang lega, mis. ./colab_parts).",
    )
    parser.add_argument(
        "--part-size-gb",
        type=float,
        default=5.0,
        help="Ukuran tiap potongan dalam GiB (default: 5.0).",
    )
    args = parser.parse_args()
    if args.split_existing is not None:
        target_dir = args.parts_dir if args.parts_dir is not None else (args.split_existing.parent / "colab_tar_parts")
        split_tar_archive(args.split_existing, target_dir, part_size_gb=args.part_size_gb)
        return
    pack_colab_tar(args.output)
    if args.parts_dir is not None:
        split_tar_archive(args.output, args.parts_dir, part_size_gb=args.part_size_gb)


if __name__ == "__main__":
    main()
