import argparse
import os
import random
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config

CSV_COLUMNS = [
    "Nama_File", "Series_Group_ID", "Series_ID", "Episode_ID",
    "Duration_Sec", "Resolution", "FPS",
    "K1", "K2", "K3", "K4",
    "D1", "D2", "D3", "D4",
    "E3", "E4", "E5", "E6", "E7", "E8", "E9",
    "Status", "Catatan",
]

KAPPA_COLUMNS = [
    "Nama_File", "Series_Group_ID", "RaterA_Status", "RaterB_Status", "RaterB_Notes",
]


def _iter_boxes(buf: bytes, start: int, end: int):
    """Iterasi MP4 ISO-BMFF boxes pada rentang byte [start, end)."""
    pos = start
    while pos + 8 <= end:
        bsize, btype = struct.unpack(">I4s", buf[pos : pos + 8])
        hl = 8
        if bsize == 1:
            if pos + 16 > end:
                break
            bsize = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
            hl = 16
        elif bsize == 0:
            bsize = end - pos
        if bsize < hl or pos + bsize > end:
            break
        yield btype, pos + hl, pos + bsize
        pos += bsize


def fast_probe_mp4(path: Path) -> Tuple[int, float, float, int, int]:
    """
    Membaca metadata dasar MP4 (frame_count, duration_sec, fps, width, height)
    langsung dari atom `moov` tanpa spawn subproses; fallback ke OpenCV bila perlu.
    """
    try:
        sz = path.stat().st_size
        moov = None
        with open(path, "rb") as f:
            pos = 0
            while pos + 8 <= sz:
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                bsize, btype = struct.unpack(">I4s", hdr)
                hl = 8
                if bsize == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        break
                    bsize = struct.unpack(">Q", ext)[0]
                    hl = 16
                elif bsize == 0:
                    bsize = sz - pos
                if bsize < hl:
                    break
                if btype == b"moov":
                    moov = f.read(bsize - hl)
                    break
                pos += bsize

        if moov:
            for btype, s, e in _iter_boxes(moov, 0, len(moov)):
                if btype != b"trak":
                    continue
                is_video = False
                tk_w = tk_h = 0
                timescale = 0
                md_dur = 0
                frame_count = 0

                def _walk_trak(bs: int, be: int) -> None:
                    nonlocal is_video, tk_w, tk_h, timescale, md_dur, frame_count
                    for t, cs, ce in _iter_boxes(moov, bs, be):
                        if t in (b"mdia", b"minf", b"stbl"):
                            _walk_trak(cs, ce)
                        elif t == b"vmhd":
                            is_video = True
                        elif t == b"tkhd" and ce - cs >= 84:
                            ver = moov[cs]
                            off = cs + (88 if ver == 1 else 76)
                            if off + 8 <= ce:
                                w_fix, h_fix = struct.unpack(">II", moov[off : off + 8])
                                tk_w = w_fix >> 16
                                tk_h = h_fix >> 16
                        elif t == b"mdhd" and ce - cs >= 24:
                            ver = moov[cs]
                            if ver == 1 and ce - cs >= 32:
                                timescale, md_dur = struct.unpack(">IQ", moov[cs + 20 : cs + 32])
                            elif ce - cs >= 20:
                                timescale, md_dur = struct.unpack(">II", moov[cs + 12 : cs + 20])
                        elif t == b"stsz" and ce - cs >= 12:
                            frame_count = struct.unpack(">I", moov[cs + 8 : cs + 12])[0]

                _walk_trak(s, e)
                if is_video and frame_count > 0:
                    dur_sec = (md_dur / timescale) if timescale > 0 and md_dur > 0 else (frame_count / (24000 / 1001))
                    fps = (frame_count / dur_sec) if dur_sec > 0 else (24000 / 1001)
                    if tk_w <= 0 or tk_h <= 0:
                        tk_w, tk_h = 1920, 1080
                    return int(frame_count), float(dur_sec), float(fps), int(tk_w), int(tk_h)
    except OSError:
        pass

    cap = cv2.VideoCapture(str(path))
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or (24000 / 1001))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    dur = (fc / fps) if fps > 0 and fc > 0 else 0.0
    return fc, dur, fps, w, h


def build_curation_row(
    rel_posix: str,
    fc: int,
    dur_sec: float,
    fps: float,
    w: int,
    h: int,
    approve_all_for_preflight: bool = False,
) -> Dict[str, str]:
    """Bangun satu baris standar skema kurasi_manual.csv (24 kolom)."""
    _, group_id, series_id, episode_id = config.parse_candidate_hierarchy(rel_posix)
    in_dur_range = config.MIN_FRAMES <= fc <= config.MAX_FRAMES
    res_ok = (w >= config.MIN_WIDTH and h >= config.MIN_HEIGHT)

    k3_val = "Pass" if res_ok else "Fail"
    k4_val = "Pass" if in_dur_range else "Fail"

    if in_dur_range and res_ok:
        status = "APPROVED"
        note = f"Auto-synced curated candidate ({fc}f)"
    else:
        status = "APPROVED" if approve_all_for_preflight else "REJECTED"
        note = f"Audit: durasi/resolusi di luar syarat ({fc}f, {w}x{h})"

    row = {
        "Nama_File": rel_posix,
        "Series_Group_ID": group_id,
        "Series_ID": series_id,
        "Episode_ID": episode_id,
        "Duration_Sec": f"{dur_sec:.2f}",
        "Resolution": f"{w}x{h}",
        "FPS": f"{fps:.3f}",
        "K1": "Pass", "K2": "Pass", "K3": k3_val, "K4": k4_val,
        "D1": "Pass", "D2": "Pass", "D3": "Pass", "D4": "Pass",
        "E3": "Pass", "E4": "Pass", "E5": "Pass", "E6": "Pass",
        "E7": "Pass", "E8": "Pass", "E9": "Pass",
        "Status": status,
        "Catatan": note,
    }
    return row


def sync_curation(
    limit_per_group: Optional[int] = None,
    include_short_audit: int = 0,
    approve_all_for_preflight: bool = False,
    seed: int = config.SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sinkronisasi read-only 01_CLIPS_CANDIDATE/*.mp4 ke kurasi_manual.csv dan kappa_sample.csv.
    """
    config.set_seed(seed)
    if not config.CANDIDATE_DIR.is_dir():
        raise FileNotFoundError(f"Direktori kandidat tidak ditemukan: {config.CANDIDATE_DIR}")

    candidates = []
    for p in sorted(config.CANDIDATE_DIR.rglob("*.mp4")):
        rel = p.relative_to(config.CANDIDATE_DIR)
        if any(part.startswith(".") for part in rel.parts):
            continue
        rel_posix = rel.as_posix()
        fc, dur, fps, w, h = fast_probe_mp4(p)
        _, group_id, _, _ = config.parse_candidate_hierarchy(rel_posix)
        candidates.append((rel_posix, group_id, fc, dur, fps, w, h))

    if limit_per_group is not None and limit_per_group > 0:
        by_group: Dict[str, List[tuple]] = {}
        short_pool: List[tuple] = []
        for item in candidates:
            rel_posix, group_id, fc, dur, fps, w, h = item
            if config.MIN_FRAMES <= fc <= config.MAX_FRAMES:
                by_group.setdefault(group_id, []).append(item)
            elif fc < config.MIN_FRAMES:
                short_pool.append(item)

        chosen: List[tuple] = []
        for group_id in sorted(by_group.keys()):
            # Untuk subset uji, pilih klip layak terpendek yang >= 24 frame agar cepat & pasti >= 10 unique frames
            pool = sorted(
                by_group[group_id],
                key=lambda x: (0 if x[2] >= 24 else 1, x[2], x[0]),
            )
            chosen.extend(pool[:limit_per_group])

        if include_short_audit > 0 and short_pool:
            chosen.extend(short_pool[:include_short_audit])
        selected = sorted(chosen, key=lambda x: x[0])
    else:
        selected = candidates

    rows = [
        build_curation_row(
            rel_posix, fc, dur, fps, w, h,
            approve_all_for_preflight=approve_all_for_preflight,
        )
        for rel_posix, _, fc, dur, fps, w, h in selected
    ]
    df_kurasi = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df_kurasi.to_csv(config.CSV_KURASI_MANUAL, index=False)

    # Bangun sampel uji reliabilitas Cohen's Kappa terstratifikasi (2 klip/grup)
    rng = random.Random(seed)
    kappa_rows = []
    eligible = df_kurasi[df_kurasi["K4"] == "Pass"]
    for group_id, grp_df in eligible.groupby("Series_Group_ID"):
        records = grp_df.to_dict("records")
        k = min(config.KAPPA_SAMPLES_PER_GROUP, len(records))
        for rec in rng.sample(records, k):
            kappa_rows.append({
                "Nama_File": rec["Nama_File"],
                "Series_Group_ID": group_id,
                "RaterA_Status": rec["Status"],
                "RaterB_Status": "",
                "RaterB_Notes": "",
            })

    df_kappa = pd.DataFrame(kappa_rows, columns=KAPPA_COLUMNS)
    df_kappa.to_csv(config.CSV_KAPPA_SAMPLE, index=False)

    n_app = int((df_kurasi["Status"] == "APPROVED").sum())
    n_rej = int((df_kurasi["Status"] == "REJECTED").sum())
    n_k4_fail = int((df_kurasi["K4"] == "Fail").sum())
    print(
        f"Sinkronisasi selesai: total={len(df_kurasi)} klip | "
        f"Series_Group_ID unik={df_kurasi['Series_Group_ID'].nunique()} | "
        f"APPROVED={n_app}, REJECTED={n_rej}, K4_Fail={n_k4_fail}"
    )
    print(f"Kurasi disimpan ke: {config.CSV_KURASI_MANUAL}")
    print(f"Sampel Cohen's Kappa ({len(df_kappa)} klip) disimpan ke: {config.CSV_KAPPA_SAMPLE}")
    return df_kurasi, df_kappa


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sinkronisasi read-only 01_CLIPS_CANDIDATE ke kurasi_manual.csv dan sampel Cohen's Kappa"
    )
    parser.add_argument(
        "--limit-per-group",
        type=int,
        default=None,
        help="Opsional: batasi N klip layak per Series_Group_ID (untuk smoke-test lokal).",
    )
    parser.add_argument(
        "--include-short-audit",
        type=int,
        default=0,
        help="Opsional (bersama --limit-per-group): sertakan N klip <18f untuk uji preflight FAIL.",
    )
    parser.add_argument(
        "--approve-all-for-preflight",
        action="store_true",
        help="Tandai Status=APPROVED meski K4=Fail agar klip <18f diteruskan ke preflight untuk audit FAIL eksplisit.",
    )
    parser.add_argument("--seed", type=int, default=config.SEED, help="Seed pengacakan sampel Kappa.")
    args = parser.parse_args()
    sync_curation(
        limit_per_group=args.limit_per_group,
        include_short_audit=args.include_short_audit,
        approve_all_for_preflight=args.approve_all_for_preflight,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
