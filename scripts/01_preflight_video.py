import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config


def get_video_info(video_path: Path) -> Optional[Dict[str, Any]]:
    """Probe stream video & keberadaan stream audio menggunakan ffprobe."""
    ffprobe_bin = config.find_executable("ffprobe")
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-show_entries", "stream=codec_type,width,height,r_frame_rate,nb_frames,duration,codec_name,pix_fmt,field_order",
        "-of", "json",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(result.stdout)
        streams = info.get("streams", [])
        video_streams = [s for s in streams if s.get("codec_type") == "video"]
        if not video_streams:
            return None
        vinfo = dict(video_streams[0])
        vinfo["has_audio"] = any(s.get("codec_type") == "audio" for s in streams)
        return vinfo
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(f"FFprobe error on {video_path}: {exc}")
        return None


def _probe_record(row_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    clip_id = str(row_dict["clip_id"])
    approved_path = config.resolve_path(row_dict["approved_path"])
    if not approved_path.exists():
        print(f"File {approved_path} hilang!")
        return None

    info = get_video_info(approved_path)
    if not info:
        return None

    fps_str = str(info.get("r_frame_rate", "0/1"))
    if "/" in fps_str:
        num, den = map(int, fps_str.split("/"))
        fps = num / den if den != 0 else 0.0
    else:
        fps = float(fps_str)

    width = int(info.get("width", 0))
    height = int(info.get("height", 0))
    frame_count = int(info.get("nb_frames") or 0)
    duration_sec = float(info.get("duration") or 0.0)
    if frame_count == 0 and duration_sec > 0 and fps > 0:
        frame_count = int(round(duration_sec * fps))
    if duration_sec == 0.0 and frame_count > 0 and fps > 0:
        duration_sec = frame_count / fps

    codec_name = str(info.get("codec_name", "unknown"))
    pix_fmt = str(info.get("pix_fmt", "unknown"))
    field_order = str(info.get("field_order", "progressive"))
    is_progressive = field_order in ["progressive", "unknown"]
    has_audio = bool(info.get("has_audio", False))

    status = "PASS"
    reasons = []
    if width < config.MIN_WIDTH or height < config.MIN_HEIGHT:
        status = "FAIL"
        reasons.append(f"Resolution < {config.MIN_WIDTH}x{config.MIN_HEIGHT}")
    if frame_count < config.MIN_FRAMES or duration_sec < (config.MIN_DURATION_SEC - 0.01):
        status = "FAIL"
        reasons.append(f"Too short ({frame_count}f / {duration_sec:.2f}s < {config.MIN_FRAMES}f)")
    if frame_count > config.MAX_FRAMES or duration_sec > (config.MAX_DURATION_SEC + 0.05):
        status = "FAIL"
        reasons.append(f"Too long ({frame_count}f / {duration_sec:.2f}s > {config.MAX_FRAMES}f)")
    if not (23.0 <= fps <= 25.0):
        status = "FAIL"
        reasons.append(f"Unexpected FPS ({fps:.3f})")
    if not is_progressive:
        status = "FAIL"
        reasons.append("Interlaced video detected")
    if has_audio:
        status = "FAIL"
        reasons.append("Audio stream detected (expected video-only)")

    return {
        "clip_id": clip_id,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_sec": round(duration_sec, 2),
        "codec_name": codec_name,
        "pix_fmt": pix_fmt,
        "field_order": field_order,
        "is_progressive": is_progressive,
        "has_audio": has_audio,
        "preflight_status": status,
        "preflight_reason": "; ".join(reasons),
    }


def preflight_check() -> None:
    """Jalankan audit teknis ffprobe pada seluruh klip di 02_CLIPS_APPROVED/metadata.csv."""
    config.set_seed()
    if not config.CSV_METADATA.exists():
        print("Metadata tidak ditemukan. Pastikan 00b_clip_organizer.py sudah dijalankan.")
        return

    df_meta = pd.read_csv(config.CSV_METADATA, keep_default_na=False)
    rows = df_meta.to_dict("records")

    with ThreadPoolExecutor(max_workers=8) as executor:
        records = [r for r in executor.map(_probe_record, rows) if r is not None]

    # Sertakan jejak audit eksplisit untuk kandidat yang ditolak pada tahap 00a (mis. 89 klip <18f)
    if config.CSV_KURASI_MANUAL.exists():
        df_kur = pd.read_csv(config.CSV_KURASI_MANUAL, keep_default_na=False)
        df_rej = df_kur[df_kur["Status"] != "APPROVED"]
        if not df_rej.empty:
            rej_inputs = []
            for idx_r, r_row in enumerate(df_rej.to_dict("records"), start=1):
                rel_name = str(r_row.get("Nama_File", "")).replace("\\", "/")
                cand_path = config.CANDIDATE_DIR / rel_name
                if cand_path.exists():
                    rej_inputs.append({
                        "clip_id": f"CAND_REJ_{idx_r:04d}",
                        "approved_path": str(cand_path),
                    })
            if rej_inputs:
                with ThreadPoolExecutor(max_workers=8) as executor:
                    rej_records = [r for r in executor.map(_probe_record, rej_inputs) if r is not None]
                for rr in rej_records:
                    if rr["preflight_status"] == "PASS":
                        rr["preflight_status"] = "FAIL"
                        rr["preflight_reason"] = "Rejected in kurasi_manual.csv"
                records.extend(rej_records)

    if not records:
        print("Tidak ada klip yang berhasil diperiksa preflight.")
        return

    df_preflight = pd.DataFrame(records)
    df_preflight.to_csv(config.CSV_PREFLIGHT, index=False)

    n_pass = int((df_preflight["preflight_status"] == "PASS").sum())
    n_fail = int((df_preflight["preflight_status"] == "FAIL").sum())
    n_audio = int(df_preflight["has_audio"].sum())
    print(f"Preflight selesai: {len(df_preflight)} klip | PASS={n_pass}, FAIL={n_fail}, has_audio={n_audio}")
    if n_fail > 0:
        for _, r in df_preflight[df_preflight["preflight_status"] == "FAIL"].head(20).iterrows():
            print(f"  [FAIL] {r['clip_id']}: {r['preflight_reason']}")
    print(f"Data preflight disimpan ke {config.CSV_PREFLIGHT}")


if __name__ == "__main__":
    preflight_check()
