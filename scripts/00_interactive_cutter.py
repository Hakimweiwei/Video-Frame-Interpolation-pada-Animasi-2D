import math
import ntpath
import os
import sys
import re
import json
import socket
import tempfile
import threading
import webbrowser
import subprocess
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="VFI Interactive Clip Cutter")

DEFAULT_SOURCE_DIRS = [
    str(Path(__file__).resolve().parents[1] / "00_SOURCE_VIDEO")
]

DEFAULT_CANDIDATE_BASE = str(Path(__file__).resolve().parents[1] / "01_CLIPS_CANDIDATE")

class SegmentItem(BaseModel):
    start_sec: Decimal
    end_sec: Decimal
    name: str


class CutBatchRequest(BaseModel):
    source_path: str
    output_dir: str
    mode: Literal["copy", "encode"]
    segments: list[SegmentItem]
    overwrite: bool = False


def probe_cut_source(path: Path):
    """Read the pixel format, playback origin and video duration."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=pix_fmt,time_base,start_pts,duration_ts:format=start_time,duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    metadata = json.loads(result.stdout)
    video = metadata["streams"][0]
    pixel_format = video.get("pix_fmt")
    if result.stderr.strip() or not pixel_format or pixel_format in {"unknown", "N/A"}:
        raise ValueError("Format piksel video tidak tersedia.")
    time_base = Fraction(video["time_base"])
    if time_base <= 0:
        raise ValueError("Time base video tidak valid.")
    container = metadata.get("format", {})
    start_time = container.get("start_time")
    origin = (
        int(video.get("start_pts", 0)) * time_base
        if start_time in (None, "N/A") else Fraction(start_time)
    )

    duration_ticks = video.get("duration_ts")
    if duration_ticks not in (None, "N/A"):
        video_start = Fraction(video.get("start_pts", 0)) * time_base
        duration = video_start + int(duration_ticks) * time_base - origin
    else:
        duration = Fraction(container["duration"])
    if duration <= 0:
        raise ValueError("Durasi video tidak valid.")
    return pixel_format, time_base, origin, duration


def x264_pixel_formats() -> list[str]:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-h", "encoder=libx264"],
        capture_output=True, text=True, check=True,
    )
    formats = re.search(r"^[ \t]*Supported pixel formats:[ \t]*(.+)$", result.stdout, re.MULTILINE)
    if not formats:
        raise ValueError("Daftar format piksel libx264 tidak tersedia.")
    return formats.group(1).split()


def clip_name(name: str) -> str:
    name = Path(name.strip().replace("\\", "/")).name
    if not name or name in {".", ".."}:
        raise ValueError("Nama klip kosong atau tidak valid.")
    if not name.lower().endswith(".mp4"):
        name += ".mp4"
    if ntpath.isreserved(name):
        raise ValueError("Nama klip tidak valid.")
    return name


def probe_cut_output(path: Path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,duration:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    metadata = json.loads(result.stdout)
    video = metadata["streams"][0]
    count = int(video["nb_read_frames"])
    if count <= 0 or result.stderr.strip():
        raise ValueError(result.stderr.strip() or "Segmen tidak berisi frame video.")
    duration = video.get("duration")
    if duration in (None, "N/A"):
        duration = metadata["format"]["duration"]
    return count, float(duration)


def publish_clip(staged: Path, destination: Path, overwrite: bool) -> Path:
    if overwrite:
        os.replace(staged, destination)
        return destination

    # Publish atomically without replacing an existing file, even when batches overlap.
    candidate = destination
    sequence = 2
    while True:
        try:
            if sys.platform == "win32":
                os.rename(staged, candidate)
            else:
                os.link(staged, candidate)
            return candidate
        except FileExistsError:
            candidate = destination.with_name(f"{destination.stem}_b{sequence}{destination.suffix}")
            sequence += 1


def get_video_metadata(path: str):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration,nb_frames,codec_name",
        "-of", "json",
        path
    ]
    try:
        res = subprocess.check_output(cmd)
        data = json.loads(res.decode('utf-8'))
        st = data.get("streams", [{}])[0]
        
        # parse fps
        fps_str = st.get("r_frame_rate", "24/1")
        if "/" in fps_str:
            num, den = map(float, fps_str.split("/"))
            fps = num / den if den != 0 else 23.976
        else:
            fps = float(fps_str)
            
        dur = float(st.get("duration") or 0.0)
        return {
            "width": int(st.get("width") or 1920),
            "height": int(st.get("height") or 1080),
            "fps": round(fps, 3),
            "duration": dur,
            "codec": st.get("codec_name", "unknown")
        }
    except Exception as e:
        return {"width": 1920, "height": 1080, "fps": 23.976, "duration": 0.0, "codec": "unknown"}

def suggest_output_folder(source_file_path: str) -> str:
    path = Path(source_file_path)
    stem = path.stem
    parent_name = path.parent.name
    
    # Try detecting anime group from folder or filename
    # e.g., Wind_Breaker_S1_EP01_RAW_1080p
    match = re.search(r'([A-Za-z0-9_-]+?)_S?(\d+)?_?EP?(\d+)', stem, re.IGNORECASE)
    if match:
        series_name = match.group(1).replace('-', '_')
        s_num = match.group(2) or "1"
        ep_num = match.group(3)
        season_id = f"{series_name}_S{int(s_num)}"
        ep_id = f"EP{int(ep_num):02d}"
        return str(Path(DEFAULT_CANDIDATE_BASE) / series_name / season_id / ep_id)
        
    # fallback to parent directory
    if parent_name and parent_name not in ["00_SOURCE_VIDEO", ""]:
        return str(Path(DEFAULT_CANDIDATE_BASE) / parent_name / "Clips")
        
    return str(Path(DEFAULT_CANDIDATE_BASE) / stem / "Clips")

@app.get("/api/scan_folder")
def scan_folder(folder_path: str = Query(...)):
    p = Path(folder_path)
    if not p.exists() or not p.is_dir():
        return {"error": f"Folder tidak ditemukan: {folder_path}", "files": []}
    
    video_exts = {".mp4", ".mkv", ".mov", ".m4v", ".webm", ".avi"}
    files = []
    for f in p.rglob("*"):
        if f.is_file() and f.suffix.lower() in video_exts and not f.name.startswith("."):
            rel = str(f.relative_to(p)).replace("\\", "/")
            files.append({
                "name": f.name,
                "relative_path": rel,
                "full_path": str(f).replace("\\", "/"),
                "size_mb": round(f.stat().st_size / (1024 * 1024), 1)
            })
            
    files.sort(key=lambda x: x["relative_path"])
    return {"files": files}

@app.get("/api/video_info")
def video_info(path: str = Query(...)):
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File tidak ditemukan")
    meta = get_video_metadata(path)
    suggested_out = suggest_output_folder(path)
    stem = Path(path).stem
    return {
        "metadata": meta,
        "suggested_out": suggested_out,
        "stem": stem
    }

@app.get("/stream")
def stream_video(request: Request, path: str = Query(...)):
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Video tidak ditemukan")

    file_size = os.path.getsize(path)
    range_header = request.headers.get("range")

    start = 0
    end = file_size - 1

    if range_header:
        bytes_prefix = "bytes="
        if range_header.startswith(bytes_prefix):
            range_str = range_header[len(bytes_prefix):]
            parts = range_str.split("-")
            start = int(parts[0]) if parts[0] else 0
            if len(parts) > 1 and parts[1]:
                end = int(parts[1])

    chunk_size = 2 * 1024 * 1024 # 2MB chunks for fast seeking
    end = min(end, start + chunk_size - 1)
    content_length = end - start + 1

    def iterfile():
        with open(path, "rb") as f:
            f.seek(start)
            bytes_left = content_length
            while bytes_left > 0:
                read_bytes = min(1024 * 256, bytes_left)
                data = f.read(read_bytes)
                if not data:
                    break
                bytes_left -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
        "Content-Type": "video/mp4",
    }
    return StreamingResponse(iterfile(), status_code=206 if range_header else 200, headers=headers)

@app.post("/api/cut_batch")
def cut_batch(req: CutBatchRequest):
    src = Path(req.source_path).resolve()
    if not src.is_file():
        raise HTTPException(status_code=404, detail="File sumber tidak ditemukan")

    out_dir = Path(req.output_dir)
    if not req.output_dir.strip() or not req.segments:
        raise HTTPException(status_code=422, detail="Folder tujuan dan minimal satu segmen diperlukan.")

    names = []
    for index, seg in enumerate(req.segments, 1):
        if not (0 <= seg.start_sec < seg.end_sec):
            raise HTTPException(status_code=422, detail=f"Segmen {index}: gunakan 0 <= IN < OUT.")
        try:
            name = clip_name(seg.name)
            if (out_dir / name).resolve() == src.resolve():
                raise ValueError("Nama tujuan sama dengan file sumber.")
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=422, detail=f"Segmen {index}: {error}") from error
        names.append(name)

    try:
        pixel_format, time_base, origin, source_duration = probe_cut_source(src)
    except (OSError, subprocess.CalledProcessError, KeyError, IndexError,
            ValueError, ZeroDivisionError) as error:
        raise HTTPException(
            status_code=422, detail="FFprobe gagal membaca format piksel, waktu, atau durasi sumber."
        ) from error

    for index, seg in enumerate(req.segments, 1):
        if Fraction(seg.end_sec) > source_duration:
            seconds = Decimal(source_duration.numerator) / Decimal(source_duration.denominator)
            raise HTTPException(
                status_code=422, detail=f"Segmen {index}: OUT melebihi durasi video sumber ({seconds:.6f} detik)."
            )

    if req.mode == "encode":
        try:
            supported_formats = x264_pixel_formats()
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            raise HTTPException(status_code=422, detail="Format piksel encoder libx264 tidak dapat diperiksa.") from error
        if pixel_format not in supported_formats:
            raise HTTPException(
                status_code=422, detail=f"Format piksel sumber {pixel_format} tidak didukung libx264 untuk potongan lossless."
            )

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        staging = tempfile.TemporaryDirectory(prefix=".cutter-", dir=out_dir)
    except OSError as error:
        raise HTTPException(status_code=422, detail=f"Folder tujuan tidak dapat ditulis: {error}") from error

    results = []
    with staging as staging_dir:
        for idx, (seg, out_name) in enumerate(zip(req.segments, names), 1):
            staged = Path(staging_dir) / f"{idx}.mp4"
            command = ["ffmpeg", "-nostdin", "-v", "error"]
            if req.mode == "copy":
                command += [
                    "-ss", f"{seg.start_sec:.6f}", "-to", f"{seg.end_sec:.6f}",
                    "-i", str(src), "-map", "0:v:0", "-dn", "-map_chapters", "-1",
                    "-c:v", "copy",
                ]
            else:
                # Ceil both endpoints to source ticks: a frame at OUT is excluded.
                start = (Fraction(seg.start_sec) + origin) / time_base
                end = (Fraction(seg.end_sec) + origin) / time_base
                start_pts = math.ceil(start)
                end_pts = math.ceil(end)
                # Seek before IN for speed, preserving absolute PTS for trim.
                seek = max(Decimal(0), seg.start_sec - Decimal(2))
                command += [
                    "-copyts", "-ss", f"{seek:.6f}", "-noautorotate", "-i", str(src),
                    "-map", "0:v:0", "-dn", "-map_chapters", "-1",
                    "-vf", f"trim=start_pts={start_pts}:end_pts={end_pts},setpts=PTS-STARTPTS",
                    "-fps_mode", "passthrough", "-enc_time_base", str(time_base),
                    "-video_track_timescale", str(time_base.denominator),
                    "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                    # Disable automatic pixel-format conversion in FFmpeg.
                    "-pix_fmt", f"+{pixel_format}",
                ]
            command += ["-an", str(staged)]

            try:
                if req.mode == "encode" and start_pts >= end_pts:
                    raise ValueError("Segmen tidak berisi frame video.")
                subprocess.run(command, capture_output=True, text=True, check=True)
                frame_count, duration = probe_cut_output(staged)
                size_mb = round(staged.stat().st_size / (1024 * 1024), 2)
                output = publish_clip(staged, out_dir / out_name, req.overwrite)
            except (OSError, subprocess.CalledProcessError, KeyError, IndexError, ValueError) as error:
                message = error.stderr if isinstance(error, subprocess.CalledProcessError) else str(error)
                results.append({
                    "index": idx, "name": out_name, "status": "failed",
                    "error": (message or "FFmpeg gagal memotong video.").strip()[-400:],
                })
                continue

            results.append({
                "index": idx, "name": output.name, "actual_name": output.name,
                "path": str(output), "size_mb": size_mb, "duration": round(duration, 2),
                "frame_count": frame_count, "status": "success",
            })

    return {
        "status": "completed",
        "output_dir": str(out_dir),
        "total": len(req.segments),
        "success_count": sum(result["status"] == "success" for result in results),
        "results": results,
    }


@app.post("/api/open_folder")
def open_folder(req: dict):
    folder_path = req.get("folder_path")
    if folder_path and os.path.exists(folder_path):
        if sys.platform == "win32":
            os.startfile(folder_path)
            return {"status": "ok"}
        elif sys.platform == "darwin":
            subprocess.run(["open", folder_path])
            return {"status": "ok"}
        else:
            subprocess.run(["xdg-open", folder_path])
            return {"status": "ok"}
    raise HTTPException(status_code=404, detail="Folder tidak ditemukan")

HTML_FILE = Path(__file__).resolve().parent / "cutter_template.html"

@app.get("/", response_class=HTMLResponse)
def index():
    if HTML_FILE.exists():
        with open(HTML_FILE, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Template cutter_template.html tidak ditemukan</h1>")

def open_browser_when_ready(server: uvicorn.Server, url: str, stop: threading.Event):
    while not stop.wait(0.1):
        if server.started:
            webbrowser.open(url)
            return


def main() -> int:
    host, port = "127.0.0.1", 8505
    url = f"http://{host}:{port}"
    with socket.socket() as listener:
        if sys.platform == "win32":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            listener.bind((host, port))
        except OSError as error:
            if error.errno in (98, 10013, 10048):
                print(f"Port {port} sudah dipakai atau tidak tersedia. Periksa instance cutter lama.")
            else:
                print(f"Server cutter tidak dapat memakai port {port}: {error}")
            return 1

        print(f"VFI Action Clip Studio - {url}", flush=True)
        server = uvicorn.Server(uvicorn.Config(app, host=host, port=port))
        stop = threading.Event()
        if "--open-browser" in sys.argv:
            threading.Thread(
                target=open_browser_when_ready, args=(server, url, stop), daemon=True
            ).start()
        try:
            server.run(sockets=[listener])
        finally:
            stop.set()
    return 0 if server.started else 1


if __name__ == "__main__":
    sys.exit(main())
