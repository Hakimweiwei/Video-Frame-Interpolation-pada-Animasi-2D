"""
P0 / M-Pipe — Unified Anime 2D RIFE Inference & Render Pipeline.

Features:
  - Multi-timestep interpolation: 2x (t=0.5), 3x (t=1/3, 2/3), 4x (t=0.25, 0.5, 0.75)
    plus optional `--slow-fps` for slow-motion playback.
  - Multi-signal `HardCutDetector` active by default (`--hard-cut-guard`, default=True):
    combines color histogram correlation, luminance-normalized structure & Sobel edge
    correlation (global + 4x4 patchwise median), and luminance-compensated global MAD
    so true hard cuts trigger exact nearest-frame duplication (0 cross-fade/morphing)
    while in-shot flashes/explosions are NOT falsely blocked.
  - `eval-cuts` subcommand to compute cut recall & flash false-positive rate on labeled
    test sets (JSON or CSV).
  - Opt-in guards (ALL default=False to preserve animator cadence until verified):
    `--enable-on-twos-dedup`, `--enable-flash-fallback`, `--enable-smear-fallback`.
  - Structured JSON telemetry per render (`total_pairs`, `hard_cuts_held`,
    `on_twos_spans`, `interpolated_frames`, `p95_latency_ms`, `peak_vram_mib`).

Notes:
  - Side-effect-free on import: does NOT initialize CUDA, load checkpoints, or write files.
  - Supports mock interpolator injection for fast, deterministic offline CPU unit tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.anime_v3 import l2_guards as _l2_guards

SUPPORTED_BACKENDS: Tuple[str, ...] = _l2_guards.SUPPORTED_BACKENDS
SUPPORTED_MULTIPLIERS: Tuple[int, ...] = (2, 3, 4)
SCALE_10_LIST: Tuple[int, ...] = (16, 8, 4, 2, 1)
SCALE_05_LIST: Tuple[int, ...] = (32, 16, 8, 4, 2)
PAD_FACTOR_10: int = 128
PAD_FACTOR_05: int = 256

FROZEN_EXACT_DIRS: Tuple[str, ...] = (
    "00_SOURCE_VIDEO",
    "01_CLIPS_CANDIDATE",
    "02_CLIPS_APPROVED",
    "03_FRAMES",
    "04_TRIPLETS",
    "06_CHECKPOINTS",
    "10_TEST_INPUT",
    "model",
    "scripts",
    "tests",
)
FROZEN_DIR_PREFIXES: Tuple[str, ...] = ("05_PATCHES_",)
ALLOWED_EXTRA_CKPT_PREFIXES: Tuple[str, ...] = ("teacher.", "caltime.")
MAX_LATENCY_RESERVOIR_SAMPLES: int = 4096


def _read_temp_stderr_tail(stderr_fh: Optional[Any], max_chars: int = 500) -> str:
    """Safely read tail of a TemporaryFile stderr capture without OS pipe deadlock."""
    if stderr_fh is None:
        return ""
    try:
        stderr_fh.flush()
        stderr_fh.seek(0, os.SEEK_END)
        size = stderr_fh.tell()
        read_len = min(size, max(max_chars * 4, 4096))
        stderr_fh.seek(max(0, size - read_len))
        data = stderr_fh.read()
        return data.decode(errors="replace")[-max_chars:]
    except Exception:
        return ""


def _parse_fps_ratio(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s in ("0/0", "0/1", "N/A"):
        return None
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            d = float(den)
            if d <= 0.0:
                return None
            val = float(num) / d
        else:
            val = float(s)
    except ValueError:
        return None
    if not np.isfinite(val) or val <= 0.0:
        return None
    return float(val)


def _make_unique_temp_path(target_path: Path, suffix: Optional[str] = None) -> Path:
    """Create a collision-free temporary file in `target_path.parent` (never unlinks existing user files)."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    suf = suffix if suffix is not None else target_path.suffix
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}.",
        suffix=f".tmp{suf}",
        dir=str(target_path.parent),
    )
    os.close(fd)
    return Path(tmp_name)


def _atomic_write_text(target_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text via a unique temp file + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=str(target_path.parent),
            prefix=f".{target_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def validate_output_path(
    output_path: Path,
    input_path: Optional[Path] = None,
    overwrite: bool = False,
    repo_root: Path = ROOT,
) -> Path:
    """
    Protect source videos, frozen repository directories, and existing files from accidental overwrite.
    Raises ValueError if:
      - output_path resolves to the same file as input_path
      - output_path falls inside frozen directories (02_CLIPS_APPROVED, 05_PATCHES_*, 06_CHECKPOINTS, model)
      - output_path already exists and overwrite is False
    """
    out_res = Path(output_path).resolve()
    if input_path is not None:
        in_res = Path(input_path).resolve()
        if os.path.normcase(str(out_res)) == os.path.normcase(str(in_res)):
            raise ValueError(f"Refusing to overwrite input source file: {out_res}")

    root_res = Path(repo_root).resolve()
    try:
        rel = out_res.relative_to(root_res)
    except ValueError:
        rel = None
    if rel is not None and len(rel.parts) >= 1:
        top = rel.parts[0]
        top_norm = top.upper()
        if any(top_norm == d.upper() for d in FROZEN_EXACT_DIRS) or any(
            top_norm.startswith(pref.upper()) for pref in FROZEN_DIR_PREFIXES
        ):
            raise ValueError(f"Refusing to write inside frozen directory '{top}': {out_res}")

    if out_res.exists() and not overwrite:
        raise ValueError(f"Output path already exists (pass --overwrite to replace): {out_res}")
    return out_res

# Type alias for an injected or loaded frame-pair interpolator:
#   (frame0_u8 [H,W,3], frame1_u8 [H,W,3], t in (0, 1)) -> pred_u8 [H,W,3]
InterpolatorFn = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


# --------------------------------------------------------------------------- Cross-OS FFmpeg helpers

def resolve_ffmpeg_exe() -> str:
    """Resolve ffmpeg executable across PATH, scripts.config, and common Windows locations."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        from scripts import config as _cfg
        if hasattr(_cfg, "find_executable"):
            c_found = _cfg.find_executable("ffmpeg")
            if c_found and c_found != "ffmpeg" and Path(c_found).is_file():
                return str(c_found)
    except Exception:
        pass
    candidates = [
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
        Path.home() / "AppData/Local/Microsoft/WinGet/Links/ffmpeg.exe",
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    ]
    for cand in candidates:
        try:
            if cand.is_file():
                return str(cand)
        except OSError:
            continue
    raise FileNotFoundError("ffmpeg executable not found in PATH or standard locations.")


def resolve_ffprobe_exe() -> str:
    """Resolve ffprobe executable across PATH, scripts.config, and common Windows locations."""
    found = shutil.which("ffprobe")
    if found:
        return found
    try:
        from scripts import config as _cfg
        if hasattr(_cfg, "find_executable"):
            c_found = _cfg.find_executable("ffprobe")
            if c_found and c_found != "ffprobe" and Path(c_found).is_file():
                return str(c_found)
    except Exception:
        pass
    candidates = [
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / "ffprobe.exe",
        Path.home() / "AppData/Local/Microsoft/WinGet/Links/ffprobe.exe",
        Path(r"C:\ffmpeg\bin\ffprobe.exe"),
    ]
    for cand in candidates:
        try:
            if cand.is_file():
                return str(cand)
        except OSError:
            continue
    raise FileNotFoundError("ffprobe executable not found in PATH or standard locations.")


def probe_video_info(video_path: Path, ffprobe_exe: Optional[str] = None) -> Dict[str, Any]:
    """Probe width, height, fps, color_range, nb_frames, and audio presence via ffprobe."""
    exe = ffprobe_exe or resolve_ffprobe_exe()
    cmd = [exe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video_path)]
    out = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=30,
    ).stdout
    doc = json.loads(out)
    vstream = next((s for s in doc.get("streams", []) if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise ValueError(f"No video stream found in {video_path}")
    has_audio = any(s.get("codec_type") == "audio" for s in doc.get("streams", []))

    avg_fps = _parse_fps_ratio(vstream.get("avg_frame_rate"))
    r_fps = _parse_fps_ratio(vstream.get("r_frame_rate"))
    fps = avg_fps or r_fps or 24.0
    vfr_detected = bool(
        avg_fps is not None
        and r_fps is not None
        and abs(avg_fps - r_fps) / max(avg_fps, r_fps) > 0.01
    )

    nb = vstream.get("nb_frames")
    return {
        "width": int(vstream["width"]),
        "height": int(vstream["height"]),
        "fps": float(fps),
        "avg_fps": float(avg_fps) if avg_fps is not None else None,
        "r_fps": float(r_fps) if r_fps is not None else None,
        "vfr_detected": vfr_detected,
        "color_range": str(vstream.get("color_range") or "tv"),
        "nb_frames": int(nb) if (nb is not None and str(nb).isdigit()) else None,
        "has_audio": bool(has_audio),
    }


def iter_bt709_video_frames(
    video_path: Path,
    info: Mapping[str, Any],
    ffmpeg_exe: Optional[str] = None,
    max_frames: int = 0,
) -> Iterator[np.ndarray]:
    """Stream-decode video via explicit BT.709 zscale, yielding uint8 RGB [H, W, 3] frames in O(1) RAM."""
    exe = ffmpeg_exe or resolve_ffmpeg_exe()
    w, h = int(info["width"]), int(info["height"])
    frame_bytes = w * h * 3
    if frame_bytes <= 0:
        raise ValueError(f"Invalid video dimensions for {video_path.name}: {w}x{h}")
    dec_range = "full" if str(info.get("color_range", "tv")).strip().lower() == "pc" else "limited"
    filters = (
        f"zscale=matrix=709:matrixin=709:rangein={dec_range}:range=full:"
        "dither=error_diffusion,format=yuv444p,scale=in_color_matrix=bt709:in_range=full:"
        "out_range=full,format=rgb24"
    )
    cmd = [
        exe, "-nostdin", "-v", "error", "-threads", "2", "-filter_threads", "2",
        "-i", str(video_path), "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough",
    ]
    if max_frames > 0:
        cmd.extend(["-frames:v", str(int(max_frames))])
    cmd.extend(["-an", "-sn", "-c:v", "rawvideo", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])

    stderr_fh = tempfile.TemporaryFile(mode="w+b")
    proc: Optional[subprocess.Popen[bytes]] = None
    yielded = 0
    finished_normally = False
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr_fh,
        )
        if proc.stdout is None:
            raise RuntimeError(f"ffmpeg decode process missing stdout pipe for {video_path.name}")
        buf = bytearray(frame_bytes)
        mv = memoryview(buf)
        while True:
            read_total = 0
            while read_total < frame_bytes:
                n_read = proc.stdout.readinto(mv[read_total:])
                if not n_read:
                    break
                read_total += n_read
            if read_total == 0:
                break
            if read_total != frame_bytes:
                raise ValueError(
                    f"Unexpected decoded byte length for {video_path.name}: got {read_total}, expected {frame_bytes}"
                )
            yielded += 1
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
        finished_normally = True
    finally:
        try:
            if proc is not None and proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
        except OSError:
            pass
        if proc is not None:
            if not finished_normally:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    proc.wait()
            else:
                try:
                    rc = proc.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    stderr_tail = _read_temp_stderr_tail(stderr_fh)
                    stderr_fh.close()
                    raise RuntimeError(f"ffmpeg decode timed out for {video_path.name}: {stderr_tail}")
                stderr_tail = _read_temp_stderr_tail(stderr_fh)
                if rc != 0:
                    stderr_fh.close()
                    raise RuntimeError(f"ffmpeg decode failed for {video_path.name} (rc={rc}): {stderr_tail}")
                if yielded == 0:
                    stderr_fh.close()
                    raise ValueError(f"Unexpected decoded byte length for {video_path.name}: 0")
        try:
            if not stderr_fh.closed:
                stderr_fh.close()
        except OSError:
            pass


def decode_bt709_video_frames(
    video_path: Path,
    info: Mapping[str, Any],
    ffmpeg_exe: Optional[str] = None,
    max_frames: int = 0,
) -> np.ndarray:
    """Decode video via explicit BT.709 zscale into uint8 RGB array [T, H, W, 3]."""
    frames = list(iter_bt709_video_frames(video_path, info, ffmpeg_exe=ffmpeg_exe, max_frames=max_frames))
    return np.stack(frames, axis=0)


def _build_bt709_encode_cmd(
    exe: str,
    width: int,
    height: int,
    fps_out: float,
    crf: int,
    tmp_out_path: Path,
    audio_src: Optional[Path] = None,
) -> List[str]:
    """Build ffmpeg command for streaming RGB24 -> BT.709 limited-range H.264 MP4 encode."""
    cmd = [
        exe, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{int(width)}x{int(height)}", "-r", f"{fps_out:.6f}", "-i", "-",
    ]
    if audio_src is not None:
        cmd.extend(["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", "-shortest"])
    else:
        cmd.extend(["-map", "0:v:0", "-an"])
    cmd.extend([
        "-vf",
        "scale=in_range=full:out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)),
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", str(tmp_out_path),
    ])
    return cmd


class StreamingVideoEncoder:
    """
    Context-managed per-frame streaming H.264 BT.709 encoder using `subprocess.Popen(stdin=PIPE)`
    and atomic `.part.mp4 -> os.replace` finalization (avoids RAM spikes and Windows pipe limits).
    """

    def __init__(
        self,
        out_path: Path,
        width: int,
        height: int,
        fps_out: float,
        crf: int = 14,
        ffmpeg_exe: Optional[str] = None,
        audio_src: Optional[Path] = None,
        overwrite: bool = False,
    ) -> None:
        validate_output_path(out_path, input_path=audio_src, overwrite=overwrite)
        self.out_path = Path(out_path)
        self.width = int(width)
        self.height = int(height)
        self.fps_out = float(fps_out)
        self.crf = int(crf)
        self.ffmpeg_exe = ffmpeg_exe or resolve_ffmpeg_exe()
        self.audio_src = audio_src
        self.tmp_path: Optional[Path] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._stderr_fh: Optional[Any] = None
        self.frames_written: int = 0

    def __enter__(self) -> "StreamingVideoEncoder":
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = _make_unique_temp_path(self.out_path, suffix=self.out_path.suffix)
        self._stderr_fh = tempfile.TemporaryFile(mode="w+b")
        cmd = _build_bt709_encode_cmd(
            exe=self.ffmpeg_exe,
            width=self.width,
            height=self.height,
            fps_out=self.fps_out,
            crf=self.crf,
            tmp_out_path=self.tmp_path,
            audio_src=self.audio_src,
        )
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_fh,
            )
        except Exception:
            if self._stderr_fh is not None:
                try:
                    self._stderr_fh.close()
                except OSError:
                    pass
                self._stderr_fh = None
            if self.tmp_path is not None and self.tmp_path.exists():
                self.tmp_path.unlink()
            self.tmp_path = None
            raise
        return self

    def write_frame(self, frame_u8: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("StreamingVideoEncoder is not open.")
        arr = np.ascontiguousarray(frame_u8, dtype=np.uint8)
        if arr.shape != (self.height, self.width, 3):
            raise ValueError(f"Frame shape mismatch: got {arr.shape}, expected {(self.height, self.width, 3)}")
        try:
            self._proc.stdin.write(arr.tobytes())
        except BrokenPipeError as exc:
            stderr_txt = _read_temp_stderr_tail(self._stderr_fh)
            raise RuntimeError(f"ffmpeg stdin pipe broke while encoding {self.out_path.name}: {stderr_txt}") from exc
        self.frames_written += 1

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        proc = self._proc
        stderr_fh = self._stderr_fh
        self._proc = None
        self._stderr_fh = None
        if proc is None:
            if stderr_fh is not None:
                try:
                    stderr_fh.close()
                except OSError:
                    pass
            return
        stderr_tail = ""
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            rc = proc.wait(timeout=600)
            stderr_tail = _read_temp_stderr_tail(stderr_fh)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except OSError:
                    pass
                proc.wait()
            if self.tmp_path is not None and self.tmp_path.exists():
                self.tmp_path.unlink()
            raise
        finally:
            if stderr_fh is not None:
                try:
                    stderr_fh.close()
                except OSError:
                    pass

        if exc_type is not None:
            if self.tmp_path is not None and self.tmp_path.exists():
                self.tmp_path.unlink()
            return

        if rc != 0:
            if self.tmp_path is not None and self.tmp_path.exists():
                self.tmp_path.unlink()
            raise RuntimeError(f"ffmpeg encode failed for {self.out_path.name} (rc={rc}): {stderr_tail}")
        if self.frames_written <= 0:
            if self.tmp_path is not None and self.tmp_path.exists():
                self.tmp_path.unlink()
            raise ValueError(f"No frames written while encoding {self.out_path.name}")
        if self.tmp_path is None:
            raise RuntimeError(f"StreamingVideoEncoder missing temporary file path for {self.out_path.name}")
        os.replace(self.tmp_path, self.out_path)


def encode_video_frames(
    frames_u8: Iterable[np.ndarray],
    out_path: Path,
    fps_out: float,
    crf: int = 14,
    ffmpeg_exe: Optional[str] = None,
    audio_src: Optional[Path] = None,
    overwrite: bool = False,
) -> None:
    """
    Stream-encode uint8 RGB frames into BT.709 limited-range H.264 MP4 via Popen(stdin=PIPE)
    with atomic `.part.mp4 -> os.replace` finalization.
    """
    validate_output_path(out_path, input_path=audio_src, overwrite=overwrite)
    it = iter(frames_u8)
    try:
        first = np.ascontiguousarray(next(it), dtype=np.uint8)
    except StopIteration as exc:
        raise ValueError("Cannot encode empty frame sequence.") from exc
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError(f"Expected frame shape [H, W, 3], got {first.shape}")
    h, w = int(first.shape[0]), int(first.shape[1])
    with StreamingVideoEncoder(
        out_path=out_path,
        width=w,
        height=h,
        fps_out=fps_out,
        crf=crf,
        ffmpeg_exe=ffmpeg_exe,
        audio_src=audio_src,
        overwrite=overwrite,
    ) as enc:
        enc.write_frame(first)
        for frame in it:
            enc.write_frame(frame)


# --------------------------------------------------------------------------- Multi-signal HardCutDetector

def _downsample_rgb(frame_u8: np.ndarray, max_side: int = 160) -> np.ndarray:
    """Fast deterministic area/bilinear downsample to small RGB float32 [0, 255] for analysis."""
    h, w = frame_u8.shape[:2]
    if max(h, w) <= max_side:
        return frame_u8.astype(np.float32)
    scale = float(max_side) / float(max(h, w))
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    im = Image.fromarray(frame_u8, mode="RGB").resize((nw, nh), resample=Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def _rgb_to_luma(rgb_f32: np.ndarray) -> np.ndarray:
    """BT.709 luminance in [0, 255]."""
    return 0.2126 * rgb_f32[..., 0] + 0.7152 * rgb_f32[..., 1] + 0.0722 * rgb_f32[..., 2]


def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3x3 Sobel gradient magnitude on 2D float32 array."""
    p = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.sqrt(gx * gx + gy * gy + 1e-8)


def _pearson_corr(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float:
    """Safe Pearson correlation in [-1, 1]. Returns 1.0 if both arrays are near-constant."""
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    a0 = af - af.mean()
    b0 = bf - bf.mean()
    na = float(np.sqrt(np.dot(a0, a0)))
    nb = float(np.sqrt(np.dot(b0, b0)))
    if na < eps and nb < eps:
        return 1.0
    if na < eps or nb < eps:
        return 0.0
    val = float(np.dot(a0, b0) / (na * nb))
    return float(np.clip(val, -1.0, 1.0))


def _color_hist_correlation(rgb0: np.ndarray, rgb1: np.ndarray, bins: int = 16) -> float:
    """Normalized per-channel RGB + RG-chromaticity histogram Pearson correlation."""
    h0_parts: List[np.ndarray] = []
    h1_parts: List[np.ndarray] = []
    for c in range(3):
        c0, _ = np.histogram(rgb0[..., c], bins=bins, range=(0.0, 256.0))
        c1, _ = np.histogram(rgb1[..., c], bins=bins, range=(0.0, 256.0))
        h0_parts.append(c0.astype(np.float64) / max(float(c0.sum()), 1.0))
        h1_parts.append(c1.astype(np.float64) / max(float(c1.sum()), 1.0))

    # Chromaticity (R-G, B-G) adds brightness-invariant color palette cue
    rg0 = rgb0[..., 0] - rgb0[..., 1]
    rg1 = rgb1[..., 0] - rgb1[..., 1]
    bg0 = rgb0[..., 2] - rgb0[..., 1]
    bg1 = rgb1[..., 2] - rgb1[..., 1]
    for d0, d1 in ((rg0, rg1), (bg0, bg1)):
        c0, _ = np.histogram(d0, bins=bins, range=(-255.0, 256.0))
        c1, _ = np.histogram(d1, bins=bins, range=(-255.0, 256.0))
        h0_parts.append(c0.astype(np.float64) / max(float(c0.sum()), 1.0))
        h1_parts.append(c1.astype(np.float64) / max(float(c1.sum()), 1.0))

    return _pearson_corr(np.concatenate(h0_parts), np.concatenate(h1_parts))


def _patchwise_median_struct_corr(
    g0: np.ndarray,
    g1: np.ndarray,
    e0: np.ndarray,
    e1: np.ndarray,
    grid: int = 4,
) -> float:
    """
    Median across a `grid x grid` spatial partition of max(luma_corr, edge_corr) per tile.
    Local explosions/flashes perturb only a subset of tiles, keeping the median high,
    whereas true hard cuts break structural correlation globally across nearly all tiles.
    """
    h, w = g0.shape
    ys = np.linspace(0, h, grid + 1, dtype=int)
    xs = np.linspace(0, w, grid + 1, dtype=int)
    tile_corrs: List[float] = []
    for r in range(grid):
        for c in range(grid):
            y0, y1 = int(ys[r]), int(ys[r + 1])
            x0, x1 = int(xs[c]), int(xs[c + 1])
            if y1 <= y0 + 1 or x1 <= x0 + 1:
                continue
            lc = _pearson_corr(g0[y0:y1, x0:x1], g1[y0:y1, x0:x1])
            ec = _pearson_corr(e0[y0:y1, x0:x1], e1[y0:y1, x0:x1])
            tile_corrs.append(max(lc, ec))
    if not tile_corrs:
        return _pearson_corr(g0, g1)
    return float(np.median(tile_corrs))


def _pool8_mae_01(f0_u8: np.ndarray, f1_u8: np.ndarray) -> float:
    """Grain-resistant 8x8 average-pooled MAE in [0, 1] for on-twos/held-frame detection."""
    h, w = f0_u8.shape[:2]
    hh = (h // 8) * 8
    ww = (w // 8) * 8
    if hh == 0 or ww == 0:
        return float(np.mean(np.abs(f0_u8.astype(np.float32) - f1_u8.astype(np.float32))) / 255.0)
    a = f0_u8[:hh, :ww].astype(np.float32).reshape(hh // 8, 8, ww // 8, 8, 3).mean(axis=(1, 3))
    b = f1_u8[:hh, :ww].astype(np.float32).reshape(hh // 8, 8, ww // 8, 8, 3).mean(axis=(1, 3))
    return float(np.mean(np.abs(a - b)) / 255.0)


def _hist3d_bhatt_sim(rgb0: np.ndarray, rgb1: np.ndarray, bins: int = 8) -> float:
    """Bhattacharyya similarity in [0, 1] on joint 3D RGB histogram."""
    q0 = np.clip((rgb0 * (float(bins) / 256.0)).astype(np.int32), 0, bins - 1)
    q1 = np.clip((rgb1 * (float(bins) / 256.0)).astype(np.int32), 0, bins - 1)
    idx0 = (q0[..., 0] * bins + q0[..., 1]) * bins + q0[..., 2]
    idx1 = (q1[..., 0] * bins + q1[..., 1]) * bins + q1[..., 2]
    n_bins = bins * bins * bins
    h0 = np.bincount(idx0.reshape(-1), minlength=n_bins).astype(np.float64)
    h1 = np.bincount(idx1.reshape(-1), minlength=n_bins).astype(np.float64)
    h0 /= max(float(h0.sum()), 1.0)
    h1 /= max(float(h1.sum()), 1.0)
    return float(np.sum(np.sqrt(h0 * h1)))


def _quad_hist3d_mean(rgb0: np.ndarray, rgb1: np.ndarray, bins: int = 6) -> float:
    """Mean 3D RGB Bhattacharyya similarity across 2x2 spatial quadrants (shift-tolerant, layout-aware)."""
    h, w = rgb0.shape[:2]
    mh, mw = max(h // 2, 1), max(w // 2, 1)
    if h < 4 or w < 4:
        return _hist3d_bhatt_sim(rgb0, rgb1, bins=bins)
    sims = (
        _hist3d_bhatt_sim(rgb0[:mh, :mw], rgb1[:mh, :mw], bins=bins),
        _hist3d_bhatt_sim(rgb0[:mh, mw:], rgb1[:mh, mw:], bins=bins),
        _hist3d_bhatt_sim(rgb0[mh:, :mw], rgb1[mh:, :mw], bins=bins),
        _hist3d_bhatt_sim(rgb0[mh:, mw:], rgb1[mh:, mw:], bins=bins),
    )
    return float(sum(sims) * 0.25)


def _hist_luma_shifted_bhatt_sim(
    rgb0: np.ndarray,
    rgb1: np.ndarray,
    g0: np.ndarray,
    g1: np.ndarray,
    bins: int = 8,
    min_std: float = 3.0,
) -> float:
    """3D RGB Bhattacharyya similarity after scalar global luma shift (compensates additive in-shot flash)."""
    if float(g0.std()) < min_std or float(g1.std()) < min_std:
        return _hist3d_bhatt_sim(rgb0, rgb1, bins=bins)
    delta = float(g0.mean() - g1.mean())
    rgb1_s = np.clip(rgb1 + delta, 0.0, 255.0)
    return _hist3d_bhatt_sim(rgb0, rgb1_s, bins=bins)


def _chroma2d_bhatt_sim(
    rgb0: np.ndarray,
    rgb1: np.ndarray,
    g0: np.ndarray,
    g1: np.ndarray,
    bins: int = 16,
    min_std: float = 3.0,
) -> float:
    """2D chromaticity (R-G, B-G) Bhattacharyya similarity (invariant to additive global brightness shifts)."""
    if float(g0.std()) < min_std or float(g1.std()) < min_std:
        return 0.0
    scale = float(bins) / 511.0
    rg0 = np.clip(((rgb0[..., 0] - rgb0[..., 1] + 255.0) * scale).astype(np.int32), 0, bins - 1)
    bg0 = np.clip(((rgb0[..., 2] - rgb0[..., 1] + 255.0) * scale).astype(np.int32), 0, bins - 1)
    rg1 = np.clip(((rgb1[..., 0] - rgb1[..., 1] + 255.0) * scale).astype(np.int32), 0, bins - 1)
    bg1 = np.clip(((rgb1[..., 2] - rgb1[..., 1] + 255.0) * scale).astype(np.int32), 0, bins - 1)
    idx0 = rg0 * bins + bg0
    idx1 = rg1 * bins + bg1
    n_bins = bins * bins
    h0 = np.bincount(idx0.reshape(-1), minlength=n_bins).astype(np.float64)
    h1 = np.bincount(idx1.reshape(-1), minlength=n_bins).astype(np.float64)
    h0 /= max(float(h0.sum()), 1.0)
    h1 /= max(float(h1.sum()), 1.0)
    return float(np.sum(np.sqrt(h0 * h1)))


def _lowpass_grid_corr(arr0: np.ndarray, arr1: np.ndarray, grid: int = 8) -> float:
    """Coarse grid x grid mean-pooled Pearson correlation (shift-tolerant macro spatial layout)."""
    h, w = arr0.shape[:2]
    ys = np.linspace(0, h, grid + 1, dtype=int)
    xs = np.linspace(0, w, grid + 1, dtype=int)
    v0 = []
    v1 = []
    for r in range(grid):
        for c in range(grid):
            y0, y1 = int(ys[r]), int(ys[r + 1])
            x0, x1 = int(xs[c]), int(xs[c + 1])
            if y1 <= y0 or x1 <= x0:
                continue
            v0.append(arr0[y0:y1, x0:x1].mean(axis=(0, 1)))
            v1.append(arr1[y0:y1, x0:x1].mean(axis=(0, 1)))
    if not v0:
        return _pearson_corr(arr0, arr1)
    return _pearson_corr(np.asarray(v0, dtype=np.float64), np.asarray(v1, dtype=np.float64))


@dataclass(frozen=True)
class CutDecision:
    is_hard_cut: bool
    is_flash: bool
    is_smear: bool
    hist_corr: float
    edge_corr: float
    patch_struct_corr: float
    norm_luma_corr: float
    global_mad_01: float
    luma_norm_mad_01: float
    abs_luma_shift_01: float
    delta_bright_frac: float
    edge_energy_ratio: float
    reason: str
    hist3d_sim: float = 0.0
    hist3d_shift_sim: float = 0.0
    quad_hist3d_mean: float = 0.0
    quad_hist3d_shift: float = 0.0
    chroma2d_sim: float = 0.0
    lowpass_rgb_corr: float = 0.0
    lowpass_luma_corr: float = 0.0


@dataclass(frozen=True)
class HardCutDetectorConfig:
    """
    Calibrated strictly on full 1080p frames from 5 Train anime series
    (AKUDAMA_DRIVE, DEMON_SLAYER, FATE_GROUP, GOD_OF_HIGH_SCHOOL, JUJUTSU_KAISEN)
    and verified independently on 5 held-out Train series (zero Val/Test access).
    """
    analysis_max_side: int = 160
    # Path A: Uniform / low-contrast endpoint cut (catches cut-to-white/black and dark RGB 10->31)
    uniform_frame_std_thr: float = 3.0
    uniform_cut_mad_thr: float = 0.075
    # Strong macro-layout preservation veto (protects fast pans & motion smears)
    strong_layout_lp_rgb_thr: float = 0.70
    strong_layout_patch_thr: float = 0.42
    strong_layout_quad_thr: float = 0.88
    # Path B: Extreme color break (catches drastic palette jumps without chroma2d veto)
    extreme_mad_thr: float = 0.14
    extreme_quad_thr: float = 0.56
    extreme_lp_rgb_thr: float = 0.72
    extreme_patch_thr: float = 0.35
    # Surgical severe color-break clause without patch_struct_corr veto (#497)
    severe_color_mad_thr: float = 0.25
    severe_color_quad_thr: float = 0.12
    severe_color_hist_shift_thr: float = 0.30
    # Path C: Shift-tolerant structural / layout break
    struct_mad_thr: float = 0.09
    struct_deep_quad_thr: float = 0.84
    struct_deep_lp_rgb_thr: float = 0.25
    struct_deep_patch_thr: float = 0.18
    struct_mid_quad_thr: float = 0.78
    struct_mid_lp_rgb_thr: float = 0.45
    struct_mid_patch_thr: float = 0.34
    struct_soft_quad_thr: float = 0.72
    struct_soft_lp_rgb_thr: float = 0.62
    struct_soft_patch_thr: float = 0.36
    struct_shift_quad_thr: float = 0.76
    struct_shift_quad_shift_thr: float = 0.78
    struct_shift_lp_rgb_thr: float = 0.55
    struct_shift_patch_thr: float = 0.32
    # Relative spike booster when prev/next temporal context is available
    ctx_spike_min_mad: float = 0.11
    ctx_spike_mad_ratio: float = 2.2
    ctx_spike_neighbor_quad_thr: float = 0.85
    ctx_spike_quad_thr: float = 0.84
    ctx_spike_patch_thr: float = 0.38
    ctx_spike_lp_rgb_thr: float = 0.65
    # In-shot flash / explosion protection (requires preserved spatial structure + color floor; NO chroma2d-only bypass)
    flash_luma_shift_thr: float = 0.14
    flash_bright_delta_thr: float = 0.10
    flash_min_quad_shift_thr: float = 0.30
    flash_min_hist3d_shift_thr: float = 0.25
    flash_lp_luma_thr: float = 0.48
    flash_patch_thr: float = 0.25
    flash_lp_rgb_thr: float = 0.52
    flash_rgb_patch_thr: float = 0.22
    flash_quad_shift_thr: float = 0.58
    flash_high_lp_luma_thr: float = 0.65
    flash_high_quad_shift_thr: float = 0.70
    # Opt-in smear detection thresholds
    smear_mad_thr: float = 0.12
    smear_edge_ratio_lo: float = 0.45
    smear_edge_ratio_hi: float = 2.25


def _pair_similar_to_same_shot(rgb0: np.ndarray, rgb1: np.ndarray) -> bool:
    """Fast check whether two downsampled frames belong to the same underlying shot."""
    quad_h = _quad_hist3d_mean(rgb0, rgb1, bins=6)
    lp_rgb = _lowpass_grid_corr(rgb0, rgb1, grid=8)
    if quad_h >= 0.78 and lp_rgb >= 0.45:
        return True
    global_mad = float(np.mean(np.abs(rgb1 - rgb0)) / 255.0)
    if quad_h >= 0.85 and global_mad <= 0.16:
        return True
    if lp_rgb >= 0.72 and quad_h >= 0.50:
        g0 = _rgb_to_luma(rgb0)
        g1 = _rgb_to_luma(rgb1)
        e0 = _sobel_magnitude(g0)
        e1 = _sobel_magnitude(g1)
        patch_s = _patchwise_median_struct_corr(g0, g1, e0, e1, grid=4)
        if patch_s >= 0.35:
            return True
    return False


class HardCutDetector:
    """
    Multi-signal hard-cut detector calibrated on full 1080p 2D anime Train split:
      - Three orthogonal hard-cut paths:
          1. Uniform / low-contrast endpoint cut (catches cut-to-white/black & dark RGB 10->31)
          2. Extreme color break (catches drastic palette jumps like CLIP_4169->CLIP_4301)
          3. Shift-tolerant structural / layout break (+ relative spike booster with prev/next context)
      - In-shot flash / explosion protection requires genuine post-luma-normalization spatial structure
        (no chroma2d-only or hist3d-only bypass) and verifies return-to-shot when prev/next context
        is supplied so permanent scene cuts are never overridden by `is_flash`.
    """

    def __init__(self, config: Optional[HardCutDetectorConfig] = None) -> None:
        self.config = config or HardCutDetectorConfig()

    def evaluate_pair(
        self,
        frame0_u8: np.ndarray,
        frame1_u8: np.ndarray,
        prev_frame_u8: Optional[np.ndarray] = None,
        next_frame_u8: Optional[np.ndarray] = None,
    ) -> CutDecision:
        cfg = self.config
        rgb0 = _downsample_rgb(frame0_u8, max_side=cfg.analysis_max_side)
        rgb1 = _downsample_rgb(frame1_u8, max_side=cfg.analysis_max_side)
        rgb_prev = _downsample_rgb(prev_frame_u8, max_side=cfg.analysis_max_side) if prev_frame_u8 is not None else None
        rgb_next = _downsample_rgb(next_frame_u8, max_side=cfg.analysis_max_side) if next_frame_u8 is not None else None

        g0 = _rgb_to_luma(rgb0)
        g1 = _rgb_to_luma(rgb1)
        e0 = _sobel_magnitude(g0)
        e1 = _sobel_magnitude(g1)

        mu0, sd0 = float(g0.mean()), float(g0.std())
        mu1, sd1 = float(g1.mean()), float(g1.std())
        min_std = min(sd0, sd1)

        hist_corr = _color_hist_correlation(rgb0, rgb1, bins=16)
        hist3d_sim = _hist3d_bhatt_sim(rgb0, rgb1, bins=8)
        quad_hist3d_mean = _quad_hist3d_mean(rgb0, rgb1, bins=6)
        hist3d_shift_sim = _hist_luma_shifted_bhatt_sim(
            rgb0, rgb1, g0, g1, bins=8, min_std=cfg.uniform_frame_std_thr
        )
        if min_std >= cfg.uniform_frame_std_thr:
            rgb1_shifted = np.clip(rgb1 + (mu0 - mu1), 0.0, 255.0)
            quad_hist3d_shift = _quad_hist3d_mean(rgb0, rgb1_shifted, bins=6)
        else:
            quad_hist3d_shift = quad_hist3d_mean
        chroma2d_sim = _chroma2d_bhatt_sim(
            rgb0, rgb1, g0, g1, bins=16, min_std=cfg.uniform_frame_std_thr
        )

        edge_corr = _pearson_corr(e0, e1)
        norm_luma_corr = _pearson_corr(g0, g1)
        patch_struct_corr = _patchwise_median_struct_corr(g0, g1, e0, e1, grid=4)
        lowpass_rgb_corr = _lowpass_grid_corr(rgb0, rgb1, grid=8)
        lowpass_luma_corr = _lowpass_grid_corr(g0, g1, grid=8)

        global_mad_01 = float(np.mean(np.abs(rgb1 - rgb0)) / 255.0)

        if sd1 < cfg.uniform_frame_std_thr or sd0 < cfg.uniform_frame_std_thr:
            luma_norm_mad_01 = global_mad_01
        else:
            g1_adj = (g1 - mu1) * (sd0 / max(sd1, 1e-3)) + mu0
            luma_norm_mad_01 = float(np.mean(np.abs(np.clip(g1_adj, 0.0, 255.0) - g0)) / 255.0)

        abs_luma_shift_01 = abs(mu1 - mu0) / 255.0
        b0 = float(np.mean(g0 >= 230.0))
        b1 = float(np.mean(g1 >= 230.0))
        delta_bright_frac = abs(b1 - b0)

        edge_e0 = float(np.mean(e0))
        edge_e1 = float(np.mean(e1))
        edge_energy_ratio = (edge_e1 + 1e-3) / (edge_e0 + 1e-3)

        # 1. Genuine in-shot flash / explosion check (spatial structure required; return-to-shot if context given)
        has_flash_luminance_event = (
            abs_luma_shift_01 >= cfg.flash_luma_shift_thr
            or delta_bright_frac >= cfg.flash_bright_delta_thr
        )
        preserves_shot_structure = (
            (min_std >= cfg.uniform_frame_std_thr)
            and (max(quad_hist3d_mean, quad_hist3d_shift) >= cfg.flash_min_quad_shift_thr)
            and (max(hist3d_sim, hist3d_shift_sim) >= cfg.flash_min_hist3d_shift_thr)
            and (
                (lowpass_luma_corr >= cfg.flash_lp_luma_thr and patch_struct_corr >= cfg.flash_patch_thr)
                or (
                    lowpass_rgb_corr >= cfg.flash_lp_rgb_thr
                    and patch_struct_corr >= cfg.flash_rgb_patch_thr
                    and quad_hist3d_shift >= cfg.flash_quad_shift_thr
                )
                or (lowpass_luma_corr >= cfg.flash_high_lp_luma_thr and quad_hist3d_shift >= cfg.flash_high_quad_shift_thr)
            )
        )

        context_confirms_flash = False
        context_rejects_flash = False
        if rgb_prev is not None or rgb_next is not None:
            ret_forward = (rgb_next is not None) and _pair_similar_to_same_shot(rgb0, rgb_next)
            ret_backward = (rgb_prev is not None) and _pair_similar_to_same_shot(rgb_prev, rgb1)
            if ret_forward or ret_backward:
                context_confirms_flash = True
            elif rgb_prev is not None and rgb_next is not None:
                if _pair_similar_to_same_shot(rgb_prev, rgb0) and _pair_similar_to_same_shot(rgb1, rgb_next):
                    context_rejects_flash = True

        if has_flash_luminance_event and context_confirms_flash and (min_std >= cfg.uniform_frame_std_thr or lowpass_luma_corr >= 0.30):
            is_flash = True
        elif has_flash_luminance_event and preserves_shot_structure and (not context_rejects_flash):
            is_flash = True
        else:
            is_flash = False

        # 2. Three orthogonal hard-cut paths
        uniform_endpoint_cut = (min_std < cfg.uniform_frame_std_thr) and (global_mad_01 >= cfg.uniform_cut_mad_thr)
        strong_layout_preserved = (
            (lowpass_rgb_corr >= cfg.strong_layout_lp_rgb_thr and patch_struct_corr >= cfg.strong_layout_patch_thr)
            or (quad_hist3d_mean >= cfg.strong_layout_quad_thr)
        )
        severe_color_break = (
            (not strong_layout_preserved)
            and (global_mad_01 >= cfg.severe_color_mad_thr)
            and (quad_hist3d_mean <= cfg.severe_color_quad_thr)
            and (hist3d_shift_sim <= cfg.severe_color_hist_shift_thr)
        )
        extreme_color_break = severe_color_break or (
            (not strong_layout_preserved)
            and (global_mad_01 >= cfg.extreme_mad_thr)
            and (quad_hist3d_mean <= cfg.extreme_quad_thr)
            and (lowpass_rgb_corr <= cfg.extreme_lp_rgb_thr)
            and (patch_struct_corr <= cfg.extreme_patch_thr)
        )
        structural_layout_break = (
            (not strong_layout_preserved)
            and (global_mad_01 >= cfg.struct_mad_thr)
            and (
                (
                    quad_hist3d_mean <= cfg.struct_deep_quad_thr
                    and lowpass_rgb_corr <= cfg.struct_deep_lp_rgb_thr
                    and patch_struct_corr <= cfg.struct_deep_patch_thr
                )
                or (
                    quad_hist3d_mean <= cfg.struct_mid_quad_thr
                    and lowpass_rgb_corr <= cfg.struct_mid_lp_rgb_thr
                    and patch_struct_corr <= cfg.struct_mid_patch_thr
                )
                or (
                    quad_hist3d_mean <= cfg.struct_soft_quad_thr
                    and lowpass_rgb_corr <= cfg.struct_soft_lp_rgb_thr
                    and patch_struct_corr <= cfg.struct_soft_patch_thr
                )
                or (
                    quad_hist3d_mean <= cfg.struct_shift_quad_thr
                    and quad_hist3d_shift <= cfg.struct_shift_quad_shift_thr
                    and lowpass_rgb_corr <= cfg.struct_shift_lp_rgb_thr
                    and patch_struct_corr <= cfg.struct_shift_patch_thr
                )
            )
        )

        context_spike_cut = False
        if (rgb_prev is not None) and (rgb_next is not None) and (not strong_layout_preserved) and (not is_flash):
            prev_mad = float(np.mean(np.abs(rgb0 - rgb_prev)) / 255.0)
            next_mad = float(np.mean(np.abs(rgb_next - rgb1)) / 255.0)
            prev_quad = _quad_hist3d_mean(rgb_prev, rgb0, bins=6)
            next_quad = _quad_hist3d_mean(rgb1, rgb_next, bins=6)
            neighbor_mad = max(prev_mad, next_mad)
            neighbor_quad = min(prev_quad, next_quad)
            if (
                global_mad_01 >= max(cfg.ctx_spike_min_mad, cfg.ctx_spike_mad_ratio * neighbor_mad)
                and neighbor_quad >= cfg.ctx_spike_neighbor_quad_thr
                and quad_hist3d_mean <= cfg.ctx_spike_quad_thr
                and patch_struct_corr <= cfg.ctx_spike_patch_thr
                and lowpass_rgb_corr <= cfg.ctx_spike_lp_rgb_thr
            ):
                context_spike_cut = True

        is_hard_cut = bool(
            (not is_flash)
            and (uniform_endpoint_cut or extreme_color_break or structural_layout_break or context_spike_cut)
        )

        # 3. Opt-in smear signal (only acted upon when --enable-smear-fallback is True)
        is_smear = bool(
            (not is_hard_cut)
            and (not is_flash)
            and global_mad_01 >= cfg.smear_mad_thr
            and (edge_energy_ratio <= cfg.smear_edge_ratio_lo or edge_energy_ratio >= cfg.smear_edge_ratio_hi)
        )

        if is_hard_cut:
            if uniform_endpoint_cut:
                reason = "hard_cut_uniform_endpoint"
            elif extreme_color_break:
                reason = "hard_cut_extreme_color"
            elif structural_layout_break:
                reason = "hard_cut_structural_layout"
            else:
                reason = "hard_cut_context_spike"
        elif is_flash:
            reason = "in_shot_flash_or_explosion"
        elif is_smear:
            reason = "motion_smear_candidate"
        else:
            reason = "continuous_shot"

        return CutDecision(
            is_hard_cut=is_hard_cut,
            is_flash=is_flash,
            is_smear=is_smear,
            hist_corr=round(hist_corr, 6),
            edge_corr=round(edge_corr, 6),
            patch_struct_corr=round(patch_struct_corr, 6),
            norm_luma_corr=round(norm_luma_corr, 6),
            global_mad_01=round(global_mad_01, 6),
            luma_norm_mad_01=round(luma_norm_mad_01, 6),
            abs_luma_shift_01=round(abs_luma_shift_01, 6),
            delta_bright_frac=round(delta_bright_frac, 6),
            edge_energy_ratio=round(edge_energy_ratio, 6),
            reason=reason,
            hist3d_sim=round(hist3d_sim, 6),
            hist3d_shift_sim=round(hist3d_shift_sim, 6),
            quad_hist3d_mean=round(quad_hist3d_mean, 6),
            quad_hist3d_shift=round(quad_hist3d_shift, 6),
            chroma2d_sim=round(chroma2d_sim, 6),
            lowpass_rgb_corr=round(lowpass_rgb_corr, 6),
            lowpass_luma_corr=round(lowpass_luma_corr, 6),
        )

    def detect(self, frame0_u8: np.ndarray, frame1_u8: np.ndarray) -> CutDecision:
        """Backward-compatible 2-frame alias for `evaluate_pair(frame0_u8, frame1_u8)`."""
        return self.evaluate_pair(frame0_u8, frame1_u8)


def nearest_frame_hold(frame0_u8: np.ndarray, frame1_u8: np.ndarray, t: float) -> np.ndarray:
    """Exact nearest-frame duplication on hard cut / opt-in fallback (0 cross-fade/morphing)."""
    return frame0_u8.copy() if float(t) <= 0.5 else frame1_u8.copy()


# --------------------------------------------------------------------------- On-twos detection

def detect_unique_keyframe_indices(frames_u8: np.ndarray, pool8_mae_thr: float = 0.008) -> List[int]:
    """
    Detect unique keyframe indices in [0, T-1] using grain-resistant 8x8 pooled MAE.
    Always includes index 0.
    """
    n = int(frames_u8.shape[0])
    if n <= 0:
        return []
    uniq = [0]
    for i in range(1, n):
        if _pool8_mae_01(frames_u8[uniq[-1]], frames_u8[i]) > pool8_mae_thr:
            uniq.append(i)
    return uniq


def count_on_twos_spans(unique_indices: Sequence[int], total_frames: int) -> int:
    """Count spans of length >= 2 (on-2s / on-3s held frames), including trailing hold if >= 2."""
    if not unique_indices:
        return 0
    spans = 0
    for j in range(len(unique_indices) - 1):
        if (unique_indices[j + 1] - unique_indices[j]) >= 2:
            spans += 1
    if (total_frames - unique_indices[-1]) >= 2:
        spans += 1
    return spans


# --------------------------------------------------------------------------- Pipeline config & core render

@dataclass(frozen=True)
class PipelineConfig:
    multiplier: int = 2
    slow_fps: Optional[float] = None
    hard_cut_guard: bool = True
    enable_on_twos_dedup: bool = False
    enable_flash_fallback: bool = False
    enable_smear_fallback: bool = False
    on_twos_pool8_mae_thr: float = 0.008
    crf: int = 14
    overwrite: bool = False
    backend: str = "rife426"
    use_ema: bool = True
    enable_held_frame_guard: bool = False
    held_frame_pool8_mae_thr: float = 0.008
    enable_confidence_fallback: bool = False
    conf_flip_mae_thr: float = 0.045
    conf_flip_p95_thr: float = 0.160
    conf_warp_res_mae_thr: float = 0.090
    conf_combined_risk_thr: float = 0.055
    conf_flip_weight: float = 0.65
    conf_warp_weight: float = 0.35

    def validate(self) -> None:
        if int(self.multiplier) not in SUPPORTED_MULTIPLIERS:
            raise ValueError(f"multiplier must be one of {SUPPORTED_MULTIPLIERS}, got {self.multiplier}")
        if self.slow_fps is not None and (not np.isfinite(self.slow_fps) or self.slow_fps <= 0.0):
            raise ValueError(f"slow_fps must be positive, got {self.slow_fps}")
        if str(self.backend) not in SUPPORTED_BACKENDS:
            raise ValueError(f"backend must be one of {SUPPORTED_BACKENDS}, got {self.backend!r}")
        if (not np.isfinite(self.held_frame_pool8_mae_thr)) or float(self.held_frame_pool8_mae_thr) < 0.0:
            raise ValueError(f"held_frame_pool8_mae_thr must be finite >= 0, got {self.held_frame_pool8_mae_thr}")
        self.confidence_config().validate()

    def confidence_config(self) -> _l2_guards.ConfidenceFallbackConfig:
        return _l2_guards.ConfidenceFallbackConfig(
            flip_mae_thr=float(self.conf_flip_mae_thr),
            flip_p95_thr=float(self.conf_flip_p95_thr),
            warp_res_mae_thr=float(self.conf_warp_res_mae_thr),
            combined_risk_thr=float(self.conf_combined_risk_thr),
            flip_weight=float(self.conf_flip_weight),
            warp_weight=float(self.conf_warp_weight),
        )


def compute_output_fps(input_fps: float, multiplier: int, slow_fps: Optional[float] = None) -> float:
    """Compute output FPS: `slow_fps` if specified, else `input_fps * multiplier`."""
    if slow_fps is not None:
        return float(slow_fps)
    return float(input_fps) * float(multiplier)


def compute_output_timestamps(num_output_frames: int, output_fps: float) -> List[float]:
    """Return exact presentation timestamps (seconds) for each output frame."""
    return [float(idx) / float(output_fps) for idx in range(int(num_output_frames))]


def _validate_rgb_frame(frame: Any, expected_shape: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB frame [H, W, 3], got shape={arr.shape}, dtype={arr.dtype}")
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"Inconsistent frame shape: got {arr.shape}, expected {expected_shape}")
    return arr


def _iter_validated_frames(frames_u8: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    if isinstance(frames_u8, np.ndarray):
        if frames_u8.ndim != 4 or frames_u8.shape[3] != 3 or frames_u8.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB [T, H, W, 3], got shape={frames_u8.shape}, dtype={frames_u8.dtype}")
        for i in range(int(frames_u8.shape[0])):
            yield frames_u8[i]
        return
    expected_shape: Optional[Tuple[int, int, int]] = None
    for frame in frames_u8:
        arr = _validate_rgb_frame(frame, expected_shape=expected_shape)
        if expected_shape is None:
            expected_shape = (int(arr.shape[0]), int(arr.shape[1]), 3)
        yield arr


def _iter_unique_keyframe_spans(
    frame_iter: Iterator[np.ndarray],
    pool8_mae_thr: float,
) -> Iterator[Tuple[np.ndarray, int]]:
    """Yield `(anchor_frame_u8, span_len)` in O(1) RAM by merging consecutive held frames."""
    try:
        anchor = next(frame_iter)
    except StopIteration:
        return
    span_len = 1
    for frame in frame_iter:
        if _pool8_mae_01(anchor, frame) <= pool8_mae_thr:
            span_len += 1
        else:
            yield anchor, span_len
            anchor = frame
            span_len = 1
    yield anchor, span_len


class _BoundedReservoir:
    """O(1)-memory reservoir sampler (deterministic Algorithm R) for streaming latency percentiles."""

    def __init__(self, max_size: int = MAX_LATENCY_RESERVOIR_SAMPLES, seed: int = 0) -> None:
        self.max_size = max(1, int(max_size))
        self._rng = random.Random(seed)
        self._samples: List[float] = []
        self.seen: int = 0

    def add(self, value: float) -> None:
        self.seen += 1
        if len(self._samples) < self.max_size:
            self._samples.append(float(value))
        else:
            j = self._rng.randrange(self.seen)
            if j < self.max_size:
                self._samples[j] = float(value)

    def percentile(self, q: float) -> float:
        if not self._samples:
            return 0.0
        return float(np.percentile(self._samples, q))

    def __len__(self) -> int:
        return len(self._samples)


def stream_render_frame_sequence(
    frames_u8: Iterable[np.ndarray],
    interpolator: InterpolatorFn,
    frame_sink: Callable[[np.ndarray], None],
    input_fps: float = 24.0,
    config: Optional[PipelineConfig] = None,
    detector: Optional[HardCutDetector] = None,
    device_name: str = "cpu",
    peak_vram_fn: Optional[Callable[[], float]] = None,
    detailed_interpolator: Optional[_l2_guards.DetailedInterpolatorFn] = None,
    backend_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Core P0 / M-Pipe streaming sequence renderer in O(1) RAM:
    consumes any frame iterable (e.g. `iter_bt709_video_frames` or `[T, H, W, 3]` ndarray),
    supplies `prev`/`next` temporal context to `HardCutDetector.evaluate_pair(...)`,
    optionally applies held-frame copy (`_pool8_mae_01`) and training-free frame-level
    confidence fallback (`|pred - unflip(pred_flip)|` + warp residual `|w0 - w1|`),
    and emits each uint8 RGB output frame directly to `frame_sink`.
    """
    t0_render = time.perf_counter()
    cfg = config or PipelineConfig()
    cfg.validate()
    det = detector or HardCutDetector()
    conf_cfg = cfg.confidence_config()

    mult = int(cfg.multiplier)
    output_fps = compute_output_fps(input_fps, mult, cfg.slow_fps)

    frame_latencies_ms = _BoundedReservoir(max_size=MAX_LATENCY_RESERVOIR_SAMPLES, seed=0)
    pair_latencies_ms = _BoundedReservoir(max_size=MAX_LATENCY_RESERVOIR_SAMPLES, seed=1)
    fb_tracker = _l2_guards.FallbackTelemetryTracker()
    total_pairs = 0
    hard_cuts_held = 0
    held_frames_copied = 0
    interpolated_frames = 0
    flash_fallbacks_triggered = 0
    smear_fallbacks_triggered = 0
    confidence_fallbacks_triggered = 0
    applied_on_twos_spans = 0
    detected_spans = 0
    emitted_frames = 0
    n_in = 0
    _cur_pair_interp_ms = 0.0
    _cur_pair_had_interp = False

    def _emit(frame_arr: np.ndarray) -> None:
        nonlocal emitted_frames
        frame_sink(frame_arr)
        emitted_frames += 1

    def _finish_pair_latency() -> None:
        nonlocal _cur_pair_interp_ms, _cur_pair_had_interp
        if _cur_pair_had_interp:
            pair_latencies_ms.add(_cur_pair_interp_ms)
        _cur_pair_interp_ms = 0.0
        _cur_pair_had_interp = False

    def _synthesize_or_hold(fa: np.ndarray, fc: np.ndarray, t_val: float, dec: CutDecision) -> np.ndarray:
        nonlocal hard_cuts_held, held_frames_copied, interpolated_frames
        nonlocal flash_fallbacks_triggered, smear_fallbacks_triggered, confidence_fallbacks_triggered
        nonlocal _cur_pair_interp_ms, _cur_pair_had_interp
        if cfg.hard_cut_guard and dec.is_hard_cut:
            hard_cuts_held += 1
            fb_tracker.record_slot("hard_cut")
            return nearest_frame_hold(fa, fc, t_val)
        if (
            cfg.enable_held_frame_guard
            and (not cfg.enable_on_twos_dedup)
            and _pool8_mae_01(fa, fc) <= float(cfg.held_frame_pool8_mae_thr)
        ):
            held_frames_copied += 1
            fb_tracker.record_slot("held_frame")
            return nearest_frame_hold(fa, fc, t_val)
        if cfg.enable_flash_fallback and dec.is_flash:
            flash_fallbacks_triggered += 1
            fb_tracker.record_slot("flash")
            return nearest_frame_hold(fa, fc, t_val)
        if cfg.enable_smear_fallback and dec.is_smear:
            smear_fallbacks_triggered += 1
            fb_tracker.record_slot("smear")
            return nearest_frame_hold(fa, fc, t_val)

        t0 = time.perf_counter()
        w0_u8: Optional[np.ndarray] = None
        w1_u8: Optional[np.ndarray] = None
        if cfg.enable_confidence_fallback and detailed_interpolator is not None:
            det_res = detailed_interpolator(fa, fc, float(t_val))
            pred_u8 = np.asarray(det_res.pred_u8, dtype=np.uint8)
            w0_u8 = det_res.w0_u8
            w1_u8 = det_res.w1_u8
        else:
            pred_u8 = np.asarray(interpolator(fa, fc, float(t_val)), dtype=np.uint8)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if cfg.enable_confidence_fallback:
            conf_ev = _l2_guards.evaluate_frame_confidence(
                fa,
                fc,
                float(t_val),
                pred_u8=pred_u8,
                interpolator=interpolator,
                w0_u8=w0_u8,
                w1_u8=w1_u8,
                config=conf_cfg,
            )
            total_slot_ms = dt_ms + float(conf_ev.eval_latency_ms)
            frame_latencies_ms.add(total_slot_ms)
            _cur_pair_interp_ms += total_slot_ms
            _cur_pair_had_interp = True
            if conf_ev.should_fallback:
                confidence_fallbacks_triggered += 1
                fb_tracker.record_slot("confidence_fallback", confidence_eval_ms=conf_ev.eval_latency_ms)
                return nearest_frame_hold(fa, fc, t_val)
            interpolated_frames += 1
            fb_tracker.record_slot("interpolated", confidence_eval_ms=conf_ev.eval_latency_ms)
            return pred_u8

        frame_latencies_ms.add(dt_ms)
        _cur_pair_interp_ms += dt_ms
        _cur_pair_had_interp = True
        interpolated_frames += 1
        fb_tracker.record_slot("interpolated")
        return pred_u8

    frame_iter = _iter_validated_frames(frames_u8)

    if not cfg.enable_on_twos_dedup:
        # Default mode: preserve animator cadence strictly, interpolate every adjacent pair (i, i+1)
        # Uses O(1) RAM 1-frame lookahead window: (prev_f, curr_f, next_f, lookahead_f)
        try:
            f0 = next(frame_iter)
            n_in += 1
            f1 = next(frame_iter)
            n_in += 1
        except StopIteration:
            raise ValueError(f"Input sequence must have >= 2 frames, got {n_in}")

        ot_anchor = f0
        ot_span_len = 1

        def _update_ot(fr: np.ndarray) -> None:
            nonlocal ot_anchor, ot_span_len, detected_spans
            if _pool8_mae_01(ot_anchor, fr) <= cfg.on_twos_pool8_mae_thr:
                ot_span_len += 1
            else:
                if ot_span_len >= 2:
                    detected_spans += 1
                ot_anchor = fr
                ot_span_len = 1

        _update_ot(f1)
        _emit(f0.copy())

        prev_f: Optional[np.ndarray] = None
        curr_f = f0
        next_f = f1

        for lookahead_f in frame_iter:
            n_in += 1
            _update_ot(lookahead_f)
            total_pairs += 1
            dec = det.evaluate_pair(curr_f, next_f, prev_frame_u8=prev_f, next_frame_u8=lookahead_f)
            for k in range(1, mult):
                t_val = float(k) / float(mult)
                _emit(_synthesize_or_hold(curr_f, next_f, t_val, dec))
            _finish_pair_latency()
            _emit(next_f.copy())
            prev_f, curr_f, next_f = curr_f, next_f, lookahead_f

        # Final pair (curr_f, next_f) with no lookahead
        total_pairs += 1
        dec = det.evaluate_pair(curr_f, next_f, prev_frame_u8=prev_f, next_frame_u8=None)
        for k in range(1, mult):
            t_val = float(k) / float(mult)
            _emit(_synthesize_or_hold(curr_f, next_f, t_val, dec))
        _finish_pair_latency()
        _emit(next_f.copy())

        if ot_span_len >= 2:
            detected_spans += 1
    else:
        # Opt-in on-twos dedup mode: O(1) RAM streaming over unique keyframe spans with 1-keyframe lookahead
        span_iter = _iter_unique_keyframe_spans(frame_iter, pool8_mae_thr=cfg.on_twos_pool8_mae_thr)
        try:
            curr_kf, curr_span = next(span_iter)
            n_in += curr_span
        except StopIteration:
            raise ValueError("Input sequence must have >= 2 frames, got 0")

        try:
            next_kf, next_span = next(span_iter)
            n_in += next_span
        except StopIteration:
            # Single unique keyframe across entire sequence
            if n_in < 2:
                raise ValueError(f"Input sequence must have >= 2 frames, got {n_in}")
            detected_spans += 1
            applied_on_twos_spans += 1
            _emit(curr_kf.copy())
            for _ in range((curr_span - 1) * mult):
                _emit(curr_kf.copy())
            next_kf = None
            next_span = 0

        if next_kf is not None:
            _emit(curr_kf.copy())
            prev_kf: Optional[np.ndarray] = None

            for look_kf, look_span in span_iter:
                n_in += look_span
                if curr_span >= 2:
                    detected_spans += 1
                    applied_on_twos_spans += 1
                total_pairs += 1
                dec = det.evaluate_pair(curr_kf, next_kf, prev_frame_u8=prev_kf, next_frame_u8=look_kf)
                total_substeps = curr_span * mult
                for s in range(1, total_substeps):
                    t_val = float(s) / float(total_substeps)
                    _emit(_synthesize_or_hold(curr_kf, next_kf, t_val, dec))
                _finish_pair_latency()
                _emit(next_kf.copy())
                prev_kf, curr_kf, curr_span, next_kf, next_span = curr_kf, next_kf, next_span, look_kf, look_span

            # Final unique-keyframe pair (curr_kf, next_kf)
            if curr_span >= 2:
                detected_spans += 1
                applied_on_twos_spans += 1
            total_pairs += 1
            dec = det.evaluate_pair(curr_kf, next_kf, prev_frame_u8=prev_kf, next_frame_u8=None)
            total_substeps = curr_span * mult
            for s in range(1, total_substeps):
                t_val = float(s) / float(total_substeps)
                _emit(_synthesize_or_hold(curr_kf, next_kf, t_val, dec))
            _finish_pair_latency()
            _emit(next_kf.copy())

            # Trailing held tail after last unique keyframe (if any)
            tail_frames = next_span - 1
            if tail_frames > 0:
                detected_spans += 1
                applied_on_twos_spans += 1
                for _ in range(tail_frames * mult):
                    _emit(next_kf.copy())

    expected_out = (n_in - 1) * mult + 1
    if emitted_frames != expected_out:
        raise RuntimeError(f"Output frame count mismatch: got {emitted_frames}, expected {expected_out}")

    p95_pair_latency_ms = pair_latencies_ms.percentile(95)
    p95_frame_latency_ms = frame_latencies_ms.percentile(95)
    if peak_vram_fn is not None:
        peak_vram_mib = float(peak_vram_fn())
    else:
        peak_vram_mib = 0.0

    total_render_ms = (time.perf_counter() - t0_render) * 1000.0
    fb_summary = fb_tracker.finalize(total_render_latency_ms=total_render_ms)

    telemetry: Dict[str, Any] = {
        "backend": str(cfg.backend),
        "total_pairs": int(total_pairs),
        "hard_cuts_held": int(hard_cuts_held),
        "held_frames_copied": int(held_frames_copied),
        "on_twos_spans": int(applied_on_twos_spans),
        "on_twos_spans_detected": int(detected_spans),
        "interpolated_frames": int(interpolated_frames),
        "p95_pair_latency_ms": round(p95_pair_latency_ms, 4),
        "p95_frame_latency_ms": round(p95_frame_latency_ms, 4),
        "p95_latency_ms": round(p95_pair_latency_ms, 4),
        "latency_unit": "ms_per_pair",
        "frame_latency_unit": "ms_per_interpolated_frame",
        "latency_reservoir_max_samples": int(MAX_LATENCY_RESERVOIR_SAMPLES),
        "latency_samples_retained": int(len(pair_latencies_ms)),
        "frame_latency_samples_retained": int(len(frame_latencies_ms)),
        "peak_vram_mib": round(peak_vram_mib, 3),
        "flash_fallbacks_triggered": int(flash_fallbacks_triggered),
        "smear_fallbacks_triggered": int(smear_fallbacks_triggered),
        "confidence_fallbacks_triggered": int(confidence_fallbacks_triggered),
        **fb_summary,
        "multiplier": int(mult),
        "input_fps": round(float(input_fps), 6),
        "output_fps": round(float(output_fps), 6),
        "slow_fps": float(cfg.slow_fps) if cfg.slow_fps is not None else None,
        "input_frames": int(n_in),
        "output_frames": int(emitted_frames),
        "device": str(device_name),
        "flags": {
            "hard_cut_guard": bool(cfg.hard_cut_guard),
            "enable_held_frame_guard": bool(cfg.enable_held_frame_guard),
            "enable_on_twos_dedup": bool(cfg.enable_on_twos_dedup),
            "enable_flash_fallback": bool(cfg.enable_flash_fallback),
            "enable_smear_fallback": bool(cfg.enable_smear_fallback),
            "enable_confidence_fallback": bool(cfg.enable_confidence_fallback),
        },
    }
    if backend_meta is not None:
        telemetry["backend_meta"] = dict(backend_meta)
    return telemetry


def render_frame_sequence(
    frames_u8: Iterable[np.ndarray],
    interpolator: InterpolatorFn,
    input_fps: float = 24.0,
    config: Optional[PipelineConfig] = None,
    detector: Optional[HardCutDetector] = None,
    device_name: str = "cpu",
    peak_vram_fn: Optional[Callable[[], float]] = None,
    detailed_interpolator: Optional[_l2_guards.DetailedInterpolatorFn] = None,
    backend_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Core P0 / M-Pipe sequence renderer (in-memory convenience wrapper around `stream_render_frame_sequence`).

    Returns:
      (out_frames_u8 [T_out, H, W, 3], telemetry_dict)
    """
    out_frames: List[np.ndarray] = []
    telemetry = stream_render_frame_sequence(
        frames_u8=frames_u8,
        interpolator=interpolator,
        frame_sink=out_frames.append,
        input_fps=input_fps,
        config=config,
        detector=detector,
        device_name=device_name,
        peak_vram_fn=peak_vram_fn,
        detailed_interpolator=detailed_interpolator,
        backend_meta=backend_meta,
    )
    out_arr = np.stack(out_frames, axis=0)
    return out_arr, telemetry


# --------------------------------------------------------------------------- Lazy RIFE model loader (GPU/CPU)

def _strip_known_prefixes(key: str) -> str:
    """Iteratively strip `module.` and `flownet.` prefixes (supports nested DDP/wrapper checkpoints)."""
    k = str(key)
    while True:
        if k.startswith("module."):
            k = k[len("module."):]
        elif k.startswith("flownet."):
            k = k[len("flownet."):]
        else:
            break
    return k


def extract_ifnet_state_dict(raw_blob: Any, expected_keys: Sequence[str]) -> Dict[str, Any]:
    """
    Unwrap checkpoint dict (`model` / `state_dict`), strip `module.` and `flownet.` prefixes,
    and strictly validate that 100% of `expected_keys` are present (raises RuntimeError otherwise).
    """
    if not isinstance(raw_blob, Mapping):
        raise RuntimeError(f"Checkpoint payload must be a mapping, got {type(raw_blob).__name__}")

    sd: Any = raw_blob
    for wrapper_key in ("model", "state_dict", "ema_state_dict"):
        if isinstance(sd, Mapping) and wrapper_key in sd and isinstance(sd[wrapper_key], Mapping):
            sd = sd[wrapper_key]
            break

    if not isinstance(sd, Mapping) or len(sd) == 0:
        raise RuntimeError("Checkpoint state_dict is empty or invalid.")

    expected_set = set(expected_keys)
    normalized: Dict[str, Any] = {}
    seen_raw: Dict[str, str] = {}
    for k, v in sd.items():
        nk = _strip_known_prefixes(k)
        if nk in normalized:
            raise RuntimeError(
                f"Checkpoint key collision after prefix normalization: '{k}' collides with '{seen_raw[nk]}' -> '{nk}'"
            )
        normalized[nk] = v
        seen_raw[nk] = str(k)

    matched_keys = expected_set & set(normalized.keys())
    missing_keys = sorted(expected_set - set(normalized.keys()))
    if len(matched_keys) == 0 or len(missing_keys) > 0:
        sample_missing = missing_keys[:8]
        raise RuntimeError(
            f"Incompatible IFNet checkpoint: matched={len(matched_keys)}/{len(expected_set)}, "
            f"missing={len(missing_keys)} (first missing: {sample_missing})"
        )

    extra_keys = sorted(set(normalized.keys()) - expected_set)
    disallowed_extra = [
        k for k in extra_keys
        if not any(k.startswith(pref) for pref in ALLOWED_EXTRA_CKPT_PREFIXES)
    ]
    if disallowed_extra:
        raise RuntimeError(
            f"Incompatible IFNet checkpoint: {len(disallowed_extra)} unexpected extra key(s) "
            f"outside allowlist {ALLOWED_EXTRA_CKPT_PREFIXES} (first: {disallowed_extra[:8]})"
        )

    return {k: normalized[k] for k in expected_keys}


def load_ifnet_weights_strict(flownet: Any, ckpt_path: Path) -> Dict[str, int]:
    """Load checkpoint into `flownet` with strict key/shape validation (never silent strict=False)."""
    import torch

    if not Path(ckpt_path).is_file():
        raise FileNotFoundError(f"RIFE checkpoint not found: {ckpt_path}")
    raw_blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    expected_keys = list(flownet.state_dict().keys())
    filtered_sd = extract_ifnet_state_dict(raw_blob, expected_keys)
    flownet.load_state_dict(filtered_sd, strict=True)
    return {"expected_keys": len(expected_keys), "loaded_keys": len(filtered_sd)}


def load_rife_interpolator(
    ckpt_path: Optional[Path] = None,
    scale: float = 1.0,
    device_str: str = "auto",
) -> Tuple[InterpolatorFn, str, Callable[[], float]]:
    """
    Lazily load IFNet_HDv3 checkpoint for real video rendering.
    Supports both `module.` (pretrained) and `flownet.` (08f/08g FT) prefixes with strict validation.
    Never called during offline mock unit tests.
    """
    import torch
    from model.IFNet_HDv3 import IFNet
    from model import warplayer

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    warplayer.device = device
    warplayer.backwarp_tenGrid.clear()

    if ckpt_path is None:
        ckpt_path = ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
    flownet = IFNet().to(device).eval()
    load_ifnet_weights_strict(flownet, Path(ckpt_path))

    use_s05 = float(scale) <= 0.5
    pad_factor = PAD_FACTOR_05 if use_s05 else PAD_FACTOR_10
    scale_list = list(SCALE_05_LIST if use_s05 else SCALE_10_LIST)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    @torch.inference_mode()
    def _interp(fa_u8: np.ndarray, fc_u8: np.ndarray, t_val: float) -> np.ndarray:
        h, w = fa_u8.shape[:2]
        ph = ((h - 1) // pad_factor + 1) * pad_factor
        pw = ((w - 1) // pad_factor + 1) * pad_factor
        ta = torch.from_numpy(fa_u8.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        tc = torch.from_numpy(fc_u8.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        if ph != h or pw != w:
            ta = torch.nn.functional.pad(ta, (0, pw - w, 0, ph - h), mode="replicate")
            tc = torch.nn.functional.pad(tc, (0, pw - w, 0, ph - h), mode="replicate")
        tt = torch.full((1, 1, 1, 1), float(t_val), device=device, dtype=ta.dtype)
        _, _, merged = flownet(torch.cat([ta, tc], dim=1), timestep=tt, scale_list=scale_list)
        pred = merged[4][0, :, :h, :w].clamp(0.0, 1.0)
        return (pred * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    def _peak_vram_mib() -> float:
        if device.type == "cuda":
            return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        return 0.0

    return _interp, str(device), _peak_vram_mib


def load_backend_interpolator(
    backend: str = "rife426",
    ckpt_path: Optional[Path] = None,
    scale: float = 1.0,
    device_str: str = "auto",
    use_ema: bool = True,
) -> Tuple[InterpolatorFn, _l2_guards.DetailedInterpolatorFn, str, Callable[[], float], Dict[str, Any]]:
    """
    Unified lazy backend loader untuk `--backend {rife426, anime_v3}` (0-GT).
    - `rife426`: memuat `IFNet_HDv3` (strict) + warp residual `(w0, w1)` dari `flow_list[4]`.
    - `anime_v3`: memuat `IFNet_AnimeV3` via `load_anime_v3_checkpoint(weights_only=True, strict=True)`.
    """
    b_name = str(backend).strip()
    if b_name not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {SUPPORTED_BACKENDS}")

    if b_name == "anime_v3":
        if ckpt_path is None:
            raise ValueError("Backend 'anime_v3' wajib menyediakan --ckpt menuju checkpoint IFNetAnimeV3 (.pt).")
        return _l2_guards.load_anime_v3_interpolator(
            Path(ckpt_path),
            scale=float(scale),
            device_str=str(device_str),
            use_ema=bool(use_ema),
        )

    import torch
    from model.IFNet_HDv3 import IFNet
    from model import warplayer

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    warplayer.device = device
    warplayer.backwarp_tenGrid.clear()

    resolved_ckpt = Path(ckpt_path) if ckpt_path is not None else (ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl")
    flownet = IFNet().to(device).eval()
    load_ifnet_weights_strict(flownet, resolved_ckpt)

    use_s05 = float(scale) <= 0.5
    pad_factor = PAD_FACTOR_05 if use_s05 else PAD_FACTOR_10
    scale_list = list(SCALE_05_LIST if use_s05 else SCALE_10_LIST)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    @torch.inference_mode()
    def _detailed_rife(fa_u8: np.ndarray, fc_u8: np.ndarray, t_val: float) -> _l2_guards.DetailedInterpolationResult:
        h, w = int(fa_u8.shape[0]), int(fa_u8.shape[1])
        ph = ((h - 1) // pad_factor + 1) * pad_factor
        pw = ((w - 1) // pad_factor + 1) * pad_factor
        ta = torch.from_numpy(fa_u8.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        tc = torch.from_numpy(fc_u8.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        if ph != h or pw != w:
            ta = torch.nn.functional.pad(ta, (0, pw - w, 0, ph - h), mode="replicate")
            tc = torch.nn.functional.pad(tc, (0, pw - w, 0, ph - h), mode="replicate")
        tt = torch.full((1, 1, 1, 1), float(t_val), device=device, dtype=ta.dtype)
        flow_list, _, merged = flownet(torch.cat([ta, tc], dim=1), timestep=tt, scale_list=scale_list)
        final_flow = flow_list[4]
        w0 = warplayer.warp(ta, final_flow[:, :2])[0, :, :h, :w].clamp(0.0, 1.0)
        w1 = warplayer.warp(tc, final_flow[:, 2:4])[0, :, :h, :w].clamp(0.0, 1.0)
        pred = merged[4][0, :, :h, :w].clamp(0.0, 1.0)
        return _l2_guards.DetailedInterpolationResult(
            pred_u8=(pred * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy(),
            w0_u8=(w0 * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy(),
            w1_u8=(w1 * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy(),
            backend="rife426",
            alpha=None,
        )

    def _simple_rife(fa_u8: np.ndarray, fc_u8: np.ndarray, t_val: float) -> np.ndarray:
        return _detailed_rife(fa_u8, fc_u8, t_val).pred_u8

    def _peak_vram_mib() -> float:
        if device.type == "cuda":
            return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        return 0.0

    meta: Dict[str, Any] = {
        "backend": "rife426",
        "ckpt_path": str(resolved_ckpt),
        "scale_list": list(scale_list),
    }
    return _simple_rife, _detailed_rife, str(device), _peak_vram_mib, meta


def render_video_file(
    input_path: Path,
    output_path: Path,
    config: Optional[PipelineConfig] = None,
    interpolator: Optional[InterpolatorFn] = None,
    detector: Optional[HardCutDetector] = None,
    ckpt_path: Optional[Path] = None,
    scale: float = 1.0,
    device_str: str = "auto",
    telemetry_path: Optional[Path] = None,
    ffmpeg_exe: Optional[str] = None,
    ffprobe_exe: Optional[str] = None,
    max_frames: int = 0,
    probe_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    decode_fn: Optional[Callable[[Path, Mapping[str, Any], int], np.ndarray]] = None,
    encode_fn: Optional[Callable[[np.ndarray, Path, float, int, Optional[Path]], None]] = None,
    detailed_interpolator: Optional[_l2_guards.DetailedInterpolatorFn] = None,
) -> Dict[str, Any]:
    """End-to-end video file render wrapper with BT.709 decode, P0/L2 pipeline, and JSON telemetry."""
    cfg = config or PipelineConfig()
    cfg.validate()

    t_path = telemetry_path if telemetry_path is not None else output_path.with_suffix(output_path.suffix + ".telemetry.json")
    out_res = validate_output_path(output_path, input_path=input_path, overwrite=cfg.overwrite)
    t_res = validate_output_path(t_path, input_path=input_path, overwrite=cfg.overwrite)
    if os.path.normcase(str(out_res)) == os.path.normcase(str(t_res)):
        raise ValueError(f"Refusing to write telemetry JSON to the same path as output video: {t_res}")

    if probe_fn is not None:
        info = probe_fn(input_path)
    else:
        fp_exe = ffprobe_exe or resolve_ffprobe_exe()
        info = probe_video_info(input_path, ffprobe_exe=fp_exe)

    if decode_fn is not None:
        src_frames: Iterable[np.ndarray] = decode_fn(input_path, info, max_frames)
    else:
        ff_exe = ffmpeg_exe or resolve_ffmpeg_exe()
        src_frames = iter_bt709_video_frames(input_path, info, ffmpeg_exe=ff_exe, max_frames=max_frames)

    b_meta: Optional[Dict[str, Any]] = None
    if interpolator is None:
        interp_fn, det_interp_fn, dev_name, peak_fn, b_meta = load_backend_interpolator(
            backend=cfg.backend,
            ckpt_path=ckpt_path,
            scale=scale,
            device_str=device_str,
            use_ema=cfg.use_ema,
        )
    else:
        interp_fn, det_interp_fn, dev_name, peak_fn = interpolator, detailed_interpolator, "mock_cpu", (lambda: 0.0)

    # Audio passthrough only when CFR, playback speed is unchanged (slow_fps is None), and full clip decoded (#491)
    vfr_detected = bool(info.get("vfr_detected", False))
    audio_src = (
        input_path
        if (info.get("has_audio", False) and (not vfr_detected) and cfg.slow_fps is None and max_frames == 0)
        else None
    )
    fps_out = compute_output_fps(float(info["fps"]), int(cfg.multiplier), cfg.slow_fps)

    if encode_fn is not None:
        out_arr, telemetry = render_frame_sequence(
            src_frames,
            interpolator=interp_fn,
            input_fps=float(info["fps"]),
            config=cfg,
            detector=detector,
            device_name=dev_name,
            peak_vram_fn=peak_fn,
            detailed_interpolator=det_interp_fn,
            backend_meta=b_meta,
        )
        encode_fn(out_arr, output_path, float(telemetry["output_fps"]), int(cfg.crf), audio_src)
    else:
        ff_exe = ffmpeg_exe or resolve_ffmpeg_exe()
        w, h = int(info["width"]), int(info["height"])
        with StreamingVideoEncoder(
            out_path=output_path,
            width=w,
            height=h,
            fps_out=fps_out,
            crf=int(cfg.crf),
            ffmpeg_exe=ff_exe,
            audio_src=audio_src,
            overwrite=cfg.overwrite,
        ) as enc:
            telemetry = stream_render_frame_sequence(
                src_frames,
                interpolator=interp_fn,
                frame_sink=enc.write_frame,
                input_fps=float(info["fps"]),
                config=cfg,
                detector=detector,
                device_name=dev_name,
                peak_vram_fn=peak_fn,
                detailed_interpolator=det_interp_fn,
                backend_meta=b_meta,
            )

    telemetry["input_path"] = str(input_path)
    telemetry["output_path"] = str(output_path)
    telemetry["audio_passthrough"] = bool(audio_src is not None)
    telemetry["vfr_detected"] = bool(vfr_detected)
    if vfr_detected:
        telemetry["vfr_warning"] = (
            "Variable frame rate (VFR) detected via avg_frame_rate vs r_frame_rate divergence; "
            "audio passthrough (-c:a copy) disabled to prevent A/V desync."
        )

    _atomic_write_text(t_path, json.dumps(telemetry, indent=2), encoding="utf-8")
    telemetry["telemetry_path"] = str(t_path)
    return telemetry


# --------------------------------------------------------------------------- eval-cuts subcommand

def _load_rgb_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _normalize_cut_label(raw: str) -> str:
    s = str(raw).strip().lower()
    if s in ("hard_cut", "cut", "scene_cut", "1", "true"):
        return "hard_cut"
    if s in ("flash", "explosion", "in_shot_flash", "flash_explosion", "local_explosion", "global_flash"):
        return "flash"
    if s in ("normal", "continuous", "motion", "fast_pan", "pan", "camera_pan", "smear", "motion_smear", "0", "false"):
        return "normal"
    if s in ("unlabeled", "unlabeled_junction", "unknown"):
        return "unlabeled"
    raise ValueError(
        f"Unsupported eval-cuts label: {raw!r} "
        "(expected hard_cut/cut | flash/explosion | normal/fast_pan/smear | unlabeled)"
    )


def _summarize_cut_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n_cut = n_flash = n_normal = n_unlabeled = 0
    cut_tp = cut_fn = flash_fp = flash_tn = normal_fp = normal_tn = unlabeled_flagged = 0
    for r in rows:
        lbl = str(r["label"])
        hc = bool(r["is_hard_cut"])
        if lbl == "hard_cut":
            n_cut += 1
            if hc:
                cut_tp += 1
            else:
                cut_fn += 1
        elif lbl == "flash":
            n_flash += 1
            if hc:
                flash_fp += 1
            else:
                flash_tn += 1
        elif lbl == "normal":
            n_normal += 1
            if hc:
                normal_fp += 1
            else:
                normal_tn += 1
        else:
            n_unlabeled += 1
            if hc:
                unlabeled_flagged += 1
    total_fp = flash_fp + normal_fp
    cut_recall = (float(cut_tp) / float(n_cut)) if n_cut > 0 else None
    flash_fpr = (float(flash_fp) / float(n_flash)) if n_flash > 0 else None
    normal_fpr = (float(normal_fp) / float(n_normal)) if n_normal > 0 else None
    precision = (float(cut_tp) / float(cut_tp + total_fp)) if (cut_tp + total_fp) > 0 else None
    if precision is not None and cut_recall is not None and (precision + cut_recall) > 0.0:
        f1 = 2.0 * precision * cut_recall / (precision + cut_recall)
    else:
        f1 = 0.0 if (n_cut > 0) else None
    return {
        "total_pairs": len(rows),
        "n_hard_cut": n_cut,
        "n_flash": n_flash,
        "n_normal": n_normal,
        "n_unlabeled": n_unlabeled,
        "unlabeled_flagged_cut": unlabeled_flagged,
        "cut_tp": cut_tp,
        "cut_fn": cut_fn,
        "cut_recall": round(cut_recall, 6) if cut_recall is not None else None,
        "flash_fp": flash_fp,
        "flash_tn": flash_tn,
        "flash_false_positive_rate": round(flash_fpr, 6) if flash_fpr is not None else None,
        "normal_fp": normal_fp,
        "normal_tn": normal_tn,
        "normal_false_positive_rate": round(normal_fpr, 6) if normal_fpr is not None else None,
        "overall_precision": round(precision, 6) if precision is not None else None,
        "overall_f1": round(f1, 6) if f1 is not None else None,
    }


def evaluate_cut_pairs(
    labeled_pairs: Sequence[Mapping[str, Any]],
    detector: Optional[HardCutDetector] = None,
    *,
    strict_series_disjoint: bool = False,
    strict_sterile: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate `HardCutDetector` on an in-memory sequence of labeled pairs.
    Each item must have `label` ('hard_cut'/'cut'|'flash'|'explosion'|'fast_pan'|'smear'|'normal'|'unlabeled')
    and either:
      - `frame0`, `frame1` (uint8 RGB numpy arrays), OR
      - `frame0_path`, `frame1_path` (filesystem paths to images).
    Optional `prev_frame`/`next_frame` (or `*_path`), `split`, `category`, and `series` are preserved
    and aggregated in `by_split`, `by_category`, and `multicat_summary`.
    """
    series_audit = _l2_guards.assert_sterile_cut_calib_pairs(
        labeled_pairs,
        require_series_disjoint=bool(strict_series_disjoint),
        strict_sterile=bool(strict_sterile),
    )
    det = detector or HardCutDetector()
    per_pair: List[Dict[str, Any]] = []

    for idx, item in enumerate(labeled_pairs):
        pair_id = str(item.get("pair_id", f"pair_{idx:04d}"))
        raw_lbl = str(item["label"])
        label = _normalize_cut_label(raw_lbl)
        raw_cat = str(item.get("category", "") or "").strip()
        mc_cat = _l2_guards.normalize_multicat_category(raw_cat or None, raw_lbl)
        if "frame0" in item and "frame1" in item:
            f0 = np.asarray(item["frame0"], dtype=np.uint8)
            f1 = np.asarray(item["frame1"], dtype=np.uint8)
        else:
            f0 = _load_rgb_image(Path(item["frame0_path"]))
            f1 = _load_rgb_image(Path(item["frame1_path"]))

        prev_f: Optional[np.ndarray] = None
        if "prev_frame" in item and item["prev_frame"] is not None:
            prev_f = np.asarray(item["prev_frame"], dtype=np.uint8)
        elif item.get("prev_frame_path"):
            prev_f = _load_rgb_image(Path(item["prev_frame_path"]))

        next_f: Optional[np.ndarray] = None
        if "next_frame" in item and item["next_frame"] is not None:
            next_f = np.asarray(item["next_frame"], dtype=np.uint8)
        elif item.get("next_frame_path"):
            next_f = _load_rgb_image(Path(item["next_frame_path"]))

        dec = det.evaluate_pair(f0, f1, prev_frame_u8=prev_f, next_frame_u8=next_f)
        row: Dict[str, Any] = {
            "pair_id": pair_id,
            "label": label,
            "split": str(item.get("split", "unspecified") or "unspecified"),
            "category": str(raw_cat or label),
            "multicat_category": mc_cat,
            "series": str(item.get("series", "") or ""),
            "has_context": bool(prev_f is not None or next_f is not None),
            **asdict(dec),
        }
        per_pair.append(row)

    summary = _summarize_cut_rows(per_pair)
    by_split: Dict[str, Dict[str, Any]] = {}
    for sp in sorted({r["split"] for r in per_pair}):
        by_split[sp] = _summarize_cut_rows([r for r in per_pair if r["split"] == sp])
    by_category: Dict[str, Dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in per_pair}):
        by_category[cat] = _summarize_cut_rows([r for r in per_pair if r["category"] == cat])
    multicat_summary = _l2_guards.summarize_multicat_cut_rows(per_pair)

    return {
        **summary,
        "by_split": by_split,
        "by_category": by_category,
        "multicat_summary": multicat_summary,
        "series_audit": series_audit,
        "detector_config": asdict(det.config),
        "per_pair": per_pair,
    }


def calibrate_cut_pairs(
    labeled_pairs: Sequence[Mapping[str, Any]],
    *,
    strict_sterile: bool = True,
    base_config: Optional[HardCutDetectorConfig] = None,
    candidate_configs: Optional[Sequence[Tuple[str, HardCutDetectorConfig]]] = None,
) -> Dict[str, Any]:
    """Kalibrasi ambang multi-kategori `HardCutDetector` pada split `calib` lalu uji 1x pada split `test`/`eval` seri terpisah."""
    return _l2_guards.calibrate_and_eval_multicat_cuts(
        labeled_pairs,
        evaluate_fn=lambda ps, det: evaluate_cut_pairs(ps, detector=det),
        detector_factory=lambda cfg: HardCutDetector(cfg),
        base_config=base_config or HardCutDetectorConfig(),
        candidate_configs=candidate_configs,
        strict_sterile=bool(strict_sterile),
    )


def run_ab_stutter_benchmark(
    frames_u8: Iterable[np.ndarray],
    interpolator: InterpolatorFn,
    *,
    input_fps: float = 24.0,
    multiplier: int = 2,
    detector: Optional[HardCutDetector] = None,
    detailed_interpolator: Optional[_l2_guards.DetailedInterpolatorFn] = None,
    confidence_config: Optional[_l2_guards.ConfidenceFallbackConfig] = None,
    held_frame_pool8_mae_thr: float = 0.008,
    max_acceptable_streak: int = 2,
    max_acceptable_held_pct: float = 15.0,
) -> Dict[str, Any]:
    """Jalankan uji A/B/C stutter (`no_guard` vs `cut_and_held` vs `full_l2_confidence`) pada urutan frame yang sama."""
    return _l2_guards.compare_ab_stutter(
        frames_u8,
        interpolator,
        render_fn=render_frame_sequence,
        config_factory=PipelineConfig,
        input_fps=float(input_fps),
        multiplier=int(multiplier),
        detector=detector,
        detailed_interpolator=detailed_interpolator,
        confidence_config=confidence_config,
        held_frame_pool8_mae_thr=float(held_frame_pool8_mae_thr),
        max_acceptable_streak=int(max_acceptable_streak),
        max_acceptable_held_pct=float(max_acceptable_held_pct),
    )


def load_cut_eval_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load labeled cut evaluation manifest from JSON (list or {'pairs': [...]}) or CSV."""
    p = Path(manifest_path)
    base_dir = p.parent
    if p.suffix.lower() == ".json":
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
        rows = doc["pairs"] if isinstance(doc, dict) and "pairs" in doc else doc
        if not isinstance(rows, list):
            raise ValueError(f"Expected list of pairs in {p}")
    elif p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported manifest extension: {p.suffix} (use .json or .csv)")

    resolved: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows):
        p0 = Path(r["frame0_path"])
        p1 = Path(r["frame1_path"])
        if not p0.is_absolute():
            p0 = (base_dir / p0).resolve()
        if not p1.is_absolute():
            p1 = (base_dir / p1).resolve()
        entry: Dict[str, Any] = {
            "pair_id": str(r.get("pair_id", f"pair_{idx:04d}")),
            "frame0_path": str(p0),
            "frame1_path": str(p1),
            "label": str(r["label"]),
        }
        for meta_key in ("split", "category", "series"):
            raw_meta = r.get(meta_key)
            if raw_meta is not None and str(raw_meta).strip():
                entry[meta_key] = str(raw_meta).strip()
        for opt_key in ("prev_frame_path", "next_frame_path"):
            raw_opt = r.get(opt_key)
            if raw_opt is not None and str(raw_opt).strip():
                po = Path(str(raw_opt).strip())
                if not po.is_absolute():
                    po = (base_dir / po).resolve()
                entry[opt_key] = str(po)
        resolved.append(entry)
    return resolved


# --------------------------------------------------------------------------- CLI Argument Parser

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rife_anime_pipeline_p0",
        description="P0 / M-Pipe + WF #30 L2 Guards: Unified Anime 2D RIFE/AnimeV3 Inference Pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: render
    p_ren = sub.add_parser("render", help="Render an interpolated video with P0/L2 guards and JSON telemetry.")
    p_ren.add_argument("--input", type=Path, required=True, help="Input video path.")
    p_ren.add_argument("--output", type=Path, required=True, help="Output video path.")
    p_ren.add_argument(
        "--backend",
        type=str,
        choices=SUPPORTED_BACKENDS,
        default="rife426",
        help="Model backend: 'rife426' (default, IFNet_HDv3) or 'anime_v3' (IFNet_AnimeV3 0-GT).",
    )
    p_ren.add_argument(
        "--no-ema",
        action="store_true",
        default=False,
        help="For anime_v3 backend: load raw state_dict instead of ema_state_dict.",
    )
    p_ren.add_argument("--multiplier", type=int, choices=SUPPORTED_MULTIPLIERS, default=2, help="Interpolation factor (2x/3x/4x).")
    p_ren.add_argument("--slow-fps", type=float, default=None, help="Optional slow-motion output FPS (overrides input_fps * multiplier).")
    p_ren.add_argument(
        "--hard-cut-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable multi-signal hard-cut protection (default: True).",
    )
    p_ren.add_argument(
        "--enable-held-frame-guard",
        action="store_true",
        default=False,
        help="Opt-in: copy exact held frame when _pool8_mae_01(A, C) <= threshold without altering animator cadence (default: False).",
    )
    p_ren.add_argument(
        "--held-frame-pool8-mae-thr",
        type=float,
        default=0.008,
        help="8x8 pooled MAE threshold for held-frame exact copy (default: 0.008).",
    )
    p_ren.add_argument(
        "--enable-on-twos-dedup",
        action="store_true",
        default=False,
        help="Opt-in: deduplicate on-2s/on-3s held spans and interpolate across unique keyframes (default: False).",
    )
    p_ren.add_argument(
        "--enable-flash-fallback",
        action="store_true",
        default=False,
        help="Opt-in: hold nearest frame on detected in-shot flash/explosion (default: False).",
    )
    p_ren.add_argument(
        "--enable-smear-fallback",
        action="store_true",
        default=False,
        help="Opt-in: hold nearest frame on detected motion-smear frames (default: False).",
    )
    p_ren.add_argument(
        "--enable-confidence-fallback",
        action="store_true",
        default=False,
        help="Opt-in: training-free frame-level confidence fallback using |pred - unflip(pred_flip)| + warp residual |w0 - w1| (default: False).",
    )
    p_ren.add_argument("--conf-flip-mae-thr", type=float, default=0.045, help="Confidence fallback hflip MAE threshold.")
    p_ren.add_argument("--conf-flip-p95-thr", type=float, default=0.160, help="Confidence fallback hflip P95 threshold.")
    p_ren.add_argument("--conf-warp-res-mae-thr", type=float, default=0.090, help="Confidence fallback warp residual |w0-w1| MAE threshold.")
    p_ren.add_argument("--conf-combined-risk-thr", type=float, default=0.055, help="Confidence fallback combined risk score threshold.")
    p_ren.add_argument("--conf-flip-weight", type=float, default=0.65, help="Weight of hflip inconsistency in combined confidence risk.")
    p_ren.add_argument("--conf-warp-weight", type=float, default=0.35, help="Weight of warp residual in combined confidence risk.")
    p_ren.add_argument("--on-twos-pool8-mae-thr", type=float, default=0.008, help="8x8 pooled MAE threshold for on-twos detection.")
    p_ren.add_argument("--ckpt", type=Path, default=None, help="Path to checkpoint (flownet.pkl for rife426, .pt for anime_v3).")
    p_ren.add_argument("--scale", type=float, default=1.0, help="RIFE pyramid scale (1.0 or 0.5).")
    p_ren.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"), help="Inference device.")
    p_ren.add_argument("--crf", type=int, default=14, help="H.264 CRF quality (default: 14).")
    p_ren.add_argument("--max-frames", type=int, default=0, help="Optional cap on input frames (0 = all).")
    p_ren.add_argument("--telemetry-json", type=Path, default=None, help="Output telemetry JSON path.")
    p_ren.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Allow overwriting existing output/telemetry files (still blocks input & frozen dirs).",
    )

    # Subcommand 2: eval-cuts
    p_ev = sub.add_parser("eval-cuts", help="Evaluate or calibrate HardCutDetector across cut/flash/fast_pan/explosion/smear.")
    p_ev.add_argument("--manifest", type=Path, required=True, help="Labeled pairs manifest (.json or .csv).")
    p_ev.add_argument("--out-json", type=Path, default=None, help="Optional path to write evaluation/calibration report JSON.")
    p_ev.add_argument(
        "--calibrate",
        action="store_true",
        default=False,
        help="Calibrate on split='calib' and evaluate once on disjoint-series split='test'/'eval'.",
    )
    p_ev.add_argument(
        "--strict-series-disjoint",
        action="store_true",
        default=False,
        help="Fail-closed if any series overlaps between calib and test/eval splits.",
    )
    p_ev.add_argument(
        "--strict-sterile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail-closed if manifest touches hold24, FATE/GOHS/VIVY, AKUDAMA/KATSUGEKI, Val v3, or Test (default: True).",
    )
    p_ev.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Allow overwriting existing --out-json file (still blocks manifest & frozen dirs).",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "render":
        cfg = PipelineConfig(
            multiplier=int(args.multiplier),
            slow_fps=args.slow_fps,
            hard_cut_guard=bool(args.hard_cut_guard),
            enable_held_frame_guard=bool(args.enable_held_frame_guard),
            held_frame_pool8_mae_thr=float(args.held_frame_pool8_mae_thr),
            enable_on_twos_dedup=bool(args.enable_on_twos_dedup),
            enable_flash_fallback=bool(args.enable_flash_fallback),
            enable_smear_fallback=bool(args.enable_smear_fallback),
            enable_confidence_fallback=bool(args.enable_confidence_fallback),
            conf_flip_mae_thr=float(args.conf_flip_mae_thr),
            conf_flip_p95_thr=float(args.conf_flip_p95_thr),
            conf_warp_res_mae_thr=float(args.conf_warp_res_mae_thr),
            conf_combined_risk_thr=float(args.conf_combined_risk_thr),
            conf_flip_weight=float(args.conf_flip_weight),
            conf_warp_weight=float(args.conf_warp_weight),
            on_twos_pool8_mae_thr=float(args.on_twos_pool8_mae_thr),
            crf=int(args.crf),
            overwrite=bool(args.overwrite),
            backend=str(args.backend),
            use_ema=(not bool(args.no_ema)),
        )
        telemetry = render_video_file(
            input_path=args.input,
            output_path=args.output,
            config=cfg,
            ckpt_path=args.ckpt,
            scale=float(args.scale),
            device_str=str(args.device),
            telemetry_path=args.telemetry_json,
            max_frames=int(args.max_frames),
        )
        print(json.dumps(telemetry, indent=2))
        return 0

    if args.command == "eval-cuts":
        if args.out_json is not None:
            validate_output_path(args.out_json, input_path=args.manifest, overwrite=bool(args.overwrite))
        pairs = load_cut_eval_manifest(args.manifest)
        if bool(args.calibrate):
            report = calibrate_cut_pairs(pairs, strict_sterile=True)
            if args.out_json is not None:
                _atomic_write_text(args.out_json, json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in report.items() if k != "test_per_pair"}, indent=2))
            return 0
        report = evaluate_cut_pairs(
            pairs,
            strict_series_disjoint=bool(args.strict_series_disjoint),
            strict_sterile=bool(args.strict_sterile),
        )
        if args.out_json is not None:
            _atomic_write_text(args.out_json, json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "per_pair"}, indent=2))
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
