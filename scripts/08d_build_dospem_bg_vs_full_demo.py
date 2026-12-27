r"""
Stage 08d — Demo Presentasi Dosen Pembimbing: Full-Frame VFI vs Background-Removed
Two-Stage Recomposition (Triangulated Matte + Naive Hold BG vs Inpaint BG).

Menggunakan API dari `scripts/vfi_v2/character_bg_roi.py` dan konvensi decode/encode
BT.709 dari `scripts/08b_build_all_methods_video_showcase.py`.

Output (default: `08_VISUAL_COMPARISON/DOSPEM_DEMO_KARAKTER_VS_BACKGROUND/`):
  * `09_GRID_2x2_PRESENTASI_DOSEN.mp4`   : Grid 2x2 berlabel 1920x1080 @ 48 fps
                                           (gabungan seluruh klip & model).
  * `per_clip/<clip>/<model>/`           : Video 48 fps per kondisi + grid per klip.
  * `proof_panels/*.png`                 : Panel bukti rekonstruksi frame genap
                                           (B_gt vs Full-Frame vs Naive Hold BG vs Inpaint BG).
  * `metrics_whole_vs_character_roi.csv` : Ringkasan metrik Whole-Frame, Char-ROI,
                                           Motion-ROI, LPIPS, & Mask Temporal Flicker.
  * `metrics_per_triplet.csv`            : Metrik mentah per triplet frame genap.
  * `RINGKASAN_DEMO_UNTUK_DOSEN.md`      : Ringkasan eksekutif kuantitatif & visual.

Catatan:
  * Import modul ini TIDAK mengunduh bobot ONNX/LPIPS dan TIDAK menulis file apa pun.
  * Eksekusi nyata dijalankan langsung oleh pemilik proyek.
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.vfi_v2.blind_ab_packager import _probe_frame_count
from scripts.vfi_v2.character_bg_roi import (
    AnimeCharacterSegmenter,
    ROI_ALPHA_THRESH,
    composite_on_canvas,
    compute_mask_temporal_flicker,
    compute_whole_and_roi_metrics,
    extract_triangulated_matte,
    recomposite_two_stage,
)

DEFAULT_OUT_DIR = ROOT / "08_VISUAL_COMPARISON" / "DOSPEM_DEMO_KARAKTER_VS_BACKGROUND"
DEFAULT_TAU_ROUTE = 130.512
DEFAULT_MAX_FRAMES = 48
DEFAULT_FPS = 48
GRID_W, GRID_H = 1920, 1080
QUAD_W, QUAD_H = GRID_W // 2, GRID_H // 2

CONDITIONS = (
    "full_frame",
    "char_only_black",
    "two_stage_naive_hold_bg",
    "two_stage_inpaint_bg",
)

CONDITION_LABELS = {
    "full_frame": "A. Full-Frame VFI (Baseline)",
    "char_only_black": "B. Karakter Terisolasi (BG Dihapus)",
    "two_stage_naive_hold_bg": "C. Two-Stage Naive Hold BG",
    "two_stage_inpaint_bg": "D. Two-Stage Inpaint BG (Telea)",
}

DEMO_CLIPS: List[Dict[str, Any]] = [
    {
        "clip_key": "FIRE_FORCE_CLIP_1993",
        "anime": "FIRE_FORCE",
        "clip_id": "CLIP_1993",
        "start_frame": 36,
        "peak_mag_px": 386.0,
        "label": "Fire Force CLIP_1993 (386 px HM)",
    },
    {
        "clip_key": "CHAINSAW_MAN_CLIP_0400",
        "anime": "CHAINSAW_MAN",
        "clip_id": "CLIP_0400",
        "start_frame": 0,
        "peak_mag_px": 284.0,
        "label": "Chainsaw Man CLIP_0400 (284 px HM)",
    },
    {
        "clip_key": "TOKYO_GHOUL_CLIP_4613",
        "anime": "TOKYO_GHOUL",
        "clip_id": "CLIP_4613",
        "start_frame": 8,
        "peak_mag_px": 834.0,
        "label": "Tokyo Ghoul CLIP_4613 (834 px Extreme)",
    },
]

SUMMARY_CSV_COLUMNS = [
    "clip_key",
    "anime",
    "clip_id",
    "model_id",
    "condition",
    "n_triplets",
    "whole_psnr_mean",
    "whole_mae_mean",
    "whole_lpips_mean",
    "char_roi_psnr_mean",
    "char_roi_mae_mean",
    "char_roi_lpips_mean",
    "char_roi_frac_mean",
    "motion_roi_psnr_mean",
    "motion_roi_mae_mean",
    "motion_roi_frac_mean",
    "hole_frac_mean",
    "mask_adj_iou_median",
    "mask_adj_iou_min",
    "mask_area_jump_p95_pct",
    "mask_boundary_xor_mean",
]

TRIPLET_CSV_COLUMNS = [
    "clip_key",
    "anime",
    "clip_id",
    "model_id",
    "condition",
    "triplet_idx",
    "frame_a_idx",
    "frame_gt_idx",
    "frame_c_idx",
    "whole_psnr",
    "whole_mae",
    "whole_lpips",
    "char_roi_psnr",
    "char_roi_mae",
    "char_roi_lpips",
    "char_roi_frac",
    "motion_roi_psnr",
    "motion_roi_mae",
    "motion_roi_frac",
    "hole_frac",
]


# ----------------------------------------------------------------------------- helpers: ffmpeg & BT.709 decode

def _resolve_exe(name: str) -> str:
    hit = shutil.which(name)
    if hit:
        return hit
    for cand in (
        Path.home() / "AppData/Local/Microsoft/WinGet/Links" / f"{name}.exe",
        Path(rf"C:\ffmpeg\bin\{name}.exe"),
    ):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(f"Executable not found: {name}")


def _decode_contiguous_bt709_local(
    video_path: Path,
    start_frame: int,
    n_frames: int,
    color_range_tag: str,
    ffmpeg_exe: str,
    width: int = 1920,
    height: int = 1080,
) -> List[np.ndarray]:
    """Decode contiguous RGB24 uint8 frames with explicit BT.709 matrix & range (selaras 08b)."""
    end_idx = int(start_frame) + int(n_frames) - 1
    dec_range = "full" if str(color_range_tag).strip().lower() in ("pc", "full", "jpeg") else "limited"
    vf = (
        f"select='between(n\\,{int(start_frame)}\\,{end_idx})',"
        f"zscale=matrix=709:matrixin=709:rangein={dec_range}:range=full:dither=error_diffusion,"
        "format=yuv444p,scale=in_color_matrix=bt709:in_range=full:out_range=full,format=rgb24"
    )
    cmd = [
        ffmpeg_exe, "-nostdin", "-v", "error", "-threads", "2", "-filter_threads", "2",
        "-i", str(video_path), "-map", "0:v:0", "-vf", vf, "-fps_mode", "passthrough",
        "-frames:v", str(int(n_frames)), "-an", "-sn",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=90)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed ({res.returncode}) for {video_path}: {res.stderr.decode('utf-8', 'replace')}")
    frame_bytes = int(width) * int(height) * 3
    if len(res.stdout) < int(n_frames) * frame_bytes:
        got = len(res.stdout) // frame_bytes
        raise RuntimeError(f"Short decode for {video_path}: expected {n_frames} frames, got {got}")
    arr = np.frombuffer(res.stdout[: int(n_frames) * frame_bytes], dtype=np.uint8)
    arr = arr.reshape((int(n_frames), int(height), int(width), 3))
    return [arr[i].copy() for i in range(int(n_frames))]


def _resolve_clip_source(
    clip_spec: Mapping[str, Any],
    data_root: Path,
) -> Tuple[Path, str]:
    """Resolve (clip_path, color_range_tag) using corpus census CSV (`franchise`, `path`, `clip_id`)."""
    franchise = str(clip_spec.get("franchise") or clip_spec["anime"])
    clip_id = str(clip_spec["clip_id"])
    census_csv = data_root / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv"
    if census_csv.is_file():
        with census_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row_fr = str(row.get("franchise") or "").strip()
                row_cid = str(row.get("clip_id") or "").strip()
                if row_fr == franchise and row_cid == clip_id:
                    rel = str(row.get("path") or "").strip()
                    if rel:
                        p = Path(rel) if Path(rel).is_absolute() else (data_root / rel)
                        if p.is_file():
                            return p, str(row.get("color_range") or "tv")
    for cand in (
        data_root / "02_CLIPS_APPROVED" / "clips" / franchise / f"{clip_id}.mp4",
        data_root / "02_CLIPS_APPROVED" / franchise / f"{clip_id}.mp4",
    ):
        if cand.is_file():
            return cand, "tv"
    raise FileNotFoundError(f"Clip tidak ditemukan untuk {franchise}/{clip_id} di bawah {data_root}")


def _release_memory() -> None:
    """Bebaskan RAM & cache CUDA (jika PyTorch sudah dimuat) tanpa mengimpor torch secara paksa."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def default_encode_mp4(
    frames: Sequence[np.ndarray],
    out_mp4: Path,
    fps: int = DEFAULT_FPS,
    crf: int = 10,
    ffmpeg_exe: Optional[str] = None,
    ffprobe_exe: Optional[str] = None,
) -> int:
    """
    Encode urutan frame uint8 RGB menjadi MP4 dengan streaming per-frame via
    `subprocess.Popen` (menghindari batas buffer pipa CRT Windows untuk blok >500 MB),
    preset `fast`, verifikasi `_probe_frame_count`, dan penulisan atomik `.part.mp4` -> `out_mp4`.
    """
    n_expected = len(frames)
    if n_expected <= 0:
        raise ValueError(f"Tidak ada frame untuk di-encode ke {out_mp4}")

    first = np.ascontiguousarray(frames[0], dtype=np.uint8)
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError(f"Frame harus uint8 [H,W,3], didapat {first.dtype} {first.shape}")
    h, w, _ = first.shape

    ff = ffmpeg_exe or _resolve_exe("ffmpeg")
    fp = ffprobe_exe or _resolve_exe("ffprobe")
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f"{out_mp4.stem}.part.mp4")
    if tmp_mp4.exists():
        tmp_mp4.unlink()

    if int(crf) == 0:
        codec = ["-c:v", "libx264rgb", "-preset", "fast", "-crf", "0", "-pix_fmt", "rgb24"]
    else:
        codec = ["-c:v", "libx264", "-preset", "fast", "-crf", str(int(crf)), "-pix_fmt", "yuv420p"]

    cmd = [
        ff, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(int(fps)), "-i", "pipe:0",
        *codec, "-movflags", "+faststart", str(tmp_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    stderr_chunks: List[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            stderr_chunks.append(proc.stderr.read())
        finally:
            proc.stderr.close()

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    n_written = 0
    write_err: Optional[OSError] = None
    try:
        assert proc.stdin is not None
        for idx, fr in enumerate(frames):
            arr_fr = first if idx == 0 else np.ascontiguousarray(fr, dtype=np.uint8)
            if arr_fr.shape != (h, w, 3):
                raise ValueError(f"Bentuk frame #{idx} untuk {out_mp4.name} tidak konsisten: {arr_fr.shape} != {(h, w, 3)}")
            proc.stdin.write(arr_fr.tobytes())
            n_written += 1
        proc.stdin.flush()
    except OSError as exc:
        write_err = exc
    except Exception:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        proc.kill()
        proc.wait()
        err_thread.join(timeout=5.0)
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        raise
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError as close_exc:
                if write_err is None:
                    write_err = close_exc

    rc = proc.wait()
    err_thread.join(timeout=10.0)
    stderr_txt = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

    if write_err is not None:
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        raise OSError(
            f"Gagal streaming frame {n_written}/{n_expected} ke ffmpeg untuk {out_mp4.name}: "
            f"{write_err} | stderr={stderr_txt[-500:]}"
        ) from write_err

    if rc != 0:
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        raise RuntimeError(f"ffmpeg gagal (rc={rc}) untuk {out_mp4.name}: {stderr_txt[-500:]}")

    got = _probe_frame_count(tmp_mp4, fp)
    if got != n_expected:
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        raise RuntimeError(f"Mismatch jumlah frame di {out_mp4.name}: expected {n_expected}, got {got}")

    tmp_mp4.replace(out_mp4)
    return got


def concat_mp4_files(
    input_mp4s: Sequence[Path],
    out_mp4: Path,
    expected_total_frames: Optional[int] = None,
    ffmpeg_exe: Optional[str] = None,
    ffprobe_exe: Optional[str] = None,
) -> int:
    """
    Gabungkan beberapa berkas MP4 berspesifikasi identik tanpa menumpuk frame di RAM
    memakai `ffmpeg -f concat -safe 0 -i list.txt -c copy` + penulisan atomik `.part.mp4`.
    """
    if not input_mp4s:
        raise ValueError(f"Daftar input_mp4s kosong untuk {out_mp4}")

    ff = ffmpeg_exe or _resolve_exe("ffmpeg")
    fp = ffprobe_exe or _resolve_exe("ffprobe")
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f"{out_mp4.stem}.part.mp4")
    list_txt = out_mp4.with_name(f"{out_mp4.stem}.concat_list.txt")
    if tmp_mp4.exists():
        tmp_mp4.unlink()

    lines: List[str] = []
    for p in input_mp4s:
        rp = Path(p).resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"Input concat MP4 tidak ditemukan: {rp}")
        escaped = rp.as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")

    list_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        cmd = [
            ff, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", str(list_txt),
            "-c", "copy", "-movflags", "+faststart", str(tmp_mp4),
        ]
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=False)
        if res.returncode != 0:
            if tmp_mp4.exists():
                tmp_mp4.unlink()
            stderr_txt = res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg concat gagal (rc={res.returncode}) untuk {out_mp4.name}: {stderr_txt[-500:]}")

        got = _probe_frame_count(tmp_mp4, fp)
        if expected_total_frames is not None and got != int(expected_total_frames):
            if tmp_mp4.exists():
                tmp_mp4.unlink()
            raise RuntimeError(
                f"Mismatch jumlah frame concat di {out_mp4.name}: expected {expected_total_frames}, got {got}"
            )
        tmp_mp4.replace(out_mp4)
        return got
    finally:
        if list_txt.exists():
            list_txt.unlink()


# ----------------------------------------------------------------------------- helpers: model & LPIPS lazy loaders

def _load_module_from_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat modul {mod_name} dari {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_08b_helpers():
    return _load_module_from_path("_vfi_08b_showcase_helpers", ROOT / "scripts" / "08b_build_all_methods_video_showcase.py")


def build_vfi_pair_fn(
    model_id: str,
    device: Any,
    data_root: Path = ROOT,
    tau_route: float = DEFAULT_TAU_ROUTE,
    colab_r3_ckpt: Optional[Path] = None,
) -> Tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], str, List[Any]]:
    """
    Muat model VFI (`rife_pretrained` atau `r3`) persis mengikuti kontrak runtime
    `scripts/08b_build_all_methods_video_showcase.py` (baris 718–790) dan kembalikan:
      (pair_fn(a_u8, c_u8) -> pred_u8, display_name, cleanup_objs).
    """
    import torch
    from model import warplayer

    dev = torch.device(device)
    warplayer.device = dev
    warplayer.backwarp_tenGrid.clear()

    h08b = _load_08b_helpers()
    pre_dir = data_root / "06_CHECKPOINTS" / "pretrained"
    cleanup_objs: List[Any] = []

    def _wrap_tensor_pair_fn(
        tensor_fn: Callable[[Any, Any, float], Any],
    ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        def _u8_pair(a_u8: np.ndarray, c_u8: np.ndarray) -> np.ndarray:
            if warplayer.device != dev:
                warplayer.device = dev
                warplayer.backwarp_tenGrid.clear()
            a_np = np.ascontiguousarray(a_u8, dtype=np.uint8)
            c_np = np.ascontiguousarray(c_u8, dtype=np.uint8)
            with torch.inference_mode():
                ta = torch.from_numpy(a_np.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(dev)
                tc = torch.from_numpy(c_np.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(dev)
                pred = tensor_fn(ta, tc, 0.5)
                out = (pred[0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            return out

        return _u8_pair

    if model_id == "rife_pretrained":
        r3lib = importlib.import_module("scripts.05_train_rife_v2_r3")
        flownet = h08b.load_rife_flownet(pre_dir, dev).eval()
        t_pair_fn = h08b._make_rife_ifnet_pair_fn(flownet, "1.0", float(tau_route), r3lib.rife_coarse_flow_p95)
        cleanup_objs.append(flownet)
        return _wrap_tensor_pair_fn(t_pair_fn), "RIFE Pretrained v4.26 (s1.0)", cleanup_objs

    if model_id == "r3":
        if colab_r3_ckpt is not None:
            cp = Path(colab_r3_ckpt).resolve()
            if not cp.is_file():
                raise FileNotFoundError(f"Colab R3 checkpoint tidak ditemukan: {cp}")
            r3lib = importlib.import_module("scripts.05_train_rife_v2_r3")
            pre_fn = r3lib.load_backbone(pre_dir / "flownet.pkl", dev)
            blob = torch.load(cp, map_location="cpu", weights_only=True)
            sd_raw = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
            tau_c = float(blob.get("tau_route", tau_route)) if isinstance(blob, dict) else float(tau_route)
            ep_tag = f"Ep{int(blob['epoch'])}" if isinstance(blob, dict) and "epoch" in blob else "FullTrain"
            mod = r3lib.RifeRefineO1Wrapper(pre_fn, "adaptive", tau_c, joint_fine=True).to(dev).eval()
            sd = {
                k: v.to(device=dev, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype)
                for k, v in sd_raw.items()
            }
            mod.load_state_dict(sd, strict=True)
            del blob
            cleanup_objs.extend([pre_fn, mod])

            def _t_colab_r3(a: Any, c: Any, t_v: float) -> Any:
                routed = bool(float(r3lib.rife_coarse_flow_p95(mod.flownet, a, c).item()) >= tau_c)
                tt = torch.full((a.shape[0], 1, 1, 1), float(t_v), device=a.device, dtype=a.dtype)
                return mod._run_fixed_scale(a, c, tt, routed).clamp(0.0, 1.0)

            return _wrap_tensor_pair_fn(_t_colab_r3), f"R3 Adaptive Joint RIFE (Colab {ep_tag})", cleanup_objs

        c2_path = data_root / "08_VISUAL_COMPARISON" / "stage_c2_rife_ablation" / "stage_c2_heads_5runs.pt"
        if not c2_path.is_file():
            raise FileNotFoundError(f"Stage C2 R3 checkpoint tidak ditemukan: {c2_path}")
        st_mod = h08b._lazy_stage_imports(data_root)
        pre_fn = h08b.load_rife_flownet(pre_dir, dev).eval()
        b2 = torch.load(c2_path, map_location="cpu", weights_only=False)
        run_key = "R3_adaptive_joint_rife__seed1337"
        if not isinstance(b2, dict) or "runs" not in b2 or run_key not in b2["runs"]:
            raise KeyError(f"Run key {run_key} tidak ditemukan di b2['runs'] pada {c2_path}")
        mod = st_mod["RifeRefineO1Wrapper"](
            pre_fn,
            scale_mode="adaptive",
            tau_route=float(tau_route),
            joint_fine=True,
            flow_div=h08b.O1_FLOW_DIV,
            init_std=h08b.O1_INIT_STD,
        ).to(dev).eval()
        sd = {
            k: v.to(device=dev, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype)
            for k, v in b2["runs"][run_key]["state_dict_fp16"].items()
        }
        mod.load_state_dict(sd, strict=False)
        del b2
        cleanup_objs.extend([pre_fn, mod])

        def _t_c2_r3(a: Any, c: Any, t_v: float) -> Any:
            return mod(a, c, timestep=t_v)

        return _wrap_tensor_pair_fn(_t_c2_r3), "R3 Adaptive Joint RIFE (Stage C2 seed1337)", cleanup_objs

    raise ValueError(f"model_id tidak dikenal: {model_id!r} (pilih 'rife_pretrained' atau 'r3')")


def build_lpips_vgg_fn(device: Any) -> Tuple[Callable[[np.ndarray, np.ndarray], float], List[Any]]:
    """
    Lazy builder untuk LPIPS-VGG (skala 720p_aa jika tinggi >= 720, konsisten dengan
    `scripts/vfi_v2/metrics_and_stats_1080p.py`).
    """
    import lpips
    import torch
    import torch.nn.functional as F

    dev = torch.device(device)
    net = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()

    @torch.no_grad()
    def _lpips_u8(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
        p = torch.from_numpy(np.ascontiguousarray(pred_u8)).to(dev, dtype=torch.float32)
        g = torch.from_numpy(np.ascontiguousarray(gt_u8)).to(dev, dtype=torch.float32)
        p = p.permute(2, 0, 1).unsqueeze(0) / 255.0
        g = g.permute(2, 0, 1).unsqueeze(0) / 255.0
        if p.shape[-2] >= 720 and p.shape[-1] >= 1280:
            p = F.interpolate(p, size=(720, 1280), mode="bilinear", align_corners=False, antialias=True)
            g = F.interpolate(g, size=(720, 1280), mode="bilinear", align_corners=False, antialias=True)
        val = net(p * 2.0 - 1.0, g * 2.0 - 1.0)
        return float(val.mean().item())

    return _lpips_u8, [net]


# ----------------------------------------------------------------------------- core synthesis & evaluation

def synthesize_pair_conditions(
    frame_a_u8: np.ndarray,
    frame_c_u8: np.ndarray,
    alpha_a: np.ndarray,
    alpha_c: np.ndarray,
    pair_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    hole_thresh: float = 0.25,
    inpaint_radius: int = 5,
) -> Dict[str, Any]:
    """
    Jalankan 4 kondisi perbandingan untuk satu pasang frame (A, C):
      1. full_frame             : VFI langsung pada frame penuh.
      2. char_only_black        : VFI pada kanvas hitam & putih -> Smith-Blinn triangulated matte -> komposit hitam.
      3. two_stage_naive_hold_bg: Rekomposisi 2 tahap tanpa inpainting (latar A ditahan).
      4. two_stage_inpaint_bg   : Rekomposisi 2 tahap dengan interpolasi latar (pair_fn) + Telea inpaint lubang.
    """
    pred_full = np.asarray(pair_fn(frame_a_u8, frame_c_u8), dtype=np.uint8)

    a_black = composite_on_canvas(frame_a_u8, alpha_a, canvas_rgb=(0, 0, 0))
    c_black = composite_on_canvas(frame_c_u8, alpha_c, canvas_rgb=(0, 0, 0))
    a_white = composite_on_canvas(frame_a_u8, alpha_a, canvas_rgb=(255, 255, 255))
    c_white = composite_on_canvas(frame_c_u8, alpha_c, canvas_rgb=(255, 255, 255))

    pred_black = np.asarray(pair_fn(a_black, c_black), dtype=np.uint8)
    pred_white = np.asarray(pair_fn(a_white, c_white), dtype=np.uint8)

    fg_rgb, alpha_b = extract_triangulated_matte(pred_black, pred_white)
    char_only_black = composite_on_canvas(fg_rgb, alpha_b, canvas_rgb=(0, 0, 0))

    naive_res = recomposite_two_stage(
        fg_rgb_u8=fg_rgb,
        alpha_b=alpha_b,
        frame_a_u8=frame_a_u8,
        frame_c_u8=frame_c_u8,
        alpha_a=alpha_a,
        alpha_c=alpha_c,
        bg_interp_fn=None,
        mode="naive_hold_bg",
        hole_thresh=hole_thresh,
        inpaint_radius=inpaint_radius,
    )
    inpaint_res = recomposite_two_stage(
        fg_rgb_u8=fg_rgb,
        alpha_b=alpha_b,
        frame_a_u8=frame_a_u8,
        frame_c_u8=frame_c_u8,
        alpha_a=alpha_a,
        alpha_c=alpha_c,
        bg_interp_fn=pair_fn,
        mode="inpaint_bg",
        hole_thresh=hole_thresh,
        inpaint_radius=inpaint_radius,
    )
    return {
        "full_frame": pred_full,
        "char_only_black": char_only_black,
        "two_stage_naive_hold_bg": naive_res["composited_u8"],
        "two_stage_inpaint_bg": inpaint_res["composited_u8"],
        "fg_rgb_u8": fg_rgb,
        "alpha_b": alpha_b,
        "naive_hole_mask_u8": naive_res["hole_mask_u8"],
        "inpaint_hole_mask_u8": inpaint_res["hole_mask_u8"],
        "bg_mid_inpaint_u8": inpaint_res["bg_mid_u8"],
    }


def _compute_char_roi_lpips(
    pred_u8: np.ndarray,
    gt_u8: np.ndarray,
    char_alpha_gt: np.ndarray,
    lpips_fn: Optional[Callable[[np.ndarray, np.ndarray], float]],
    min_roi_px: int = 64,
) -> float:
    """
    Hitung LPIPS terfokus pada wilayah karakter GT: di luar mask GT (alpha <= 0.5),
    piksel prediksi disamakan dengan GT sehingga skor LPIPS hanya mencerminkan
    perbedaan perseptual di ROI karakter.
    """
    if lpips_fn is None:
        return float("nan")
    mask = np.asarray(char_alpha_gt, dtype=np.float32) > ROI_ALPHA_THRESH
    if int(mask.sum()) < int(min_roi_px):
        return float("nan")
    pred_roi = gt_u8.copy()
    pred_roi[mask] = pred_u8[mask]
    return float(lpips_fn(pred_roi, gt_u8))


def evaluate_even_frame_gt(
    frames_u8: Sequence[np.ndarray],
    alphas: Sequence[np.ndarray],
    pair_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lpips_fn: Optional[Callable[[np.ndarray, np.ndarray], float]],
    clip_meta: Mapping[str, Any],
    model_id: str,
    hole_thresh: float = 0.25,
    inpaint_radius: int = 5,
    min_roi_px: int = 64,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Evaluasi rekonstruksi frame genap dengan ground truth eksak:
      input = (frames[2k], frames[2k+2]), GT = frames[2k+1].
    Mengembalikan (triplet_rows, best_proof_sample).
    """
    n = len(frames_u8)
    if n < 3:
        raise ValueError(f"Butuh minimal 3 frame untuk evaluasi GT genap, didapat {n}")

    triplet_rows: List[Dict[str, Any]] = []
    best_sample: Optional[Dict[str, Any]] = None
    best_score = -1.0

    for t_idx, i in enumerate(range(0, n - 2, 2)):
        frame_a, frame_gt, frame_c = frames_u8[i], frames_u8[i + 1], frames_u8[i + 2]
        alpha_a, alpha_gt, alpha_c = alphas[i], alphas[i + 1], alphas[i + 2]

        syn = synthesize_pair_conditions(
            frame_a_u8=frame_a,
            frame_c_u8=frame_c,
            alpha_a=alpha_a,
            alpha_c=alpha_c,
            pair_fn=pair_fn,
            hole_thresh=hole_thresh,
            inpaint_radius=inpaint_radius,
        )

        cond_metrics: Dict[str, Dict[str, float]] = {}
        for cond in CONDITIONS:
            pred = syn[cond]
            m = compute_whole_and_roi_metrics(
                pred_u8=pred,
                gt_u8=frame_gt,
                frame_a_u8=frame_a,
                frame_c_u8=frame_c,
                char_alpha_gt=alpha_gt,
                min_roi_px=min_roi_px,
            )
            char_lp = _compute_char_roi_lpips(pred, frame_gt, alpha_gt, lpips_fn, min_roi_px=min_roi_px)
            if cond == "char_only_black":
                # Kanvas hitam tanpa BG tidak dibandingkan terhadap background berwarna frame_gt;
                # perbandingan apples-to-apples dilakukan melalui Char-ROI PSNR/MAE/LPIPS.
                whole_psnr = float("nan")
                whole_mae = float("nan")
                whole_lp = float("nan")
                motion_roi_psnr = float("nan")
                motion_roi_mae = float("nan")
            else:
                whole_psnr = m["whole_psnr"]
                whole_mae = m["whole_mae"]
                whole_lp = float(lpips_fn(pred, frame_gt)) if lpips_fn is not None else float("nan")
                motion_roi_psnr = m["motion_roi_psnr"]
                motion_roi_mae = m["motion_roi_mae"]

            if cond == "two_stage_naive_hold_bg":
                hole_frac = float((syn["naive_hole_mask_u8"] > 0).mean())
            elif cond == "two_stage_inpaint_bg":
                hole_frac = float((syn["inpaint_hole_mask_u8"] > 0).mean())
            else:
                hole_frac = 0.0

            row = {
                "clip_key": str(clip_meta["clip_key"]),
                "anime": str(clip_meta["anime"]),
                "clip_id": str(clip_meta["clip_id"]),
                "model_id": str(model_id),
                "condition": cond,
                "triplet_idx": int(t_idx),
                "frame_a_idx": int(i),
                "frame_gt_idx": int(i + 1),
                "frame_c_idx": int(i + 2),
                "whole_psnr": whole_psnr,
                "whole_mae": whole_mae,
                "whole_lpips": whole_lp,
                "char_roi_psnr": m["char_roi_psnr"],
                "char_roi_mae": m["char_roi_mae"],
                "char_roi_lpips": char_lp,
                "char_roi_frac": m["char_roi_frac"],
                "motion_roi_psnr": motion_roi_psnr,
                "motion_roi_mae": motion_roi_mae,
                "motion_roi_frac": m["motion_roi_frac"],
                "hole_frac": hole_frac,
            }
            triplet_rows.append(row)
            cond_metrics[cond] = row

        # Pilih sampel bukti paling informatif: karakter cukup besar & ada gerakan/perbedaan jelas
        c_frac = cond_metrics["full_frame"]["char_roi_frac"]
        m_frac = cond_metrics["full_frame"]["motion_roi_frac"]
        mae_gap = abs(
            cond_metrics["two_stage_inpaint_bg"]["whole_mae"] - cond_metrics["full_frame"]["whole_mae"]
        )
        score = (0.0 if math.isnan(c_frac) else c_frac) * 10.0 + (0.0 if math.isnan(m_frac) else m_frac) * 10.0 + mae_gap
        if best_sample is None or score > best_score:
            best_score = score
            best_sample = {
                "triplet_idx": int(t_idx),
                "frame_a_idx": int(i),
                "frame_gt_idx": int(i + 1),
                "frame_c_idx": int(i + 2),
                "frame_gt": frame_gt,
                "alpha_gt": alpha_gt,
                "full_frame": syn["full_frame"],
                "char_only_black": syn["char_only_black"],
                "two_stage_naive_hold_bg": syn["two_stage_naive_hold_bg"],
                "two_stage_inpaint_bg": syn["two_stage_inpaint_bg"],
                "inpaint_hole_mask_u8": syn["inpaint_hole_mask_u8"],
                "metrics": cond_metrics,
            }

    assert best_sample is not None
    return triplet_rows, best_sample


def _nanmean_finite(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def aggregate_summary_rows(
    triplet_rows: Sequence[Mapping[str, Any]],
    flicker_stats: Mapping[str, float],
) -> List[Dict[str, Any]]:
    """Agregasi metrik per-triplet menjadi 1 baris ringkasan per (clip_key, model_id, condition)."""
    grouped: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for r in triplet_rows:
        key = (str(r["clip_key"]), str(r["model_id"]), str(r["condition"]))
        grouped.setdefault(key, []).append(r)

    summary: List[Dict[str, Any]] = []
    for (clip_key, model_id, cond), rows in grouped.items():
        first = rows[0]
        summary.append(
            {
                "clip_key": clip_key,
                "anime": str(first["anime"]),
                "clip_id": str(first["clip_id"]),
                "model_id": model_id,
                "condition": cond,
                "n_triplets": len(rows),
                "whole_psnr_mean": _nanmean_finite([r["whole_psnr"] for r in rows]),
                "whole_mae_mean": _nanmean_finite([r["whole_mae"] for r in rows]),
                "whole_lpips_mean": _nanmean_finite([r["whole_lpips"] for r in rows]),
                "char_roi_psnr_mean": _nanmean_finite([r["char_roi_psnr"] for r in rows]),
                "char_roi_mae_mean": _nanmean_finite([r["char_roi_mae"] for r in rows]),
                "char_roi_lpips_mean": _nanmean_finite([r["char_roi_lpips"] for r in rows]),
                "char_roi_frac_mean": _nanmean_finite([r["char_roi_frac"] for r in rows]),
                "motion_roi_psnr_mean": _nanmean_finite([r["motion_roi_psnr"] for r in rows]),
                "motion_roi_mae_mean": _nanmean_finite([r["motion_roi_mae"] for r in rows]),
                "motion_roi_frac_mean": _nanmean_finite([r["motion_roi_frac"] for r in rows]),
                "hole_frac_mean": _nanmean_finite([r["hole_frac"] for r in rows]),
                "mask_adj_iou_median": float(flicker_stats["adj_iou_median"]),
                "mask_adj_iou_min": float(flicker_stats["adj_iou_min"]),
                "mask_area_jump_p95_pct": float(flicker_stats["area_jump_p95_pct"]),
                "mask_boundary_xor_mean": float(flicker_stats["boundary_xor_mean"]),
            }
        )
    return summary


# ----------------------------------------------------------------------------- visualization: 2x2 grid & proof panel

def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_banner(img_u8: np.ndarray, text: str, bar_h: int = 34, font_size: int = 18) -> np.ndarray:
    """Gambar pita judul gelap semi-transparan di bagian atas gambar RGB uint8."""
    out = img_u8.copy()
    bh = min(int(bar_h), out.shape[0])
    out[:bh] = (out[:bh].astype(np.float32) * 0.30).astype(np.uint8)
    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    font = _load_font(font_size)
    draw.text((10, max(2, (bh - font_size) // 2 - 1)), text, fill=(255, 255, 255), font=font)
    return np.asarray(pil, dtype=np.uint8)


def build_grid_2x2_frame(
    tl_u8: np.ndarray,
    tr_u8: np.ndarray,
    bl_u8: np.ndarray,
    br_u8: np.ndarray,
    titles: Tuple[str, str, str, str],
    header_tag: str = "",
    out_w: int = GRID_W,
    out_h: int = GRID_H,
) -> np.ndarray:
    """Susun 4 frame RGB menjadi grid 2x2 berlabel tepat ukuran (out_h, out_w, 3)."""
    qw, qh = out_w // 2, out_h // 2
    quads = []
    for img, title in zip((tl_u8, tr_u8, bl_u8, br_u8), titles):
        resized = cv2.resize(img, (qw, qh), interpolation=cv2.INTER_AREA)
        banner_txt = f"{title}  |  {header_tag}" if header_tag else title
        quads.append(_draw_banner(resized, banner_txt, bar_h=max(26, qh // 16), font_size=max(13, qh // 30)))

    top = np.concatenate([quads[0], quads[1]], axis=1)
    bot = np.concatenate([quads[2], quads[3]], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    # Garis pemisah tipis agar kuadran mudah dibaca saat presentasi
    grid[qh - 1 : qh + 1, :, :] = 230
    grid[:, qw - 1 : qw + 1, :] = 230
    return grid


def _fmt_metric(v: float, nd: int = 2) -> str:
    if v is None or not math.isfinite(float(v)):
        return "NaN"
    return f"{float(v):.{nd}f}"


def save_gt_proof_panel(
    sample: Mapping[str, Any],
    clip_label: str,
    model_display: str,
    out_png: Path,
    tile_w: int = 640,
    tile_h: int = 360,
) -> Path:
    """
    Simpan panel bukti rekonstruksi frame genap 2x3:
      [1] Ground Truth (B_gt)        [2] Full-Frame VFI              [3] Two-Stage Naive Hold BG
      [4] Two-Stage Inpaint BG       [5] Alpha GT (hijau) + Hole (merah)   [6] |InpaintBG - FullFrame| x4
    """
    gt = sample["frame_gt"]
    alpha_gt = sample["alpha_gt"]
    hole_u8 = sample["inpaint_hole_mask_u8"]
    m = sample["metrics"]

    # Tile 5: overlay alpha GT (hijau) dan hole mask (merah) di atas GT redup
    overlay = (gt.astype(np.float32) * 0.45).astype(np.uint8)
    char_m = alpha_gt > ROI_ALPHA_THRESH
    hole_m = hole_u8 > 0
    overlay[char_m, 1] = np.clip(overlay[char_m, 1].astype(np.int32) + 120, 0, 255).astype(np.uint8)
    overlay[hole_m, 0] = np.clip(overlay[hole_m, 0].astype(np.int32) + 140, 0, 255).astype(np.uint8)

    # Tile 6: peta selisih absolut |InpaintBG - FullFrame| diperkuat 4x (heatmap TURBO)
    diff = np.abs(
        sample["two_stage_inpaint_bg"].astype(np.float32) - sample["full_frame"].astype(np.float32)
    ).mean(axis=-1)
    diff_u8 = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
    diff_bgr = cv2.applyColorMap(diff_u8, cv2.COLORMAP_TURBO)
    diff_rgb = cv2.cvtColor(diff_bgr, cv2.COLOR_BGR2RGB)

    tiles_spec = [
        (gt, f"1. GT Frame #{sample['frame_gt_idx']} | {clip_label}"),
        (
            sample["full_frame"],
            f"2. Full-Frame | PSNR {_fmt_metric(m['full_frame']['whole_psnr'])} | Char {_fmt_metric(m['full_frame']['char_roi_psnr'])} | LPIPS {_fmt_metric(m['full_frame']['whole_lpips'], 3)}",
        ),
        (
            sample["two_stage_naive_hold_bg"],
            f"3. Naive Hold BG | PSNR {_fmt_metric(m['two_stage_naive_hold_bg']['whole_psnr'])} | Char {_fmt_metric(m['two_stage_naive_hold_bg']['char_roi_psnr'])} | LPIPS {_fmt_metric(m['two_stage_naive_hold_bg']['whole_lpips'], 3)}",
        ),
        (
            sample["two_stage_inpaint_bg"],
            f"4. Inpaint BG | PSNR {_fmt_metric(m['two_stage_inpaint_bg']['whole_psnr'])} | Char {_fmt_metric(m['two_stage_inpaint_bg']['char_roi_psnr'])} | LPIPS {_fmt_metric(m['two_stage_inpaint_bg']['whole_lpips'], 3)}",
        ),
        (
            overlay,
            f"5. Mask Karakter (Hijau) & Hole (Merah: {_fmt_metric(m['two_stage_inpaint_bg']['hole_frac'] * 100.0, 1)}%)",
        ),
        (
            diff_rgb,
            f"6. |InpaintBG - FullFrame| x4 | {model_display}",
        ),
    ]

    rendered = []
    for img, title in tiles_spec:
        res = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        rendered.append(_draw_banner(res, title, bar_h=28, font_size=13))

    row1 = np.concatenate(rendered[:3], axis=1)
    row2 = np.concatenate(rendered[3:], axis=1)
    panel = np.concatenate([row1, row2], axis=0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(out_png)
    return out_png


# ----------------------------------------------------------------------------- CSV & Markdown writers

def write_csv(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns))
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})
    return out_path


def write_advisor_summary_md(
    summary_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    proof_panels: Sequence[Path],
    grid_video_path: Path,
    models_used: Sequence[str],
    max_frames: int,
    colab_r3_ckpt: Optional[Path] = None,
) -> Path:
    """Tulis `RINGKASAN_DEMO_UNTUK_DOSEN.md` dalam bahasa Indonesia yang siap dipakai diskusi dospem."""
    md_path = out_dir / "RINGKASAN_DEMO_UNTUK_DOSEN.md"
    if colab_r3_ckpt is not None:
        r3_source_note = (
            f"Model `r3` pada run ini memakai checkpoint Colab (`--colab-r3-ckpt {Path(colab_r3_ckpt).name}`, "
            "hasil *full training* 50 epoch), bukan checkpoint default pilot Stage C2 (`seed 1337`)."
        )
    else:
        r3_source_note = (
            "Model `r3` default memakai checkpoint **pilot Stage C2 (`seed 1337`, `stage_c2_heads_5runs.pt`)** "
            "kecuali argumen `--colab-r3-ckpt` (hasil *full training* 50 epoch) diberikan."
        )
    lines: List[str] = [
        "# Ringkasan Demo Presentasi Dosen: Full-Frame VFI vs Background-Removed Two-Stage",
        "",
        "## 1. Tujuan Eksperimen Mini",
        "Menjawab pertanyaan metodologis: *\"Apakah menghapus background terlebih dahulu lalu menginterpolasi karakter saja (dan menempelkannya kembali) menghasilkan interpolasi 2D anime yang lebih baik daripada VFI full-frame?\"*",
        "",
        "- **Sumber klip (0 kebocoran Test):** ke-3 klip acuan (`FIRE_FORCE/CLIP_1993`, `CHAINSAW_MAN/CLIP_0400`, `TOKYO_GHOUL/CLIP_4613`) seluruhnya berasal dari split **Validation SDR BT.709** (`0` kebocoran *Test set*).",
        f"- **Model diuji:** `{', '.join(models_used)}`. {r3_source_note}",
        f"- **Jendela aksi per klip:** `{max_frames}` frame sumber -> `{2 * max_frames - 1}` frame @ `48 fps`, ditambah evaluasi ground-truth eksak pada triplet frame genap `(src[2k], src[2k+2]) -> B_gt = src[2k+1]`.",
        f"- **Video presentasi utama (`2x2` `1920x1080` @ `48 fps`):** `{grid_video_path.name}`",
        "- **Tabel metrik lengkap:** `metrics_whole_vs_character_roi.csv` & `metrics_per_triplet.csv`",
        "- **Definisi metrik ROI:** `Char-ROI` mengevaluasi piksel karakter pada ground-truth (`alpha_GT > 0,5`), sedangkan `Motion-ROI` mengevaluasi piksel dengan perubahan temporal `max_c max(|A - GT|, |C - GT|) > 12` sebagai **adaptasi konsep Region-of-Interest gerak dari AnimeInterp (CVPR 2021 §4.2)**.",
        "- **Keadilan evaluasi `char_only_black`:** untuk kondisi kanvas hitam tanpa latar, kolom `Whole PSNR`, `Whole LPIPS`, dan `Motion-ROI PSNR` ditandai `N/A (tanpa BG)` (dan `NaN` di CSV) agar tidak dihukum secara tidak adil terhadap latar berwarna `frame_gt`; perbandingan *apples-to-apples* dilakukan melalui `Char-ROI PSNR` dan `Char-ROI LPIPS`.",
        "",
        "## 2. Ringkasan Kuantitatif (Whole-Frame vs Character-ROI vs Motion-ROI + Mask Flicker)",
        "",
        "| Klip | Model | Kondisi | Whole PSNR (dB) | Whole LPIPS | Char-ROI PSNR (dB) | Char-ROI LPIPS | Motion-ROI PSNR (dB) | Hole (%) | Mask Adj-IoU (Med) | Area Jump p95 (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        is_no_bg = str(r["condition"]) == "char_only_black"
        wp_txt = "N/A (tanpa BG)" if is_no_bg else _fmt_metric(r["whole_psnr_mean"], 2)
        wl_txt = "N/A (tanpa BG)" if is_no_bg else _fmt_metric(r["whole_lpips_mean"], 4)
        mp_txt = "N/A (tanpa BG)" if is_no_bg else _fmt_metric(r["motion_roi_psnr_mean"], 2)
        lines.append(
            "| {clip_key} | {model_id} | {condition} | {wp} | {wl} | {cp} | {cl} | {mp} | {hf} | {iou} | {aj} |".format(
                clip_key=r["clip_key"],
                model_id=r["model_id"],
                condition=r["condition"],
                wp=wp_txt,
                wl=wl_txt,
                cp=_fmt_metric(r["char_roi_psnr_mean"], 2),
                cl=_fmt_metric(r["char_roi_lpips_mean"], 4),
                mp=mp_txt,
                hf=_fmt_metric(float(r["hole_frac_mean"]) * 100.0, 2),
                iou=_fmt_metric(r["mask_adj_iou_median"], 3),
                aj=_fmt_metric(r["mask_area_jump_p95_pct"], 2),
            )
        )

    lines.extend(
        [
            "",
            "## 3. Empat Mekanisme Kegagalan & Trade-Off yang Teramati",
            "1. **Ketidakstabilan Mask Segmentasi (*Mask Temporal Flicker*):** Model segmentasi karakter anime (`isnetis.onnx`) bekerja per-frame tanpa konsistensi temporal, sehingga bagian tipis (rambut, efek api/darah, senjata, *motion smear*) berkedip antar-frame (`Mask Adj-IoU` & `Area Jump p95`).",
            "2. **Lubang Disoklusi (*Background Hole*):** Saat karakter berpindah jauh (284–834 px), area yang sebelumnya tertutup karakter di frame A/C menjadi kosong. Mode `naive_hold_bg` meninggalkan bayangan ganda (*ghosting*), sedangkan `inpaint_bg` (Telea) meninggalkan tambalan kabur pada latar kompleks.",
            "3. **Halo & Bleeding di Tepi Line-Art:** Triangulasi matte Smith-Blinn pada hasil VFI kanvas hitam/putih rentan menghasilkan tepi semi-transparan kotor ketika model VFI mengalami *ghosting* pada gerakan ekstrem.",
            "4. **Beban Komputasi 3x Lipat:** Jalur two-stage membutuhkan 3x inferensi VFI per pasangan frame (kanvas hitam, kanvas putih, dan latar) ditambah segmentasi ONNX + inpainting CPU, tanpa jaminan perbaikan pada keseluruhan frame maupun ROI karakter.",
            "",
            "## 4. Panel Bukti Rekonstruksi Ground-Truth (`proof_panels/`)",
        ]
    )
    for p in proof_panels:
        lines.append(f"- `{p.name}`")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


# ----------------------------------------------------------------------------- orchestrator

def segment_all_clips(
    clip_entries: Sequence[Tuple[Mapping[str, Any], List[np.ndarray]]],
    segmenter: AnimeCharacterSegmenter,
) -> Tuple[List[List[np.ndarray]], List[Dict[str, float]]]:
    """Hitung alpha & mask temporal flicker untuk semua klip terlebih dahulu agar segmenter bisa segera dibebaskan."""
    alphas_by_clip: List[List[np.ndarray]] = []
    flickers_by_clip: List[Dict[str, float]] = []
    total_clips = len(clip_entries)
    for c_idx, (clip_meta, frames_u8) in enumerate(clip_entries, start=1):
        clip_key = str(clip_meta["clip_key"])
        print(f"[segment {c_idx}/{total_clips}] Clip {clip_key}: segmentasi {len(frames_u8)} frame...", flush=True)
        alphas = [segmenter.predict_alpha(fr) for fr in frames_u8]
        flicker = compute_mask_temporal_flicker(alphas, thresh=ROI_ALPHA_THRESH)
        print(
            f"  [segment] adj_iou_med={flicker['adj_iou_median']:.3f} | "
            f"adj_iou_min={flicker['adj_iou_min']:.3f} | "
            f"area_jump_p95={flicker['area_jump_p95_pct']:.1f}%",
            flush=True,
        )
        alphas_by_clip.append(alphas)
        flickers_by_clip.append(flicker)
    return alphas_by_clip, flickers_by_clip


ModelSpecItem = Union[
    Tuple[str, str, Callable[[np.ndarray, np.ndarray], np.ndarray]],
    Tuple[str, Callable[[], Tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], str, List[Any]]]],
]


def run_dospem_demo(
    clip_entries: Sequence[Tuple[Mapping[str, Any], List[np.ndarray]]],
    model_specs: Sequence[ModelSpecItem],
    segmenter: Optional[AnimeCharacterSegmenter],
    out_dir: Path,
    lpips_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    encode_fn: Optional[Callable[[Sequence[np.ndarray], Path, int, int], None]] = None,
    concat_fn: Optional[Callable[[Sequence[Path], Path, int], None]] = None,
    crf: int = 10,
    hole_thresh: float = 0.25,
    inpaint_radius: int = 5,
    min_roi_px: int = 64,
    colab_r3_ckpt: Optional[Path] = None,
    precomputed_alphas: Optional[Sequence[Sequence[np.ndarray]]] = None,
    precomputed_flickers: Optional[Sequence[Mapping[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Jalankan seluruh pipeline demo dengan pembebasan RAM/VRAM bertahap:
      1. Segmentasi seluruh klip terlebih dahulu, lalu bebaskan `segmenter` (`del` + `gc.collect()`).
      2. Muat & jalankan model VFI satu per satu (`model_specs` mendukung 2-tuple lazy loader
         `(model_id, loader_fn)` maupun 3-tuple `(model_id, model_display, pair_fn)`),
         encode streaming per-frame, lalu bebaskan `seq_by_cond`, `clip_grid_frames`, dan bobot model.
      3. Gabungkan `09_GRID_2x2_PRESENTASI_DOSEN.mp4` via `ffmpeg -f concat -c copy` tanpa
         menumpuk `combined_grid_frames` di RAM.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proof_dir = out_dir / "proof_panels"
    proof_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe: Optional[str] = None
    ffprobe_exe: Optional[str] = None
    if encode_fn is None or concat_fn is None:
        ffmpeg_exe = _resolve_exe("ffmpeg")
        ffprobe_exe = _resolve_exe("ffprobe")

    if encode_fn is None:
        def _default_encode(frames: Sequence[np.ndarray], out_mp4: Path, fps: int, q_crf: int) -> None:
            default_encode_mp4(
                frames=frames,
                out_mp4=out_mp4,
                fps=fps,
                crf=q_crf,
                ffmpeg_exe=ffmpeg_exe,
                ffprobe_exe=ffprobe_exe,
            )

        encode_fn = _default_encode

    if concat_fn is None:
        def _default_concat(input_mp4s: Sequence[Path], out_mp4: Path, expected_frames: int) -> None:
            concat_mp4_files(
                input_mp4s=input_mp4s,
                out_mp4=out_mp4,
                expected_total_frames=expected_frames,
                ffmpeg_exe=ffmpeg_exe,
                ffprobe_exe=ffprobe_exe,
            )

        concat_fn = _default_concat

    # Tahap 1: Segmentasi seluruh klip dulu, lalu bebaskan segmenter sebelum memuat model VFI
    if precomputed_alphas is not None:
        alphas_by_clip = [list(a) for a in precomputed_alphas]
        if precomputed_flickers is not None:
            flickers_by_clip = [dict(fl) for fl in precomputed_flickers]
        else:
            flickers_by_clip = [compute_mask_temporal_flicker(a, thresh=ROI_ALPHA_THRESH) for a in alphas_by_clip]
    else:
        if segmenter is None:
            raise ValueError("segmenter wajib diisi bila precomputed_alphas tidak diberikan")
        alphas_by_clip, flickers_by_clip = segment_all_clips(clip_entries, segmenter)
    del segmenter
    gc.collect()

    triplet_rows_by_pair: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    summary_rows_by_pair: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    proof_panel_by_pair: Dict[Tuple[int, int], Path] = {}
    grid_mp4_by_pair: Dict[Tuple[int, int], Tuple[Path, int]] = {}
    models_used: List[str] = []

    total_clips = len(clip_entries)
    total_models = len(model_specs)

    # Tahap 2: Proses & bebaskan model VFI satu per satu
    for m_idx, spec in enumerate(model_specs):
        t_model_all = time.time()
        cleanup_objs: List[Any] = []
        if len(spec) == 2:
            model_id, loader_fn = spec
            print(f"[model {m_idx + 1}/{total_models}] memuat {model_id}...", flush=True)
            pair_fn, model_display, cleanup_objs = loader_fn()
        elif len(spec) == 3:
            model_id, model_display, pair_fn = spec
        else:
            raise ValueError(f"Format model_specs tidak valid: panjang {len(spec)}")
        models_used.append(str(model_id))

        try:
            for c_idx, (clip_meta, frames_u8) in enumerate(clip_entries):
                t_mod = time.time()
                clip_key = str(clip_meta["clip_key"])
                clip_label = str(clip_meta.get("label", clip_key))
                alphas = alphas_by_clip[c_idx]
                flicker = flickers_by_clip[c_idx]

                print(
                    f"  [model:{model_id} | clip {c_idx + 1}/{total_clips} {clip_key}] "
                    f"sintesis {DEFAULT_FPS} fps ({len(frames_u8)} -> {2 * len(frames_u8) - 1} frame)...",
                    flush=True,
                )

                # Pass A: 48 fps consecutive synthesis
                seq_by_cond: Dict[str, List[np.ndarray]] = {
                    "full_frame": [frames_u8[0]],
                    "char_only_black": [composite_on_canvas(frames_u8[0], alphas[0], (0, 0, 0))],
                    "two_stage_naive_hold_bg": [frames_u8[0]],
                    "two_stage_inpaint_bg": [frames_u8[0]],
                }
                for i in range(len(frames_u8) - 1):
                    syn = synthesize_pair_conditions(
                        frame_a_u8=frames_u8[i],
                        frame_c_u8=frames_u8[i + 1],
                        alpha_a=alphas[i],
                        alpha_c=alphas[i + 1],
                        pair_fn=pair_fn,
                        hole_thresh=hole_thresh,
                        inpaint_radius=inpaint_radius,
                    )
                    for cond in CONDITIONS:
                        seq_by_cond[cond].append(syn[cond])
                    seq_by_cond["full_frame"].append(frames_u8[i + 1])
                    seq_by_cond["char_only_black"].append(
                        composite_on_canvas(frames_u8[i + 1], alphas[i + 1], (0, 0, 0))
                    )
                    seq_by_cond["two_stage_naive_hold_bg"].append(frames_u8[i + 1])
                    seq_by_cond["two_stage_inpaint_bg"].append(frames_u8[i + 1])

                clip_mod_dir = out_dir / "per_clip" / clip_key / model_id
                clip_mod_dir.mkdir(parents=True, exist_ok=True)
                for idx_c, cond in enumerate(CONDITIONS, start=1):
                    out_mp4 = clip_mod_dir / f"0{idx_c}_{cond}_48fps.mp4"
                    encode_fn(seq_by_cond[cond], out_mp4, DEFAULT_FPS, crf)

                # Build labeled 2x2 1920x1080 grid for this (clip, model), lalu segera bebaskan buffer
                n_out = len(seq_by_cond["full_frame"])
                titles = (
                    CONDITION_LABELS["full_frame"],
                    CONDITION_LABELS["char_only_black"],
                    CONDITION_LABELS["two_stage_naive_hold_bg"],
                    CONDITION_LABELS["two_stage_inpaint_bg"],
                )
                header_tag = f"{clip_label} | {model_display}"
                clip_grid_frames = [
                    build_grid_2x2_frame(
                        seq_by_cond["full_frame"][k],
                        seq_by_cond["char_only_black"][k],
                        seq_by_cond["two_stage_naive_hold_bg"][k],
                        seq_by_cond["two_stage_inpaint_bg"][k],
                        titles=titles,
                        header_tag=header_tag,
                        out_w=GRID_W,
                        out_h=GRID_H,
                    )
                    for k in range(n_out)
                ]
                del seq_by_cond
                gc.collect()

                clip_grid_mp4 = clip_mod_dir / "grid_2x2_48fps.mp4"
                encode_fn(clip_grid_frames, clip_grid_mp4, DEFAULT_FPS, crf)
                grid_mp4_by_pair[(c_idx, m_idx)] = (clip_grid_mp4, n_out)
                del clip_grid_frames
                gc.collect()

                # Pass B: Even-frame GT reconstruction & proof panel
                print(f"  [model:{model_id} | clip {c_idx + 1}/{total_clips} {clip_key}] evaluasi ground-truth frame genap...", flush=True)
                t_rows, best_sample = evaluate_even_frame_gt(
                    frames_u8=frames_u8,
                    alphas=alphas,
                    pair_fn=pair_fn,
                    lpips_fn=lpips_fn,
                    clip_meta=clip_meta,
                    model_id=model_id,
                    hole_thresh=hole_thresh,
                    inpaint_radius=inpaint_radius,
                    min_roi_px=min_roi_px,
                )
                triplet_rows_by_pair[(c_idx, m_idx)] = t_rows
                summary_rows_by_pair[(c_idx, m_idx)] = aggregate_summary_rows(t_rows, flicker)

                panel_path = proof_dir / f"{clip_key}__{model_id}__gt_proof.png"
                save_gt_proof_panel(best_sample, clip_label=clip_label, model_display=model_display, out_png=panel_path)
                proof_panel_by_pair[(c_idx, m_idx)] = panel_path
                del best_sample
                gc.collect()
                print(f"  [model:{model_id} | {clip_key}] selesai dalam {time.time() - t_mod:.1f}s -> {panel_path.name}", flush=True)
        finally:
            for obj in cleanup_objs:
                del obj
            cleanup_objs.clear()
            del pair_fn
            _release_memory()
            print(f"[model {m_idx + 1}/{total_models}] {model_id} selesai & memori dibebaskan ({time.time() - t_model_all:.1f}s).", flush=True)

    # Susun urutan deterministik per (clip, model) lalu concat stream-copy tanpa menumpuk frame di RAM
    ordered_keys = [(c_idx, m_idx) for c_idx in range(total_clips) for m_idx in range(total_models)]
    ordered_grid_paths: List[Path] = []
    total_grid_frames = 0
    all_triplet_rows: List[Dict[str, Any]] = []
    all_summary_rows: List[Dict[str, Any]] = []
    proof_panels: List[Path] = []
    for key in ordered_keys:
        gp, n_fr = grid_mp4_by_pair[key]
        ordered_grid_paths.append(gp)
        total_grid_frames += int(n_fr)
        all_triplet_rows.extend(triplet_rows_by_pair[key])
        all_summary_rows.extend(summary_rows_by_pair[key])
        proof_panels.append(proof_panel_by_pair[key])

    master_grid_mp4 = out_dir / "09_GRID_2x2_PRESENTASI_DOSEN.mp4"
    print(
        f"[grid] menggabungkan {len(ordered_grid_paths)} segmen ({total_grid_frames} frame @ {DEFAULT_FPS}fps, stream-copy) -> {master_grid_mp4.name}",
        flush=True,
    )
    concat_fn(ordered_grid_paths, master_grid_mp4, total_grid_frames)

    summary_csv = write_csv(all_summary_rows, SUMMARY_CSV_COLUMNS, out_dir / "metrics_whole_vs_character_roi.csv")
    triplet_csv = write_csv(all_triplet_rows, TRIPLET_CSV_COLUMNS, out_dir / "metrics_per_triplet.csv")
    max_fr = max((len(fr) for _, fr in clip_entries), default=0)
    summary_md = write_advisor_summary_md(
        summary_rows=all_summary_rows,
        out_dir=out_dir,
        proof_panels=proof_panels,
        grid_video_path=master_grid_mp4,
        models_used=models_used,
        max_frames=max_fr,
        colab_r3_ckpt=colab_r3_ckpt,
    )

    manifest = {
        "out_dir": str(out_dir),
        "master_grid_mp4": str(master_grid_mp4),
        "summary_csv": str(summary_csv),
        "triplet_csv": str(triplet_csv),
        "summary_md": str(summary_md),
        "proof_panels": [str(p) for p in proof_panels],
        "n_clips": len(clip_entries),
        "n_models": len(model_specs),
        "n_summary_rows": len(all_summary_rows),
        "n_triplet_rows": len(all_triplet_rows),
        "n_master_grid_frames": int(total_grid_frames),
    }
    (out_dir / "demo_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ----------------------------------------------------------------------------- CLI

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Dospem Demo: Full-Frame VFI vs Background-Removed Two-Stage Recomposition"
    )
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Project root containing 02_CLIPS_APPROVED, 06_CHECKPOINTS, 08_VISUAL_COMPARISON, 09_FIGURES")
    parser.add_argument("--out-dir", type=Path, default=None, help=f"Output directory (default: {DEFAULT_OUT_DIR})")
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES, help="Jumlah frame sumber per klip (default: 48 -> 95 frame @ 48fps)")
    parser.add_argument("--models", nargs="+", default=["rife_pretrained", "r3"], choices=["rife_pretrained", "r3"], help="Model VFI yang dibandingkan")
    parser.add_argument("--colab-r3-ckpt", type=Path, default=None, help="Path opsional ke checkpoint Colab R3 (`best_hm_lpips.pt`)")
    parser.add_argument("--tau-route", type=float, default=DEFAULT_TAU_ROUTE, help="Ambang routing adaptif R3 (px)")
    parser.add_argument("--onnx-path", type=Path, default=None, help="Path lokal isnetis.onnx (jika None, unduh lazy dari skytnt/anime-seg saat eksekusi)")
    parser.add_argument("--crf", type=int, default=10, help="CRF libx264 output video")
    parser.add_argument("--hole-thresh", type=float, default=0.25, help="Ambang lubang disoklusi max(alpha_a, alpha_c)")
    parser.add_argument("--inpaint-radius", type=int, default=5, help="Radius Telea inpainting")
    parser.add_argument("--device", type=str, default=None, help="Device PyTorch ('cuda' atau 'cpu'; default otomatis)")
    parser.add_argument("--clips", nargs="*", default=None, help="Subset clip_key opsional (mis. FIRE_FORCE_CLIP_1993)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import torch

    args = parse_args(argv)
    t0 = time.time()
    data_root = args.data_root.resolve()
    out_dir = (args.out_dir or (data_root / "08_VISUAL_COMPARISON" / "DOSPEM_DEMO_KARAKTER_VS_BACKGROUND")).resolve()
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ffmpeg_exe = _resolve_exe("ffmpeg")

    selected_specs = [dict(c) for c in DEMO_CLIPS]
    if args.clips:
        wanted = set(args.clips)
        selected_specs = [c for c in selected_specs if c["clip_key"] in wanted or c["clip_id"] in wanted]
        if not selected_specs:
            raise ValueError(f"Tidak ada klip cocok untuk --clips={args.clips}")

    print(
        f"Dospem BG-vs-Full Demo | device={device} | clips={len(selected_specs)} | "
        f"models={args.models} | max_frames={args.max_frames} | out={out_dir}",
        flush=True,
    )

    clip_entries: List[Tuple[Mapping[str, Any], List[np.ndarray]]] = []
    for c in selected_specs:
        src_path, color_range = _resolve_clip_source(c, data_root=data_root)
        print(f"  [decode] {c['clip_key']} ({src_path.name}, start={c['start_frame']}, n={args.max_frames}, range={color_range})", flush=True)
        frames = _decode_contiguous_bt709_local(
            video_path=src_path,
            start_frame=int(c["start_frame"]),
            n_frames=int(args.max_frames),
            color_range_tag=color_range,
            ffmpeg_exe=ffmpeg_exe,
        )
        clip_entries.append((c, frames))

    # Tahap 1: Segmentasi semua klip terlebih dahulu, lalu bebaskan sesi ONNX sebelum memuat model GPU
    segmenter = AnimeCharacterSegmenter(
        onnx_path=str(args.onnx_path.resolve()) if args.onnx_path is not None else None,
        repo_id="skytnt/anime-seg",
        filename="isnetis.onnx",
    )
    alphas_by_clip, flickers_by_clip = segment_all_clips(clip_entries, segmenter)
    del segmenter
    gc.collect()

    # Tahap 2: Muat LPIPS, lalu muat & bebaskan tiap model VFI satu per satu melalui lazy loader
    lpips_fn, lpips_cleanup = build_lpips_vgg_fn(device=device)

    def _make_vfi_loader(mid: str):
        def _load():
            return build_vfi_pair_fn(
                model_id=mid,
                device=device,
                data_root=data_root,
                tau_route=float(args.tau_route),
                colab_r3_ckpt=args.colab_r3_ckpt,
            )

        return _load

    model_specs: List[ModelSpecItem] = [(mid, _make_vfi_loader(mid)) for mid in args.models]

    try:
        manifest = run_dospem_demo(
            clip_entries=clip_entries,
            model_specs=model_specs,
            segmenter=None,
            out_dir=out_dir,
            lpips_fn=lpips_fn,
            crf=int(args.crf),
            hole_thresh=float(args.hole_thresh),
            inpaint_radius=int(args.inpaint_radius),
            colab_r3_ckpt=args.colab_r3_ckpt,
            precomputed_alphas=alphas_by_clip,
            precomputed_flickers=flickers_by_clip,
        )
    finally:
        for obj in lpips_cleanup:
            del obj
        lpips_cleanup.clear()
        _release_memory()

    print(
        f"\nDOSPEM_DEMO_COMPLETE in {time.time() - t0:.1f}s | "
        f"grid={manifest['master_grid_mp4']} | csv={manifest['summary_csv']} | md={manifest['summary_md']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
