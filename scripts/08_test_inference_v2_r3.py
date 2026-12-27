"""
Stage 08 v2 — Full-Video Inference CLI for R3 Adaptive Joint RIFE & Pretrained Baselines.

Supports:
  - `--method {r3_colab_20ep, r3_pilot_mvp, pre_adaptive_nohead, pre_s10, pre_s05}`
  - `--multiplier {2, 4}` (dynamic timestep interpolation: t=0.5 for 2x; t=0.25, 0.5, 0.75 for 4x)
  - `--mode {native_interp, held_frame_infill}` (2x/4x smooth FPS upscale OR anime on-2s/on-3s held-slot infill)
  - Scene-cut protection (`--scene-cut-mae-thr`, default 0.20 in [0,1] scale)
  - Explicit BT.709 decode via `ffmpeg` (`zscale`) + `libx264 -crf 14 -pix_fmt yuv420p` (+ audio passthrough)
  - `--smoke` self-test inside `tempfile.TemporaryDirectory` (0 repo mutations, safe on CPU or GPU).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=UserWarning)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
STAGE_A_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"
STAGE_C_PREP_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_c_prep"
STAGE_C_PILOT_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_c_pilot"
STAGE_C2_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_c2_rife_ablation"

for _p in (str(STAGE_C2_DIR), str(STAGE_C_PILOT_DIR), str(STAGE_C_PREP_DIR), str(STAGE_A_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scripts.config as config
from prepare_val600_raft_and_pilot_cache import resolve_ffmpeg_exe
from run_stage_a_gate import PAD_FACTOR_05, PAD_FACTOR_10, SCALE_05_LIST, SCALE_10_LIST
from run_stage_c2_rife_and_blind_ab import (
    O1_FLOW_DIV,
    O1_INIT_STD,
    RifeRefineO1Wrapper,
    resolve_ffprobe_exe,
    rife_coarse_flow_p95,
)
from scripts.vfi_v2.blind_ab_packager import (
    fill_held_slots,
    held_slot_plan,
    unique_frame_indices,
)
from scripts.vfi_v2.rife_refine_models import load_rife_flownet, pad_to_factor

DEFAULT_TAU_ROUTE_PX = 130.512
DEFAULT_COLAB_CKPT = ROOT / "06_CHECKPOINTS" / "colab_v2_r3" / "checkpoints_v2_r3" / "best_hm_lpips.pt"
FALLBACK_COLAB_CKPT = ROOT / "06_CHECKPOINTS" / "colab_v2_r3" / "checkpoints_v2_r3" / "best_val_loss.pt"
PILOT_C2_BUNDLE = STAGE_C2_DIR / "stage_c2_heads_5runs.pt"
PILOT_C2_RUN_KEY = "R3_adaptive_joint_rife__seed1337"
METHODS_CHOICES = ("r3_colab_20ep", "r3_pilot_mvp", "pre_adaptive_nohead", "pre_s10", "pre_s05")
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


def _sync_warplayer_device(device: torch.device) -> None:
    """Keep RIFE warplayer global device aligned with active inference device (CPU or CUDA)."""
    from model import warplayer

    warplayer.device = device
    warplayer.backwarp_tenGrid.clear()


def probe_video_info(video_path: Path, ffprobe_exe: str) -> dict:
    """Probe width, height, fps, color_range, nb_frames, and audio presence via ffprobe."""
    cmd = [
        ffprobe_exe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video_path),
    ]
    out = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True, timeout=30).stdout
    doc = json.loads(out)
    vstream = next((s for s in doc.get("streams", []) if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise ValueError(f"No video stream found in {video_path}")
    has_audio = any(s.get("codec_type") == "audio" for s in doc.get("streams", []))

    r_fps = str(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "24/1")
    if "/" in r_fps:
        num, den = r_fps.split("/", 1)
        fps = float(num) / max(float(den), 1.0)
    else:
        fps = float(r_fps)
    if not np.isfinite(fps) or fps <= 0.0:
        fps = 24.0

    nb = vstream.get("nb_frames")
    return {
        "width": int(vstream["width"]),
        "height": int(vstream["height"]),
        "fps": fps,
        "color_range": str(vstream.get("color_range") or "tv"),
        "nb_frames": int(nb) if (nb is not None and str(nb).isdigit()) else None,
        "has_audio": bool(has_audio),
    }


def load_inference_method(
    method: str,
    device: torch.device,
    r3_ckpt: Optional[Path] = None,
    tau_route: float = DEFAULT_TAU_ROUTE_PX,
) -> Tuple[Callable[[torch.Tensor, torch.Tensor, float], Tuple[torch.Tensor, bool]], dict]:
    """
    Build inference callable `(img_a, img_c, t) -> (pred_01, routed_s05)` for any v2/baseline method.
    Zero access to ground-truth B!
    """
    _sync_warplayer_device(device)
    pre_fn = load_rife_flownet(config.PRETRAINED_DIR, device).eval()

    if method in ("pre_s10", "pre_s05", "pre_adaptive_nohead"):
        def _pre_fn(a: torch.Tensor, c: torch.Tensor, t_v: float) -> Tuple[torch.Tensor, bool]:
            _, _, h, w = a.shape
            if method == "pre_adaptive_nohead":
                use_s05 = bool(float(rife_coarse_flow_p95(pre_fn, a, c).item()) >= tau_route)
            else:
                use_s05 = method == "pre_s05"
            pf = PAD_FACTOR_05 if use_s05 else PAD_FACTOR_10
            sl = list(SCALE_05_LIST if use_s05 else SCALE_10_LIST)
            ap, _, _ = pad_to_factor(a, pf)
            cp, _, _ = pad_to_factor(c, pf)
            tt = torch.full((1, 1, 1, 1), float(t_v), device=a.device, dtype=a.dtype)
            _, _, mg = pre_fn(torch.cat([ap, cp], dim=1), timestep=tt, scale_list=sl)
            return mg[4][:, :, :h, :w].clamp(0.0, 1.0), use_s05

        return _pre_fn, {"method": method, "tau_route_px": tau_route if method == "pre_adaptive_nohead" else None, "ckpt": str(config.PRETRAINED_DIR / "flownet.pkl")}

    if method == "r3_pilot_mvp":
        bundle = torch.load(PILOT_C2_BUNDLE, map_location="cpu", weights_only=False)
        tau_c = float(bundle["routing_calibration"]["tau_route_px"])
        mod = RifeRefineO1Wrapper(
            pre_fn, scale_mode="adaptive", tau_route=tau_c, joint_fine=True,
            flow_div=O1_FLOW_DIV, init_std=O1_INIT_STD,
        ).to(device).eval()
        sd = {
            k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype)
            for k, v in bundle["runs"][PILOT_C2_RUN_KEY]["state_dict_fp16"].items()
        }
        mod.load_state_dict(sd, strict=False)
        del bundle
        ckpt_desc = f"{PILOT_C2_BUNDLE}::{PILOT_C2_RUN_KEY}"
    elif method == "r3_colab_20ep":
        ck = r3_ckpt
        if ck is None:
            ck = DEFAULT_COLAB_CKPT if DEFAULT_COLAB_CKPT.is_file() else FALLBACK_COLAB_CKPT
        if not ck.is_file():
            raise FileNotFoundError(
                f"Colab R3 checkpoint not found at {ck}. Pass --r3-ckpt <path> or use --method r3_pilot_mvp."
            )
        blob = torch.load(ck, map_location="cpu", weights_only=True)
        sd_raw = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        tau_c = float(blob.get("tau_route", tau_route)) if isinstance(blob, dict) else tau_route
        mod = RifeRefineO1Wrapper(
            pre_fn, scale_mode="adaptive", tau_route=tau_c, joint_fine=True,
            flow_div=O1_FLOW_DIV, init_std=O1_INIT_STD,
        ).to(device).eval()
        sd = {
            k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype)
            for k, v in sd_raw.items()
        }
        mod.load_state_dict(sd, strict=True)
        del blob
        ckpt_desc = str(ck)
    else:
        raise ValueError(f"Unsupported method: {method}")

    def _r3_fn(a: torch.Tensor, c: torch.Tensor, t_v: float) -> Tuple[torch.Tensor, bool]:
        routed = bool(float(rife_coarse_flow_p95(mod.flownet, a, c).item()) >= tau_c)
        t_tensor = torch.full((a.shape[0], 1, 1, 1), float(t_v), device=a.device, dtype=a.dtype)
        pred = mod._run_fixed_scale(a, c, t_tensor, routed)
        return pred.clamp(0.0, 1.0), routed

    return _r3_fn, {"method": method, "tau_route_px": tau_c, "ckpt": ckpt_desc}


def _decode_all_bt709_frames(
    video_path: Path,
    info: dict,
    ffmpeg_exe: str,
    max_frames: int = 0,
) -> np.ndarray:
    """Decode full clip via explicit BT.709 zscale into uint8 RGB [T, H, W, 3]."""
    dec_range = "full" if info["color_range"].strip().lower() == "pc" else "limited"
    filters = (
        f"zscale=matrix=709:matrixin=709:rangein={dec_range}:range=full:"
        "dither=error_diffusion,format=yuv444p,scale=in_color_matrix=bt709:in_range=full:"
        "out_range=full,format=rgb24"
    )
    cmd = [
        ffmpeg_exe, "-nostdin", "-v", "error", "-threads", "2", "-filter_threads", "2",
        "-i", str(video_path), "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough",
    ]
    if max_frames > 0:
        cmd.extend(["-frames:v", str(int(max_frames))])
    cmd.extend(["-an", "-sn", "-c:v", "rawvideo", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
    raw = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=600).stdout
    w, h = int(info["width"]), int(info["height"])
    frame_bytes = w * h * 3
    if len(raw) == 0 or len(raw) % frame_bytes != 0:
        raise ValueError(f"Unexpected decoded byte length for {video_path.name}: {len(raw)}")
    n = len(raw) // frame_bytes
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, h, w, 3).copy()


def _encode_video_with_optional_audio(
    frames_u8: np.ndarray,
    out_path: Path,
    fps_out: float,
    crf: int,
    ffmpeg_exe: str,
    audio_src: Optional[Path] = None,
) -> None:
    """Encode RGB24 uint8 [T, H, W, 3] to libx264 yuv420p with optional audio passthrough."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_u8.shape
    cmd = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps_out:.6f}", "-i", "-",
    ]
    if audio_src is not None:
        cmd.extend(["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", "-shortest"])
    else:
        cmd.extend(["-map", "0:v:0", "-an"])
    cmd.extend([
        "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ])
    proc = subprocess.run(cmd, input=np.ascontiguousarray(frames_u8).tobytes(), capture_output=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed for {out_path.name}: {proc.stderr.decode(errors='replace')[-500:]}")


def _is_scene_cut_u8(fa_u8: np.ndarray, fc_u8: np.ndarray, mae_thr_01: float) -> bool:
    mae_01 = float(np.mean(np.abs(fa_u8.astype(np.float32) - fc_u8.astype(np.float32))) / 255.0)
    return mae_01 > mae_thr_01


@torch.no_grad()
def interpolate_video_file(
    input_path: Path,
    output_path: Path,
    pair_fn: Callable[[torch.Tensor, torch.Tensor, float], Tuple[torch.Tensor, bool]],
    device: torch.device,
    ffmpeg_exe: str,
    ffprobe_exe: str,
    mode: str = "native_interp",
    multiplier: int = 2,
    scene_cut_mae_thr: float = 0.20,
    held_mse_thr: float = 2.0,
    crf: int = 14,
    max_frames: int = 0,
) -> dict:
    """Interpolate a single video file with explicit BT.709 decode, scene-cut guard, and crf=14 H.264 encode."""
    t0 = time.time()
    thr_01 = scene_cut_mae_thr / 255.0 if scene_cut_mae_thr > 1.0 else float(scene_cut_mae_thr)
    info = probe_video_info(input_path, ffprobe_exe)
    src = _decode_all_bt709_frames(input_path, info, ffmpeg_exe, max_frames=max_frames)
    n_in = int(src.shape[0])
    if n_in < 2:
        raise ValueError(f"Video {input_path.name} has < 2 frames ({n_in})")

    routed_cnt = 0
    interp_cnt = 0
    cut_cnt = 0

    def _run_pair(fa_u8: np.ndarray, fc_u8: np.ndarray, tv: float) -> np.ndarray:
        nonlocal routed_cnt, interp_cnt
        ta = torch.from_numpy(fa_u8.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        tc = torch.from_numpy(fc_u8.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        pred, routed = pair_fn(ta, tc, float(tv))
        if routed:
            routed_cnt += 1
        interp_cnt += 1
        out = (pred[0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        del ta, tc, pred
        return out

    if mode == "native_interp":
        fps_out = float(info["fps"]) * int(multiplier)
        out_frames: List[np.ndarray] = [src[0]]
        for i in range(n_in - 1):
            fa, fc = src[i], src[i + 1]
            is_cut = _is_scene_cut_u8(fa, fc, thr_01)
            if is_cut:
                cut_cnt += 1
            for k in range(1, int(multiplier)):
                if is_cut:
                    out_frames.append(fa.copy())
                else:
                    out_frames.append(_run_pair(fa, fc, float(k) / float(multiplier)))
            out_frames.append(fc)
        out_arr = np.stack(out_frames, axis=0)
        filled_slots = 0
    elif mode == "held_frame_infill":
        fps_out = float(info["fps"])
        uniq = unique_frame_indices(src, mse_threshold=float(held_mse_thr))
        plan = held_slot_plan(n_in, uniq)
        if plan:
            fills_list = []
            for p in plan:
                fa, fc = src[p["idx_a"]], src[p["idx_c"]]
                if _is_scene_cut_u8(fa, fc, thr_01):
                    cut_cnt += 1
                    fills_list.append(fa.copy())
                else:
                    fills_list.append(_run_pair(fa, fc, float(p["t"])))
            out_arr = fill_held_slots(src, plan, np.stack(fills_list, axis=0))
        else:
            out_arr = src.copy()
        filled_slots = int(len(plan))
    else:
        raise ValueError(f"Invalid mode: {mode}")

    audio_src = input_path if (info["has_audio"] and max_frames == 0) else None
    _encode_video_with_optional_audio(out_arr, output_path, fps_out=fps_out, crf=crf, ffmpeg_exe=ffmpeg_exe, audio_src=audio_src)
    out_info = probe_video_info(output_path, ffprobe_exe)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "mode": mode,
        "multiplier": int(multiplier),
        "frames_in": n_in,
        "frames_out": int(out_arr.shape[0]),
        "probed_frames_out": out_info["nb_frames"],
        "fps_in": round(float(info["fps"]), 3),
        "fps_out": round(fps_out, 3),
        "interpolated_frames": int(interp_cnt),
        "routed_s05_frames": int(routed_cnt),
        "scene_cuts_guarded": int(cut_cnt),
        "held_slots_filled": int(filled_slots),
        "audio_passthrough": bool(audio_src is not None),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_smoke_test() -> dict:
    """Self-contained smoke test in `tempfile.TemporaryDirectory` (0 repo mutations, CPU/GPU safe)."""
    ffmpeg_exe = resolve_ffmpeg_exe()
    ffprobe_exe = resolve_ffprobe_exe()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.set_seed(42, deterministic=True)

    with tempfile.TemporaryDirectory(prefix="vfi_stage08_smoke_") as tmp:
        tmp_dir = Path(tmp)
        # Build synthetic 10-frame 128x128 clip: smooth shift + 3 held duplicate slots (one before a hard scene cut!)
        h, w = 128, 128
        yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
        base = np.stack([(xx * 220), (yy * 220), (0.5 * (xx + yy) * 220)], axis=-1).astype(np.uint8)
        frames = [
            np.roll(base, shift=0, axis=1),
            np.roll(base, shift=0, axis=1),   # held slot 1 (smooth)
            np.roll(base, shift=6, axis=1),
            np.roll(base, shift=6, axis=1),   # held slot 3 (smooth)
            np.roll(base, shift=12, axis=1),
            np.roll(base, shift=12, axis=1),  # held slot 5 (spans hard scene cut 4->6!)
            np.full((h, w, 3), 240, dtype=np.uint8),  # hard scene cut!
            np.full((h, w, 3), 230, dtype=np.uint8),
            np.roll(base, shift=24, axis=1),
            np.roll(base, shift=30, axis=1),
        ]
        src_mp4 = tmp_dir / "smoke_in.mp4"
        _encode_video_with_optional_audio(np.stack(frames, axis=0), src_mp4, fps_out=24.0, crf=10, ffmpeg_exe=ffmpeg_exe)

        results = {}
        for meth, mode, mult in (
            ("pre_adaptive_nohead", "native_interp", 2),
            ("r3_pilot_mvp", "native_interp", 4),
            ("r3_pilot_mvp", "held_frame_infill", 2),
        ):
            pair_fn, meta = load_inference_method(meth, device=device)
            out_mp4 = tmp_dir / f"out_{meth}_{mode}_x{mult}.mp4"
            res = interpolate_video_file(
                input_path=src_mp4, output_path=out_mp4, pair_fn=pair_fn, device=device,
                ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe, mode=mode, multiplier=mult,
                scene_cut_mae_thr=0.20, held_mse_thr=2.0, crf=14,
            )
            assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
            exp_n = (10 - 1) * mult + 1 if mode == "native_interp" else 10
            assert res["frames_out"] == exp_n, f"{meth}/{mode}/x{mult}: {res['frames_out']} != {exp_n}"
            assert res["scene_cuts_guarded"] >= 1, f"Scene cut guard did not trigger for {meth}/{mode}"
            if mode == "held_frame_infill":
                assert res["held_slots_filled"] >= 2, f"Expected >=2 held slots filled, got {res['held_slots_filled']}"
            results[f"{meth}__{mode}__x{mult}"] = res

    return {"smoke_ok": True, "device": str(device), "runs": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 08 v2 Full-Video Inference (R3 Adaptive Joint RIFE)")
    parser.add_argument("--input", type=Path, default=ROOT / "10_TEST_INPUT" / "videos")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "11_TEST_OUTPUT" / "v2_r3")
    parser.add_argument("--method", choices=METHODS_CHOICES, default="r3_colab_20ep")
    parser.add_argument("--r3-ckpt", type=Path, default=None, help="Override path for r3_colab_20ep checkpoint")
    parser.add_argument("--multiplier", type=int, choices=(2, 4), default=2)
    parser.add_argument("--mode", choices=("native_interp", "held_frame_infill"), default="native_interp")
    parser.add_argument("--scene-cut-mae-thr", type=float, default=0.20)
    parser.add_argument("--held-mse-thr", type=float, default=2.0)
    parser.add_argument("--crf", type=int, default=14)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = full clip")
    parser.add_argument("--smoke", action="store_true", help="Run zero-mutation smoke test in TemporaryDirectory")
    args = parser.parse_args()

    if args.smoke:
        res = run_smoke_test()
        print(json.dumps(res, indent=2), flush=True)
        return

    config.set_seed(config.SEED, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ffmpeg_exe = resolve_ffmpeg_exe()
    ffprobe_exe = resolve_ffprobe_exe()

    pair_fn, method_meta = load_inference_method(args.method, device=device, r3_ckpt=args.r3_ckpt)
    inputs = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS and p.stat().st_size > 10_000
    )
    if not inputs:
        raise FileNotFoundError(f"No valid video files found in {args.input}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.method}_{args.mode}_x{args.multiplier}" if args.mode == "native_interp" else f"{args.method}_{args.mode}"
    reports = []
    for vp in inputs:
        out_mp4 = args.out_dir / f"{vp.stem}__{suffix}.mp4"
        print(f"[Stage 08 v2] Processing {vp.name} -> {out_mp4.name} ({args.method}, {args.mode})...", flush=True)
        rep = interpolate_video_file(
            input_path=vp, output_path=out_mp4, pair_fn=pair_fn, device=device,
            ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe, mode=args.mode, multiplier=args.multiplier,
            scene_cut_mae_thr=args.scene_cut_mae_thr, held_mse_thr=args.held_mse_thr,
            crf=args.crf, max_frames=args.max_frames,
        )
        reports.append(rep)
        print(
            f"  Done {out_mp4.name}: {rep['frames_in']}->{rep['frames_out']} fr @ {rep['fps_out']} fps "
            f"(cuts={rep['scene_cuts_guarded']}, s05_routed={rep['routed_s05_frames']}, {rep['elapsed_sec']}s)",
            flush=True,
        )

    summary_p = args.out_dir / f"inference_summary_{suffix}.json"
    summary_p.write_text(json.dumps({"method_meta": method_meta, "clips": reports}, indent=2), encoding="utf-8")
    print(f"STAGE_08_V2_COMPLETE -> {summary_p}", flush=True)


if __name__ == "__main__":
    main()
