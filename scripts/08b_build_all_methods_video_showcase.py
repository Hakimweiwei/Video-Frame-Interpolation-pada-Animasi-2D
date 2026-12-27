"""
Build the chronological 18-method x 4-scene Video Showcase (`08_VISUAL_COMPARISON/ALL_METHODS_VIDEO_SHOWCASE/`).

Features:
  - Decodes all 4 reference Val SDR scenes once via explicit BT.709 `ffmpeg` (`stdin=subprocess.DEVNULL`).
  - Synthesizes all 18 chronological methods (Pretrained -> Gen 1 Pilots -> Full C4 -> Native 512 ->
    External GMFlow/RAFT -> Gen 2 RefineNet & MVP R3 Adaptive Joint RIFE) with `cudnn.deterministic=True`.
  - Encodes each video ONCE (`libx264 -crf 10 -pix_fmt yuv420p`) into
    `BY_CLIP_SAME_SCENE/{Scene}/{Method}.mp4` (72 MP4), verifies exact frame count via `ffprobe`,
    and hardlinks (`os.link`, fallback `shutil.copy2`) into `BY_METHOD/{Method}/{Method}__{Scene}.mp4` (72 MP4).
  - Supports `--append-colab-r3-ckpt <path>` to append the full 20-epoch Colab `R3` checkpoint
    (`19_Gen2_FullTrain_Colab_R3_Adaptive_Joint_RIFE`) later without re-rendering methods 01..18!
  - Strictly read-only against all prior-wave files, checkpoints, manifests, and `colab_v2_r3/`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", category=UserWarning)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.config as config
from scripts.vfi_v2.blind_ab_packager import (
    _encode_mp4,
    _probe_frame_count,
    fill_held_slots,
    held_slot_plan,
    make_held_fills,
    unique_frame_indices,
)
from scripts.vfi_v2.raft_splat_unet import (
    RaftSplatSynthesisNet,
    blind_importance_z,
    softmax_splat_bidir,
)
from scripts.vfi_v2.rife_refine_models import RifeFrozenWithRefineNet, load_rife_flownet, pad_to_factor

CALIB_DIR = ROOT / "09_FIGURES" / "eda_v2_calib"
SHOWCASE_DIR = ROOT / "08_VISUAL_COMPARISON" / "ALL_METHODS_VIDEO_SHOWCASE"
PAD_FACTOR_10 = 128
PAD_FACTOR_05 = 256
SCALE_10_LIST = [16.0, 8.0, 4.0, 2.0, 1.0]
SCALE_05_LIST = [32.0, 16.0, 8.0, 4.0, 2.0]
FLOW_HW = (576, 1024)
O1_FLOW_DIV = 64.0
O1_INIT_STD = 1e-3
SYNTH_BASE = 32
SYNTH_FEAT_CH = 8


def _resolve_exe(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    cfg_found = config.find_executable(name)
    if cfg_found != name and Path(cfg_found).is_file():
        return cfg_found
    for cand in (
        Path.home() / "AppData/Local/Microsoft/WinGet/Links" / f"{name}.exe",
        Path(rf"C:\ffmpeg\bin\{name}.exe"),
    ):
        if cand.is_file():
            return str(cand)
    return name


def _reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _decode_contiguous_bt709_local(
    ffmpeg_exe: str,
    video_path: Path,
    start_idx: int,
    n_frames: int,
    width: int,
    height: int,
    color_range_tag: str,
) -> np.ndarray:
    dec_range = "full" if str(color_range_tag).strip().lower() == "pc" else "limited"
    end_idx = int(start_idx) + int(n_frames) - 1
    vf = (
        f"select='between(n\\,{int(start_idx)}\\,{end_idx})',"
        f"zscale=matrix=709:matrixin=709:rangein={dec_range}:range=full:dither=error_diffusion,"
        "format=yuv444p,scale=in_color_matrix=bt709:in_range=full:out_range=full,format=rgb24"
    )
    cmd = [
        ffmpeg_exe, "-nostdin", "-v", "error", "-threads", "2", "-filter_threads", "2",
        "-i", str(video_path), "-map", "0:v:0", "-vf", vf, "-fps_mode", "passthrough",
        "-frames:v", str(int(n_frames)), "-an", "-sn",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=90).stdout
    exp = int(n_frames) * int(height) * int(width) * 3
    if len(raw) != exp:
        raise ValueError(f"Decoded byte count mismatch for {video_path.name}: {len(raw)} != {exp}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(int(n_frames), int(height), int(width), 3).copy()


def _lazy_stage_imports(data_root: Path) -> dict:
    """Lazy-import local PC stage modules ONLY when rendering legacy methods 01..18 from scratch."""
    stage_dirs = (
        data_root / "08_VISUAL_COMPARISON" / "stage_c2_rife_ablation",
        data_root / "08_VISUAL_COMPARISON" / "stage_c_pilot",
        data_root / "08_VISUAL_COMPARISON" / "stage_c_prep",
        data_root / "08_VISUAL_COMPARISON" / "stage_a_gate",
        data_root / "08_VISUAL_COMPARISON" / "gate0_flow_teacher_audit",
    )
    for d in stage_dirs:
        if d.is_dir() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    from audit_gate0_flow_teachers import load_teacher
    from run_stage_a_gate import blind_softmax_splat_interpolate
    from run_stage_c2_rife_and_blind_ab import RaftSplatO1Wrapper, RifeRefineO1Wrapper, rife_coarse_flow_p95
    from run_stage_c_factorial_pilot import _raft_flow_pair_576x1024_1080px

    return {
        "load_teacher": load_teacher,
        "blind_softmax_splat_interpolate": blind_softmax_splat_interpolate,
        "RaftSplatO1Wrapper": RaftSplatO1Wrapper,
        "RifeRefineO1Wrapper": RifeRefineO1Wrapper,
        "rife_coarse_flow_p95": rife_coarse_flow_p95,
        "_raft_flow_pair_576x1024_1080px": _raft_flow_pair_576x1024_1080px,
    }

# Exact 4 reference Val SDR scenes
SCENES: Tuple[dict, ...] = (
    {
        "scene_id": "SCENE_01_ChainsawMan_CLIP0400_284px_48fps",
        "clip_id": "CLIP_0400",
        "franchise": "CHAINSAW_MAN",
        "scenario": "native_24_to_48",
        "start_frame": 0,
        "n_src_frames": 48,
        "expected_frames_out": 95,
        "fps_out": 48,
        "motion_note": "284 px HM (< 400 px threshold — smooth regime)",
    },
    {
        "scene_id": "SCENE_02_FireForce_CLIP1993_386px_48fps",
        "clip_id": "CLIP_1993",
        "franchise": "FIRE_FORCE",
        "scenario": "native_24_to_48",
        "start_frame": 36,
        "n_src_frames": 48,
        "expected_frames_out": 95,
        "fps_out": 48,
        "motion_note": "386 px HM (near 400 px boundary)",
    },
    {
        "scene_id": "SCENE_03_TokyoGhoul_CLIP4613_834px_48fps",
        "clip_id": "CLIP_4613",
        "franchise": "TOKYO_GHOUL",
        "scenario": "native_24_to_48",
        "start_frame": 8,
        "n_src_frames": 48,
        "expected_frames_out": 95,
        "fps_out": 48,
        "motion_note": "834 px Extreme Motion (>= 400 px stress test)",
    },
    {
        "scene_id": "SCENE_04_TokyoGhoul_CLIP4514_HeldInfill_24fps",
        "clip_id": "CLIP_4514",
        "franchise": "TOKYO_GHOUL",
        "scenario": "held_frame_infill",
        "start_frame": 0,
        "n_src_frames": 48,
        "expected_frames_out": 48,
        "fps_out": 24,
        "mse_threshold": 2.0,
        "motion_note": "Real anime on-2s/on-3s held-slot infill (24 fps)",
    },
)

# Exact 18 chronological methods (exact names locked in Wave 11 pkg#246)
METHODS: Tuple[dict, ...] = (
    {
        "method_id": "01_RIFE_Pretrained_v426_Scale10",
        "family": "Baseline (RIFE Pretrained)",
        "kind": "rife_ifnet",
        "scale_mode": "1.0",
        "ckpt_rel": "06_CHECKPOINTS/pretrained/flownet.pkl",
        "description": "RIFE v4.26 Pretrained (IFNet_HDv3) standar scale=1.0 [8,4,2,1,1].",
    },
    {
        "method_id": "02_RIFE_Pretrained_v426_Scale05",
        "family": "Baseline (RIFE Pretrained)",
        "kind": "rife_ifnet",
        "scale_mode": "0.5",
        "ckpt_rel": "06_CHECKPOINTS/pretrained/flownet.pkl",
        "description": "RIFE v4.26 Pretrained (IFNet_HDv3) skala kasar scale=0.5 [16,8,4,2,1].",
    },
    {
        "method_id": "03_RIFE_Pretrained_AdaptiveRouting",
        "family": "Baseline (RIFE Pretrained + Routing)",
        "kind": "rife_ifnet",
        "scale_mode": "adaptive",
        "ckpt_rel": "06_CHECKPOINTS/pretrained/flownet.pkl",
        "description": "RIFE v4.26 Pretrained + routing input-only Train-calibrated (tau=130.512 px, s=0.5 jika >= tau else s=1.0).",
    },
    {
        "method_id": "04_Gen1_LocalSanity_Initial",
        "family": "Gen 1 (RIFE Fine-Tuning v1)",
        "kind": "rife_ifnet",
        "scale_mode": "1.0",
        "ckpt_rel": "06_CHECKPOINTS/_arsip_v1/local_sanity/best/flownet.pkl",
        "description": "Uji kewarasan lokal awal Gen 1 pada patch 384x384.",
    },
    {
        "method_id": "05_Gen1_Pilot_Tier1_DiffLR_2e5",
        "family": "Gen 1 (RIFE Fine-Tuning v1)",
        "kind": "rife_ifnet",
        "scale_mode": "1.0",
        "ckpt_rel": "06_CHECKPOINTS/_arsip_v1/pilot_t1_lr2e5/best_hm_lpips/flownet.pkl",
        "description": "Pilot Gen 1 Tier 1: differential learning rate (lr=2e-5).",
    },
    {
        "method_id": "06_Gen1_Pilot_Tier2_Edge05",
        "family": "Gen 1 (RIFE Fine-Tuning v1)",
        "kind": "rife_ifnet",
        "scale_mode": "1.0",
        "ckpt_rel": "06_CHECKPOINTS/_arsip_v1/pilot_t2_edge05/best_hm_lpips/flownet.pkl",
        "description": "Pilot Gen 1 Tier 2: penambahan Sobel edge loss (w=0.5).",
    },
    {
        "method_id": "07_Gen1_Pilot_Tier3_FreezeCoarse",
        "family": "Gen 1 (RIFE Fine-Tuning v1)",
        "kind": "rife_ifnet",
        "scale_mode": "1.0",
        "ckpt_rel": "06_CHECKPOINTS/_arsip_v1/pilot_t3_freeze/best_hm_lpips/flownet.pkl",
        "description": "Pilot Gen 1 Tier 3: membekukan blok aliran kasar IFNet.",
    },
    {
        "method_id": "08_Gen1_Pilot_B2_LapCensusMask",
        "family": "Gen 1 (RIFE Fine-Tuning v1)",
        "kind": "rife_ifnet",
        "scale_mode": "1.0",
        "ckpt_rel": "06_CHECKPOINTS/_arsip_v1/pilot_b2_lap_census_mask/best_hm_lpips/flownet.pkl",
        "description": "Pilot Gen 1 B2: Laplacian + Census + occlusion mask.",
    },
    {
        "method_id": "09_Gen1_Pilot_C4_AlexLapAnchorHP3",
        "family": "Gen 1 (RIFE Fine-Tuning v1)",
        "kind": "rife_ifnet",
        "scale_mode": "1.0",
        "ckpt_rel": "06_CHECKPOINTS/_arsip_v1/pilot_c4_alex_hp3_hinge/best_hm_lpips/flownet.pkl",
        "description": "Pilot Gen 1 C4: LPIPS-Alex + Laplacian + Anchor hinge loss (hp3).",
    },
    {
        "method_id": "10_Gen1_FullTrain_Colab_C4_50EpochBest",
        "family": "Gen 1 (Full Training Colab 50-Epoch)",
        "kind": "rife_ifnet",
        "scale_mode": "1.0",
        "ckpt_rel": "06_CHECKPOINTS/_arsip_v1/full_c4_v426/flownet.pkl",
        "description": "Full Training Colab Gen 1 50-Epoch terbaik (resep C4 pada dataset v1).",
    },
    {
        "method_id": "11_Gen1_NativeRIFE_512_Pilot",
        "family": "Gen 1 (Native 512 Pilot)",
        "kind": "rife_ifnet",
        "scale_mode": "1.0",
        "ckpt_rel": "08_VISUAL_COMPARISON/_arsip_v1/native_rife_pilot/ckpts/best_native/flownet.pkl",
        "description": "Pilot transisi Native RIFE pada crop 512x512.",
    },
    {
        "method_id": "12_Ext_GMFlow_AnimeRun_BlindSplat",
        "family": "External Diagnostic (Global Matching)",
        "kind": "gmflow_fp32_splat",
        "scale_mode": "fp32",
        "ckpt_rel": "06_CHECKPOINTS/flow_teachers/20000_gmflow-animerun-v2-ft.safetensors",
        "description": "Pembanding eksternal GMFlow_AnimeRun (FP32) + Forward Softmax Splatting blind tanpa head.",
    },
    {
        "method_id": "13_Ext_RAFT_AnimeRun_BlindSplat_NoHead",
        "family": "External Diagnostic (RAFT Splat)",
        "kind": "raft_group",
        "subkind": "nohead",
        "ckpt_rel": "06_CHECKPOINTS/flow_teachers/20000_raft-animerun-v2-ft_again.safetensors",
        "description": "Pembanding eksternal RAFT_AnimeRun (FP16) + Forward Softmax Splatting blind tanpa head.",
    },
    {
        "method_id": "14_Ext_G2_RAFT_Splat_FeatUNet_O0",
        "family": "External Diagnostic (RAFT Splat + UNet)",
        "kind": "raft_group",
        "subkind": "g2_o0",
        "ckpt_rel": "08_VISUAL_COMPARISON/stage_c_pilot/pilot_12runs_ema_heads.pt",
        "run_key": "G2_raft_splat_feat_unet__seed42",
        "description": "Pilot C1 G2: RAFT_AnimeRun beku + 8ch Feature+RGB Softmax Splatting + SynthesisUNet (resep O0).",
    },
    {
        "method_id": "15_Ext_G1b_RAFT_Splat_FlowUNet_O1",
        "family": "External Diagnostic (RAFT Splat + UNet)",
        "kind": "raft_group",
        "subkind": "g1b_o1",
        "ckpt_rel": "08_VISUAL_COMPARISON/stage_c2_rife_ablation/stage_c2_heads_5runs.pt",
        "run_key": "G1b_raft_splat_optfixed__seed42",
        "description": "Pilot C2 G1b: RAFT_AnimeRun beku + Softmax Splatting + SynthesisUNet resep O1 (flow/64, lambda_dists=0.5).",
    },
    {
        "method_id": "16_Gen2_R2_RIFE_s05_Frozen_RefineNet_O0",
        "family": "Gen 2 (RIFE + RefineNet)",
        "kind": "rife_refine_o0",
        "scale_mode": "0.5",
        "ckpt_rel": "08_VISUAL_COMPARISON/stage_c_pilot/pilot_12runs_ema_heads.pt",
        "run_key": "R2_s05_refinenet__seed42",
        "description": "Pilot C1 R2: IFNet scale=0.5 beku + ContextNet/Unet RefineNet resep O0 (unggul pada gerak ekstrem >=400 px).",
    },
    {
        "method_id": "17_Gen2_R1b_RIFE_s10_Frozen_RefineNet_O1",
        "family": "Gen 2 (RIFE + RefineNet)",
        "kind": "rife_refine_o1",
        "scale_mode": "1.0",
        "ckpt_rel": "08_VISUAL_COMPARISON/stage_c2_rife_ablation/stage_c2_heads_5runs.pt",
        "run_key": "R1b_s10_frozen_optfixed__seed42",
        "description": "Pilot C2 R1b: IFNet scale=1.0 beku + ContextNet/Unet RefineNet resep O1 (flow/64, std=1e-3, delayed EMA).",
    },
    {
        "method_id": "18_Gen2_MVP_R3_Adaptive_Joint_RIFE_O1",
        "family": "Gen 2 MVP (Adaptive Joint RIFE)",
        "kind": "rife_refine_o1",
        "scale_mode": "adaptive",
        "ckpt_rel": "08_VISUAL_COMPARISON/stage_c2_rife_ablation/stage_c2_heads_5runs.pt",
        "run_key": "R3_adaptive_joint_rife__seed1337",
        "description": "MVP Stage C2 R3 (seed median 1337): Adaptive Scale Routing (tau=130.512 px) + IFNet block2..4 fine-tuned + RefineNet O1.",
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def _hardlink_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _load_4_scenes(ffmpeg_exe: str, data_root: Path = ROOT) -> List[dict]:
    hdr = pd.read_csv(data_root / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv", keep_default_na=False).set_index("clip_id")
    loaded: List[dict] = []
    for sc in SCENES:
        cid = sc["clip_id"]
        cm = hdr.loc[cid]
        frames = _decode_contiguous_bt709_local(
            ffmpeg_exe=ffmpeg_exe,
            video_path=data_root / cm["path"],
            start_idx=int(sc["start_frame"]),
            n_frames=int(sc["n_src_frames"]),
            width=int(cm["width"]),
            height=int(cm["height"]),
            color_range_tag=str(cm["color_range"]),
        )
        entry = dict(sc)
        entry["video_rel_path"] = str(cm["path"])
        entry["color_policy"] = str(cm["color_policy"])
        entry["color_range"] = str(cm["color_range"])
        entry["width"] = int(cm["width"])
        entry["height"] = int(cm["height"])
        entry["frames_u8"] = frames
        if sc["scenario"] == "held_frame_infill":
            uniq = unique_frame_indices(frames, mse_threshold=float(sc["mse_threshold"]))
            plan = held_slot_plan(len(frames), uniq)
            entry["unique_index"] = uniq
            entry["plan"] = plan
            entry["n_unique_frames"] = int(len(uniq))
            entry["n_fillable_held_slots"] = int(len(plan))
        loaded.append(entry)
        extra = f", filled_slots={entry.get('n_fillable_held_slots')}" if sc["scenario"] == "held_frame_infill" else ""
        print(f"  [Scene] Decoded {sc['scene_id']} ({cid}, {frames.shape}{extra})", flush=True)
    return loaded


@torch.no_grad()
def _synthesize_scene_from_pair_fn(
    sc: dict,
    pair_fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    device: torch.device,
) -> np.ndarray:
    src = sc["frames_u8"]

    def _interp_u8(fa_u8: np.ndarray, fc_u8: np.ndarray, t_v: float) -> np.ndarray:
        ta = torch.from_numpy(fa_u8.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        tc = torch.from_numpy(fc_u8.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        pred = pair_fn(ta, tc, float(t_v))
        out = (pred[0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        del ta, tc, pred
        return out

    if sc["scenario"] == "native_24_to_48":
        seq = [src[0]]
        for j in range(src.shape[0] - 1):
            seq.append(_interp_u8(src[j], src[j + 1], 0.5))
            seq.append(src[j + 1])
        return np.stack(seq, axis=0)

    fills = make_held_fills(src, sc["plan"], _interp_u8)
    return fill_held_slots(src, sc["plan"], fills)


def _encode_and_link_video(
    frames_u8: np.ndarray,
    sc: dict,
    method_id: str,
    out_root: Path,
    ffmpeg_exe: str,
    ffprobe_exe: str,
    crf: int = 10,
    data_root: Path = ROOT,
) -> dict:
    scene_id = sc["scene_id"]
    fps = int(sc["fps_out"])
    by_clip_path = out_root / "BY_CLIP_SAME_SCENE" / scene_id / f"{method_id}.mp4"
    by_method_path = out_root / "BY_METHOD" / method_id / f"{method_id}__{scene_id}.mp4"
    by_clip_path.parent.mkdir(parents=True, exist_ok=True)
    by_method_path.parent.mkdir(parents=True, exist_ok=True)

    _encode_mp4(frames_u8, by_clip_path, fps=fps, crf=crf, ffmpeg=ffmpeg_exe)
    got_frames = _probe_frame_count(by_clip_path, ffprobe_exe)
    exp_frames = int(sc["expected_frames_out"])
    assert got_frames == exp_frames, f"Frame mismatch {by_clip_path.name}: {got_frames} != {exp_frames}"
    link_mode = _hardlink_or_copy(by_clip_path, by_method_path)
    return {
        "scene_id": scene_id,
        "method_id": method_id,
        "frames": int(got_frames),
        "fps": fps,
        "size_bytes": int(by_clip_path.stat().st_size),
        "sha256_16": _sha256_file(by_clip_path)[:16],
        "link_mode": link_mode,
        "by_clip_rel": by_clip_path.relative_to(data_root).as_posix() if by_clip_path.is_relative_to(data_root) else by_clip_path.as_posix(),
        "by_method_rel": by_method_path.relative_to(data_root).as_posix() if by_method_path.is_relative_to(data_root) else by_method_path.as_posix(),
    }


def _make_rife_ifnet_pair_fn(flownet: nn.Module, scale_mode: str, tau_route: float, probe_fn: Callable) -> Callable:
    def _fn(a: torch.Tensor, c: torch.Tensor, t_v: float) -> torch.Tensor:
        _, _, h, w = a.shape
        if scale_mode == "adaptive":
            use_s05 = bool(float(probe_fn(flownet, a, c).item()) >= tau_route)
        else:
            use_s05 = scale_mode == "0.5"
        pf = PAD_FACTOR_05 if use_s05 else PAD_FACTOR_10
        sl = list(SCALE_05_LIST if use_s05 else SCALE_10_LIST)
        ap, _, _ = pad_to_factor(a, pf)
        cp, _, _ = pad_to_factor(c, pf)
        tt = torch.full((1, 1, 1, 1), float(t_v), device=a.device, dtype=a.dtype)
        _, _, mg = flownet(torch.cat([ap, cp], dim=1), timestep=tt, scale_list=sl)
        return mg[4][:, :, :h, :w].clamp(0.0, 1.0)

    return _fn


def _write_index_markdown(manifest: dict, out_md: Path) -> None:
    n_m = len(manifest["methods"])
    lines: List[str] = []
    lines.append("# Katalog Video Semua Metode VFI Animasi 2D (Kronologis Awal → Kini)")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{manifest['timestamp_utc']}` | **Encoding:** `libx264 crf={manifest['crf']} yuv420p` (decode sumber `BT.709` eksplisit)")
    lines.append(f"- **Jumlah Metode:** `{n_m}` | **Jumlah Adegan Acuan:** `{len(manifest['scenes'])}` | **Total Video:** `{len(manifest['videos'])}` di `BY_CLIP_SAME_SCENE/` + `{len(manifest['videos'])}` (*hardlink*) di `BY_METHOD/`")
    lines.append("")
    lines.append("## Cara Menonton (Tampilan Siap Presentasi Dosen)")
    lines.append("")
    lines.append(f"1. **`BY_CLIP_SAME_SCENE/`** — 4 folder adegan identik, masing-masing berisi video `01_...mp4` s.d. `{n_m:02d}_...mp4` sehingga tinggal klik urut untuk membandingkan evolusi metode pada adegan yang sama persis.")
    lines.append(f"2. **`BY_METHOD/`** — {n_m} folder per nama metode, masing-masing berisi keempat adegan (`SCENE_01..SCENE_04`).")
    lines.append("3. **`Frame generate by methode/`** — Ekspor **1 frame sintesis terbaik** (`1920×1080` PNG, timestamp persis sama) dari seluruh metode beserta referensi `Frame A`/`Frame C` dan panel zoom `99_PANEL_ZOOM_PERBANDINGAN_18_METODE.png` (lihat [README_FRAME_TERPILIH.md](Frame%20generate%20by%20methode/README_FRAME_TERPILIH.md)), ditambah 4 panel zoom lintas seluruh adegan (`Chainsaw Man`, `Fire Force`, `Tokyo Ghoul 834 px`, dan `Tokyo Ghoul Held-Infill`) di **`Frame generate by methode/Panel_Zoom_4_Adegan/`** (diperbarui otomatis via `python -B scripts/08c_extract_best_comparison_frame_by_method.py`).")
    lines.append("4. **Penjelasan Metode, Rumus Matematis & Referensi (Siap Presentasi Dosen):** lihat [PENJELASAN_METODE_RUMUS_DAN_REFERENSI.md](PENJELASAN_METODE_RUMUS_DAN_REFERENSI.md) untuk uraian tiap metode `01`–`18` (+ `19`), rumus beserta arti simbol, serta daftar pustaka jurnal *peer-reviewed* terverifikasi.")
    lines.append("")
    lines.append("## 4 Adegan Acuan (100% Val SDR `1080p`, 0 Kebocoran Test)")
    lines.append("")
    lines.append("| Scene Folder | Clip ID | Franchise | Skenario | Output | Catatan Gerak |")
    lines.append("|---|---|---|---|---|---|")
    for sc in manifest["scenes"]:
        lines.append(
            f"| `{sc['scene_id']}` | `{sc['clip_id']}` | `{sc['franchise']}` | `{sc['scenario']}` | "
            f"`{sc['expected_frames_out']} fr @ {sc['fps_out']} fps` | {sc['motion_note']} |"
        )
    lines.append("")
    lines.append("## Daftar Kronologis Metode")
    lines.append("")
    lines.append("| # | Nama Metode | Kelompok | Sumber Checkpoint | Deskripsi Ringkas |")
    lines.append("|---:|---|---|---|---|")
    for idx, m in enumerate(manifest["methods"], start=1):
        lines.append(f"| {idx:02d} | `{m['method_id']}` | {m['family']} | `{m['ckpt_rel']}` | {m['description']} |")
    lines.append("")
    lines.append("## Menambahkan Hasil *Full Training* Colab `R3` (Pagi Nanti)")
    lines.append("")
    lines.append("Setelah `best_hm_lpips.pt` dari Colab selesai diunduh, jalankan satu perintah ini untuk menambahkan metode `19_Gen2_FullTrain_Colab_R3_Adaptive_Joint_RIFE` tanpa merender ulang metode `01..18`:")
    lines.append("```powershell")
    lines.append('python -B scripts/08b_build_all_methods_video_showcase.py --append-colab-r3-ckpt "<path_ke_best_hm_lpips.pt>"')
    lines.append("```")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def _render_raft_group_methods(
    raft_methods: Sequence[dict],
    scenes: Sequence[dict],
    out_root: Path,
    ffmpeg_exe: str,
    ffprobe_exe: str,
    device: torch.device,
    crf: int,
    reuse: bool,
    data_root: Path = ROOT,
) -> List[dict]:
    """Compute RAFT_AnimeRun flow ONCE per frame pair and synthesize 13 (nohead), 14 (G2 O0), 15 (G1b O1) together!"""
    # Check if all 3 x 4 videos already exist
    records: List[dict] = []
    todo_methods = []
    for m in raft_methods:
        mid = m["method_id"]
        if reuse and all((out_root / "BY_CLIP_SAME_SCENE" / sc["scene_id"] / f"{mid}.mp4").is_file() for sc in scenes):
            for sc in scenes:
                bc = out_root / "BY_CLIP_SAME_SCENE" / sc["scene_id"] / f"{mid}.mp4"
                bm = out_root / "BY_METHOD" / mid / f"{mid}__{sc['scene_id']}.mp4"
                lm = "existing" if bm.is_file() else _hardlink_or_copy(bc, bm)
                records.append(
                    {
                        "scene_id": sc["scene_id"],
                        "method_id": mid,
                        "frames": _probe_frame_count(bc, ffprobe_exe),
                        "fps": int(sc["fps_out"]),
                        "size_bytes": int(bc.stat().st_size),
                        "sha256_16": _sha256_file(bc)[:16],
                        "link_mode": lm,
                        "by_clip_rel": bc.relative_to(data_root).as_posix() if bc.is_relative_to(data_root) else bc.as_posix(),
                        "by_method_rel": bm.relative_to(data_root).as_posix() if bm.is_relative_to(data_root) else bm.as_posix(),
                    }
                )
            print(f"  [Skip] Already rendered {mid}", flush=True)
        else:
            todo_methods.append(m)

    if not todo_methods:
        return records

    st_mod = _lazy_stage_imports(data_root)
    load_teacher = st_mod["load_teacher"]
    RaftSplatO1Wrapper = st_mod["RaftSplatO1Wrapper"]
    _raft_flow_pair_576x1024_1080px = st_mod["_raft_flow_pair_576x1024_1080px"]

    _reset_gpu()
    _, raft_mod = load_teacher("RAFT_AnimeRun", data_root / "06_CHECKPOINTS" / "flow_teachers", flow_hw=FLOW_HW)
    for p in raft_mod.parameters():
        p.requires_grad = False
    raft_mod.eval()

    # Load G2 O0 & G1b O1 heads onto GPU
    g2_mod = None
    g1b_mod = None
    for m in todo_methods:
        if m["subkind"] == "g2_o0":
            b1 = torch.load(data_root / m["ckpt_rel"], map_location="cpu", weights_only=False)
            g2_mod = RaftSplatSynthesisNet(nn.Identity(), splat_mode="feature_rgb", feat_ch=SYNTH_FEAT_CH, base=SYNTH_BASE).to(device).eval()
            sd = {k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype) for k, v in b1["runs"][m["run_key"]]["head_state_dict_fp16"].items()}
            g2_mod.load_state_dict(sd, strict=False)
            del b1
        elif m["subkind"] == "g1b_o1":
            b2 = torch.load(data_root / m["ckpt_rel"], map_location="cpu", weights_only=False)
            g1b_mod = RaftSplatO1Wrapper(None, base=SYNTH_BASE, flow_div=O1_FLOW_DIV, init_std=O1_INIT_STD).to(device).eval()
            sd = {k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype) for k, v in b2["runs"][m["run_key"]]["state_dict_fp16"].items()}
            g1b_mod.load_state_dict(sd, strict=False)
            del b2

    for sc in scenes:
        src = sc["frames_u8"]
        if sc["scenario"] == "native_24_to_48":
            pairs = [(j, j + 1, 0.5) for j in range(src.shape[0] - 1)]
        else:
            pairs = [(p["idx_a"], p["idx_c"], float(p["t"])) for p in sc["plan"]]

        out_bufs: Dict[str, List[np.ndarray]] = {m["method_id"]: [] for m in todo_methods}
        with torch.inference_mode():
            for ia, ic, tv in pairs:
                a = torch.from_numpy(src[ia].copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
                c = torch.from_numpy(src[ic].copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
                _, _, h, w = a.shape
                fac_r, fca_r = _raft_flow_pair_576x1024_1080px(raft_mod, a, c, iters=20)
                fac_1 = F.interpolate(fac_r, size=(h, w), mode="bilinear", align_corners=False)
                fca_1 = F.interpolate(fca_r, size=(h, w), mode="bilinear", align_corners=False)
                fac_1 = torch.stack([fac_1[:, 0] * (w / float(FLOW_HW[1])), fac_1[:, 1] * (h / float(FLOW_HW[0]))], dim=1)
                fca_1 = torch.stack([fca_1[:, 0] * (w / float(FLOW_HW[1])), fca_1[:, 1] * (h / float(FLOW_HW[0]))], dim=1)

                z_a, z_c = blind_importance_z(a, c, fac_1, fca_1)
                sp_rgb, den = softmax_splat_bidir(a, c, fac_1, fca_1, z_a, z_c, tv)
                lin = (1.0 - tv) * a + tv * c
                base_splat = torch.where(den >= 1e-5, sp_rgb, lin).clamp(0.0, 1.0)

                for m in todo_methods:
                    sk = m["subkind"]
                    if sk == "nohead":
                        pred = base_splat
                    elif sk == "g2_o0":
                        assert g2_mod is not None
                        fa = g2_mod.feat_enc(a)
                        fc = g2_mod.feat_enc(c)
                        sp_f, _ = softmax_splat_bidir(fa, fc, fac_1, fca_1, z_a, z_c, tv)
                        inp = torch.cat([a, c, base_splat, den.clamp(0.0, 1.0), sp_f, fac_1, fca_1], dim=1)
                        pred = torch.clamp(base_splat + g2_mod.synth(inp), 0.0, 1.0)
                        del fa, fc, sp_f, inp
                    elif sk == "g1b_o1":
                        assert g1b_mod is not None
                        inp = torch.cat([a, c, base_splat, den.clamp(0.0, 1.0), fac_1 / O1_FLOW_DIV, fca_1 / O1_FLOW_DIV], dim=1)
                        pred = torch.clamp(base_splat + g1b_mod.inner.synth(inp), 0.0, 1.0)
                        del inp
                    else:
                        raise ValueError(sk)
                    out_bufs[m["method_id"]].append(
                        (pred[0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                    )
                del a, c, fac_r, fca_r, fac_1, fca_1, z_a, z_c, sp_rgb, den, lin, base_splat

        # Assemble & encode in parallel threads (CPU ffmpeg)
        def _pack_one(m_item: dict) -> dict:
            mid = m_item["method_id"]
            interp_frames = out_bufs[mid]
            if sc["scenario"] == "native_24_to_48":
                seq = [src[0]]
                for j, f_mid in enumerate(interp_frames):
                    seq.append(f_mid)
                    seq.append(src[j + 1])
                arr = np.stack(seq, axis=0)
            else:
                arr = fill_held_slots(src, sc["plan"], np.stack(interp_frames, axis=0))
            return _encode_and_link_video(arr, sc, mid, out_root, ffmpeg_exe, ffprobe_exe, crf=crf, data_root=data_root)

        with ThreadPoolExecutor(max_workers=3) as epool:
            res_sc = list(epool.map(_pack_one, todo_methods))
        records.extend(res_sc)
        del out_bufs
        print(f"  [RAFT Group x{len(todo_methods)}] Encoded {sc['scene_id']}", flush=True)

    del raft_mod, g2_mod, g1b_mod
    _reset_gpu()
    return records


def _render_single_method_all_scenes(
    m: dict,
    scenes: Sequence[dict],
    out_root: Path,
    ffmpeg_exe: str,
    ffprobe_exe: str,
    device: torch.device,
    tau_route: float,
    crf: int,
    reuse: bool,
    colab_ckpt_override: Optional[Path] = None,
    data_root: Path = ROOT,
) -> List[dict]:
    mid = m["method_id"]
    if reuse and all((out_root / "BY_CLIP_SAME_SCENE" / sc["scene_id"] / f"{mid}.mp4").is_file() for sc in scenes):
        recs = []
        for sc in scenes:
            bc = out_root / "BY_CLIP_SAME_SCENE" / sc["scene_id"] / f"{mid}.mp4"
            bm = out_root / "BY_METHOD" / mid / f"{mid}__{sc['scene_id']}.mp4"
            lm = "existing" if bm.is_file() else _hardlink_or_copy(bc, bm)
            recs.append(
                {
                    "scene_id": sc["scene_id"],
                    "method_id": mid,
                    "frames": _probe_frame_count(bc, ffprobe_exe),
                    "fps": int(sc["fps_out"]),
                    "size_bytes": int(bc.stat().st_size),
                    "sha256_16": _sha256_file(bc)[:16],
                    "link_mode": lm,
                    "by_clip_rel": bc.relative_to(data_root).as_posix() if bc.is_relative_to(data_root) else bc.as_posix(),
                    "by_method_rel": bm.relative_to(data_root).as_posix() if bm.is_relative_to(data_root) else bm.as_posix(),
                }
            )
        print(f"  [Skip] Already rendered {mid}", flush=True)
        return recs

    t0 = time.time()
    _reset_gpu()
    from model import warplayer
    warplayer.device = device
    warplayer.backwarp_tenGrid.clear()

    kind = m["kind"]
    cleanup_objs: List[object] = []
    pre_dir = data_root / "06_CHECKPOINTS" / "pretrained"

    if kind == "colab_r3_export":
        assert colab_ckpt_override is not None and colab_ckpt_override.is_file()
        r3lib = importlib.import_module("scripts.05_train_rife_v2_r3")
        pre_fn = r3lib.load_backbone(pre_dir / "flownet.pkl", device)
        blob = torch.load(colab_ckpt_override, map_location="cpu", weights_only=True)
        sd_raw = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        tau_c = float(blob.get("tau_route", tau_route)) if isinstance(blob, dict) else tau_route
        mod = r3lib.RifeRefineO1Wrapper(pre_fn, "adaptive", tau_c, joint_fine=True).to(device).eval()
        sd = {k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype) for k, v in sd_raw.items()}
        mod.load_state_dict(sd, strict=True)
        del blob
        cleanup_objs.extend([pre_fn, mod])

        def pair_fn(a: torch.Tensor, c: torch.Tensor, t_v: float) -> torch.Tensor:
            routed = bool(float(r3lib.rife_coarse_flow_p95(mod.flownet, a, c).item()) >= tau_c)
            tt = torch.full((a.shape[0], 1, 1, 1), float(t_v), device=a.device, dtype=a.dtype)
            return mod._run_fixed_scale(a, c, tt, routed).clamp(0.0, 1.0)

    elif kind == "rife_ifnet":
        r3lib = importlib.import_module("scripts.05_train_rife_v2_r3")
        ckpt_p = data_root / m["ckpt_rel"]
        flownet = load_rife_flownet(ckpt_p.parent, device).eval()
        pair_fn = _make_rife_ifnet_pair_fn(flownet, m["scale_mode"], tau_route, r3lib.rife_coarse_flow_p95)
        cleanup_objs.append(flownet)
    elif kind == "gmflow_fp32_splat":
        st_mod = _lazy_stage_imports(data_root)
        bidir_fn, tmod = st_mod["load_teacher"]("GMFlow_AnimeRun", data_root / "06_CHECKPOINTS" / "flow_teachers", flow_hw=FLOW_HW)
        for p in tmod.parameters():
            p.requires_grad = False
        tmod.eval()
        cleanup_objs.append(tmod)

        def pair_fn(a: torch.Tensor, c: torch.Tensor, t_v: float) -> torch.Tensor:
            pred, _ = st_mod["blind_softmax_splat_interpolate"](a, c, t_v, bidir_fn, autocast_dtype=torch.float32)
            return pred

    elif kind == "rife_refine_o0":
        pre_fn = load_rife_flownet(pre_dir, device).eval()
        b1 = torch.load(data_root / m["ckpt_rel"], map_location="cpu", weights_only=False)
        mod = RifeFrozenWithRefineNet(pre_fn, scale=m["scale_mode"]).to(device).eval()
        sd = {k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype) for k, v in b1["runs"][m["run_key"]]["head_state_dict_fp16"].items()}
        mod.load_state_dict(sd, strict=False)
        del b1
        cleanup_objs.extend([pre_fn, mod])

        def pair_fn(a: torch.Tensor, c: torch.Tensor, t_v: float) -> torch.Tensor:
            return mod(a, c, timestep=t_v)

    elif kind == "rife_refine_o1":
        st_mod = _lazy_stage_imports(data_root)
        pre_fn = load_rife_flownet(pre_dir, device).eval()
        b2 = torch.load(data_root / m["ckpt_rel"], map_location="cpu", weights_only=False)
        is_joint = m["scale_mode"] == "adaptive"
        mod = st_mod["RifeRefineO1Wrapper"](
            pre_fn, scale_mode=m["scale_mode"], tau_route=tau_route if is_joint else None,
            joint_fine=is_joint, flow_div=O1_FLOW_DIV, init_std=O1_INIT_STD,
        ).to(device).eval()
        sd = {k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype) for k, v in b2["runs"][m["run_key"]]["state_dict_fp16"].items()}
        mod.load_state_dict(sd, strict=False)
        del b2
        cleanup_objs.extend([pre_fn, mod])

        def pair_fn(a: torch.Tensor, c: torch.Tensor, t_v: float) -> torch.Tensor:
            return mod(a, c, timestep=t_v)

    else:
        raise ValueError(f"Unknown method kind: {kind}")

    recs: List[dict] = []
    # Synthesize each scene on GPU and hand off ffmpeg encode to background thread
    with ThreadPoolExecutor(max_workers=2) as enc_pool:
        futs = []
        for sc in scenes:
            arr = _synthesize_scene_from_pair_fn(sc, pair_fn, device)
            futs.append(enc_pool.submit(_encode_and_link_video, arr, sc, mid, out_root, ffmpeg_exe, ffprobe_exe, crf, data_root))
        for fut in futs:
            recs.append(fut.result())

    for obj in cleanup_objs:
        del obj
    cleanup_objs.clear()
    _reset_gpu()
    print(f"  [Done] {mid} (4 scenes in {time.time() - t0:.1f}s)", flush=True)
    return recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 18-method chronological Video Showcase (cross-OS Windows/Linux Colab)")
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Project/evaluation root containing 02_CLIPS_APPROVED, 06_CHECKPOINTS, 08_VISUAL_COMPARISON, 09_FIGURES")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override showcase output directory (default: <data-root>/08_VISUAL_COMPARISON/ALL_METHODS_VIDEO_SHOWCASE)")
    parser.add_argument("--crf", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--append-colab-r3-ckpt",
        type=Path,
        default=None,
        help="Optional path to Colab `best_hm_lpips.pt` to append method 19 without re-rendering 01..18",
    )
    args = parser.parse_args()

    t_all = time.time()
    data_root = args.data_root.resolve()
    out_dir = (args.out_dir or (data_root / "08_VISUAL_COMPARISON" / "ALL_METHODS_VIDEO_SHOWCASE")).resolve()

    config.set_seed(config.SEED, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ffmpeg_exe = _resolve_exe("ffmpeg")
    ffprobe_exe = _resolve_exe("ffprobe")

    # Load verified Train-only tau_route from Stage C2 summary (fallback locked 130.512 px)
    c2_sum_path = data_root / "08_VISUAL_COMPARISON" / "stage_c2_rife_ablation" / "stage_c2_summary.json"
    if c2_sum_path.is_file():
        c2_sum = json.loads(c2_sum_path.read_text(encoding="utf-8"))
        tau_route = float(c2_sum["substage0_clean_pool_and_routing"]["routing_calibration"]["tau_route_px"])
    else:
        tau_route = 130.512

    print(f"Building All-Methods Video Showcase on {device} | data_root={data_root} | tau_route={tau_route:.3f} px | crf={args.crf}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = _load_4_scenes(ffmpeg_exe, data_root=data_root)

    reuse = not args.no_resume
    all_methods: List[dict] = [dict(m) for m in METHODS]
    if args.append_colab_r3_ckpt is not None:
        cp = args.append_colab_r3_ckpt.resolve()
        if not cp.is_file():
            raise FileNotFoundError(f"Colab R3 checkpoint not found: {cp}")
        meta_blob = torch.load(cp, map_location="cpu", weights_only=True)
        ep_tag = f"Epoch {int(meta_blob['epoch'])}" if isinstance(meta_blob, dict) and "epoch" in meta_blob else "Full Training"
        del meta_blob
        try:
            rel_s = cp.relative_to(data_root).as_posix()
        except ValueError:
            rel_s = str(cp)
        all_methods.append(
            {
                "method_id": "19_Gen2_FullTrain_Colab_R3_Adaptive_Joint_RIFE",
                "family": "Gen 2 Full Training (Colab R3)",
                "kind": "colab_r3_export",
                "scale_mode": "adaptive",
                "ckpt_rel": rel_s,
                "description": f"Full Training Colab R3 Adaptive Joint RIFE ({ep_tag} terbaik) pada 44.590 crop SDR v2 bersih.",
            }
        )

    video_records: List[dict] = []
    raft_group = [m for m in all_methods if m["kind"] == "raft_group"]
    other_methods = [m for m in all_methods if m["kind"] != "raft_group"]

    for m in other_methods:
        ov = args.append_colab_r3_ckpt.resolve() if m["kind"] == "colab_r3_export" else None
        recs = _render_single_method_all_scenes(
            m=m, scenes=scenes, out_root=out_dir, ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe,
            device=device, tau_route=tau_route, crf=args.crf, reuse=reuse, colab_ckpt_override=ov, data_root=data_root,
        )
        video_records.extend(recs)

    if raft_group:
        recs_raft = _render_raft_group_methods(
            raft_methods=raft_group, scenes=scenes, out_root=out_dir,
            ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe, device=device, crf=args.crf, reuse=reuse, data_root=data_root,
        )
        video_records.extend(recs_raft)

    # Sort deterministically by (scene_id, method_id)
    video_records.sort(key=lambda r: (r["scene_id"], r["method_id"]))

    # Strip numpy frames before serializing scene metadata
    scenes_meta = [
        {k: v for k, v in sc.items() if k not in ("frames_u8", "unique_index", "plan")}
        for sc in scenes
    ]
    manifest = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t_all, 2),
        "crf": int(args.crf),
        "tau_route_px": tau_route,
        "cudnn_deterministic": True,
        "n_methods": int(len(all_methods)),
        "n_scenes": int(len(scenes_meta)),
        "n_videos_by_clip": int(len(video_records)),
        "n_videos_by_method": int(len(video_records)),
        "scenes": scenes_meta,
        "methods": all_methods,
        "videos": video_records,
    }
    man_path = out_dir / "showcase_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_index_markdown(manifest, out_dir / "INDEX_SEMUA_METODE.md")
    print(
        f"\nSHOWCASE_COMPLETE in {manifest['elapsed_sec']:.1f}s | "
        f"{manifest['n_methods']} methods x {manifest['n_scenes']} scenes = "
        f"{manifest['n_videos_by_clip']} (+{manifest['n_videos_by_method']} linked) MP4s -> {man_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
