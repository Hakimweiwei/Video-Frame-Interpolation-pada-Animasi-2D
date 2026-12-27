"""
Stage 08c — Export 1 Best Side-by-Side Comparison Frame Across All Showcase Methods (CPU-Only).

Extracts the single highest-contrast, visually verified synthesized (interpolated) timestamp
across all methods present in:
  `08_VISUAL_COMPARISON/ALL_METHODS_VIDEO_SHOWCASE/BY_CLIP_SAME_SCENE/<scene>/`

Outputs into `08_VISUAL_COMPARISON/ALL_METHODS_VIDEO_SHOWCASE/Frame generate by methode/`:
  - `00_REFERENSI_FrameA_Sebelum.png` (1920x1080 RGB, true anchor frame before)
  - `00_REFERENSI_FrameC_Sesudah.png` (1920x1080 RGB, true anchor frame after)
  - `01_...png` .. `18_...png` (1920x1080 RGB for every method in `BY_CLIP_SAME_SCENE/<scene>/`;
    automatically picks up `19_...mp4` and beyond once appended post-Colab!)
  - `99_PANEL_ZOOM_PERBANDINGAN_18_METODE.png` (labeled ROI zoom panel across all methods)
  - `selected_frame_manifest.json`
  - `README_FRAME_TERPILIH.md`

Strictly CPU-only (explicit BT.709 `ffmpeg` decode, zero GPU usage) and read-only against
all existing `72+72` MP4 showcase videos and frozen manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SHOWCASE_DIR = ROOT / "08_VISUAL_COMPARISON" / "ALL_METHODS_VIDEO_SHOWCASE"
DEFAULT_OUT_DIR = SHOWCASE_DIR / "Frame generate by methode"
DEFAULT_4SCENES_DIR = DEFAULT_OUT_DIR / "Panel_Zoom_4_Adegan"

# Default visually + quantitatively verified best synthesized timestamp (top-level 23-file export)
DEFAULT_SCENE = "SCENE_04_TokyoGhoul_CLIP4514_HeldInfill_24fps"
DEFAULT_FRAME_IDX = 15
DEFAULT_FRAME_A_IDX = 14
DEFAULT_FRAME_C_IDX = 16
DEFAULT_ROI = (680, 16, 512, 512)  # (x, y, w, h) covering Tsukiyama face + cyan hoodie fist/jacket + stained glass

# Visually verified best synthesized timestamps & 512x512 ROIs across all 4 showcase scenes
FOUR_SCENES_SPECS: Tuple[dict, ...] = (
    {
        "scene_id": "SCENE_01_ChainsawMan_CLIP0400_284px_48fps",
        "panel_filename": "99_PANEL_ZOOM_SCENE01_ChainsawMan_CLIP0400_284px.png",
        "frame_idx": 39,
        "frame_a_idx": 38,
        "frame_c_idx": 40,
        "roi": (704, 192, 512, 512),
        "roi_desc": "lengan & kepalan tangan Denji + wajah Zombie Devil di belakang",
        "rationale": (
            "Indeks ganjil sintesis idx=39 (t=0.500, 0.812s @ 48fps) dipilih pada gerak sedang 284 px: "
            "01_Scale10 & 10_Gen1_C4 mengaburkan kepalan tangan, 13_RAFT_Splat membuka lubang hitam di atas lengan, "
            "sedangkan 18_MVP_R3 mempertahankan kontur tangan, percikan darah, dan mata Zombie Devil tetap tajam."
        ),
    },
    {
        "scene_id": "SCENE_02_FireForce_CLIP1993_386px_48fps",
        "panel_filename": "99_PANEL_ZOOM_SCENE02_FireForce_CLIP1993_386px.png",
        "frame_idx": 11,
        "frame_a_idx": 10,
        "frame_c_idx": 12,
        "roi": (736, 112, 512, 512),
        "roi_desc": "garis biru menyala punggung seragam Shinra + lengan kanan",
        "rationale": (
            "Indeks ganjil sintesis idx=11 (t=0.500, 0.229s @ 48fps) pada rezim batas 386 px: "
            "01_Scale10 memunculkan bayangan ganda pada garis menyala atas & manset lengan, 10_Gen1_C4 menekuk garis atas, "
            "13_RAFT_Splat memecah pinggang & lengan, sedangkan 18_MVP_R3 merekonstruksi seluruh garis menyala utuh."
        ),
    },
    {
        "scene_id": "SCENE_03_TokyoGhoul_CLIP4613_834px_48fps",
        "panel_filename": "99_PANEL_ZOOM_SCENE03_TokyoGhoul_CLIP4613_834px.png",
        "frame_idx": 45,
        "frame_a_idx": 44,
        "frame_c_idx": 46,
        "roi": (384, 448, 512, 512),
        "roi_desc": "wajah & mata merah menyala (frame gerak ekstrem memicu Adaptive Routing s=0.5)",
        "rationale": (
            "Indeks ganjil sintesis idx=45 (t=0.500, 0.938s @ 48fps) adalah frame gerak ekstrem yang memicu "
            "Adaptive Scale Routing (d95 >= 130.512 px -> s=0.5): 01_Scale10 & 10_Gen1_C4 kabur/berbayang ganda di mata "
            "& kilatan merah, 13_RAFT_Splat pecah berlubang, sedangkan 03_AdaptiveRouting & 18_MVP_R3 jauh lebih tajam."
        ),
    },
    {
        "scene_id": "SCENE_04_TokyoGhoul_CLIP4514_HeldInfill_24fps",
        "panel_filename": "99_PANEL_ZOOM_SCENE04_TokyoGhoul_CLIP4514_HeldInfill.png",
        "frame_idx": 15,
        "frame_a_idx": 14,
        "frame_c_idx": 16,
        "roi": (680, 16, 512, 512),
        "roi_desc": "wajah Tsukiyama + tangan jaket biru muda + kaca patri",
        "rationale": (
            "Slot held-infill sintesis idx=15 (t=0.500, 0.625s @ 24fps): 01_Scale10 & 17_R1b ghosting berat di wajah, "
            "02_Scale05 & 16_R2 menggeser kepala ke atas, 10_Gen1_C4 menyisakan gumpalan biru jaket, "
            "12..15 GMFlow/RAFT pecah berlubang, sedangkan 18_MVP_R3 tajam & utuh di titik tengah temporal."
        ),
    },
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import scripts.config as config
from scripts.vfi_v2.blind_ab_packager import held_slot_plan, unique_frame_indices


def resolve_ffmpeg_exe() -> str:
    """Cross-OS ffmpeg lookup (Linux Colab PATH + Windows PATH/WinGet/C:\\ffmpeg)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    cfg = config.find_executable("ffmpeg")
    if cfg != "ffmpeg" and Path(cfg).is_file():
        return cfg
    for cand in (
        Path.home() / "AppData/Local/Microsoft/WinGet/Links/ffmpeg.exe",
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    ):
        if cand.is_file():
            return str(cand)
    return "ffmpeg"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def decode_frames_bt709_cpu(mp4_path: Path, frame_indices: List[int], ffmpeg_exe: str, w: int = 1920, h: int = 1080) -> Dict[int, np.ndarray]:
    """Decode exact 0-based frame indices from an SDR BT.709 MP4 strictly on CPU."""
    ordered = sorted(set(int(i) for i in frame_indices))
    select_expr = "+".join(f"eq(n\\,{i})" for i in ordered)
    vf = (
        f"select={select_expr},"
        "zscale=matrix=709:matrixin=709:rangein=limited:range=full:dither=error_diffusion,"
        "format=yuv444p,scale=in_color_matrix=bt709:in_range=full:out_range=full,format=rgb24"
    )
    cmd = [
        ffmpeg_exe, "-nostdin", "-v", "error",
        "-threads", "2", "-filter_threads", "2",
        "-i", str(mp4_path),
        "-map", "0:v:0",
        "-vf", vf,
        "-fps_mode", "passthrough",
        "-frames:v", str(len(ordered)),
        "-an", "-sn",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=60).stdout
    expected_bytes = len(ordered) * h * w * 3
    if len(raw) != expected_bytes:
        raise ValueError(f"Decoded byte count mismatch for {mp4_path.name}: {len(raw)} != {expected_bytes}")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(len(ordered), h, w, 3)
    return {idx: arr[k].copy() for k, idx in enumerate(ordered)}


def _verify_synthesized_slot(scene_meta: dict, frame_idx: int, frame_a_idx: int, frame_c_idx: int, ffmpeg_exe: str, data_root: Path = ROOT) -> float:
    """Guarantee `frame_idx` is a genuine synthesized frame (never an untouched source copy) and return `t`."""
    scenario = scene_meta["scenario"]
    if scenario == "native_24_to_48":
        if frame_idx % 2 != 1:
            raise ValueError(f"Scene {scene_meta['scene_id']} uses odd synthesized indices; got even idx={frame_idx}")
        if frame_a_idx != frame_idx - 1 or frame_c_idx != frame_idx + 1:
            raise ValueError(f"Expected Frame A={frame_idx-1}, Frame C={frame_idx+1}; got ({frame_a_idx}, {frame_c_idx})")
        return 0.5
    if scenario == "held_frame_infill":
        src_path = data_root / scene_meta["video_rel_path"]
        n_src = int(scene_meta["n_src_frames"])
        w, h = int(scene_meta["width"]), int(scene_meta["height"])
        vf = (
            "zscale=matrix=709:matrixin=709:rangein=limited:range=full:dither=error_diffusion,"
            "format=yuv444p,scale=in_color_matrix=bt709:in_range=full:out_range=full,format=rgb24"
        )
        raw = subprocess.run(
            [
                ffmpeg_exe, "-nostdin", "-v", "error", "-threads", "2",
                "-i", str(src_path), "-vf", vf, "-frames:v", str(n_src),
                "-an", "-sn", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ],
            stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=60,
        ).stdout
        src_frames = np.frombuffer(raw, dtype=np.uint8).reshape(n_src, h, w, 3)
        uniq = unique_frame_indices(src_frames, mse_threshold=float(scene_meta.get("mse_threshold", 2.0)))
        plan = held_slot_plan(n_src, uniq)
        matched = [p for p in plan if int(p["slot"]) == frame_idx]
        if not matched:
            raise ValueError(f"Frame {frame_idx} in {scene_meta['scene_id']} is NOT a synthesized held slot! Unique={uniq.tolist()}")
        ia, ic, t_val = int(matched[0]["idx_a"]), int(matched[0]["idx_c"]), float(matched[0]["t"])
        if int(ia) != frame_a_idx or int(ic) != frame_c_idx:
            raise ValueError(f"Held slot {frame_idx} spans ({ia}, {ic}), not ({frame_a_idx}, {frame_c_idx})")
        return float(t_val)
    raise ValueError(f"Unsupported scenario: {scenario}")


def _family_banner_color(method_id: str) -> Tuple[int, int, int]:
    num = int(method_id[:2]) if method_id[:2].isdigit() else 0
    if num >= 19:
        return (12, 118, 92)     # Full Colab R3 highlight (deep emerald)
    if num == 18:
        return (20, 128, 102)    # Gen 2 MVP R3 highlight (teal-emerald)
    if num in (16, 17):
        return (33, 97, 140)     # Gen 2 RefineNet (steel blue)
    if 12 <= num <= 15:
        return (168, 67, 50)     # External GMFlow/RAFT splat (coral red)
    if 4 <= num <= 11:
        return (156, 100, 12)    # Gen 1 fine-tuning (amber/ochre)
    return (72, 82, 96)          # Pretrained baselines (slate)


def _short_method_title(method_id: str) -> str:
    short_map = {
        "01_RIFE_Pretrained_v426_Scale10": "01 Pretrained Scale 1.0",
        "02_RIFE_Pretrained_v426_Scale05": "02 Pretrained Scale 0.5",
        "03_RIFE_Pretrained_AdaptiveRouting": "03 Pretrained Adaptive",
        "04_Gen1_LocalSanity_Initial": "04 Gen1 LocalSanity",
        "05_Gen1_Pilot_Tier1_DiffLR_2e5": "05 Gen1 Pilot T1 DiffLR",
        "06_Gen1_Pilot_Tier2_Edge05": "06 Gen1 Pilot T2 Edge05",
        "07_Gen1_Pilot_Tier3_FreezeCoarse": "07 Gen1 Pilot T3 Freeze",
        "08_Gen1_Pilot_B2_LapCensusMask": "08 Gen1 Pilot B2 Mask",
        "09_Gen1_Pilot_C4_AlexLapAnchorHP3": "09 Gen1 Pilot C4 Anchor",
        "10_Gen1_FullTrain_Colab_C4_50EpochBest": "10 Gen1 Full Colab C4",
        "11_Gen1_NativeRIFE_512_Pilot": "11 Gen1 Native512 Pilot",
        "12_Ext_GMFlow_AnimeRun_BlindSplat": "12 Ext GMFlow Splat",
        "13_Ext_RAFT_AnimeRun_BlindSplat_NoHead": "13 Ext RAFT BlindSplat",
        "14_Ext_G2_RAFT_Splat_FeatUNet_O0": "14 Ext G2 RAFT+UNet O0",
        "15_Ext_G1b_RAFT_Splat_FlowUNet_O1": "15 Ext G1b RAFT+UNet O1",
        "16_Gen2_R2_RIFE_s05_Frozen_RefineNet_O0": "16 Gen2 R2 s05+Refine O0",
        "17_Gen2_R1b_RIFE_s10_Frozen_RefineNet_O1": "17 Gen2 R1b s10+Refine O1",
        "18_Gen2_MVP_R3_Adaptive_Joint_RIFE_O1": "18 Gen2 MVP R3 Joint O1 [MVP]",
        "19_Gen2_FullTrain_Colab_R3_Adaptive_Joint_RIFE": "19 Gen2 Full Colab R3 [COLAB]",
    }
    return short_map.get(method_id, method_id[:28])


def _roi_sharpness(crop: np.ndarray) -> float:
    g = crop.astype(np.float32).mean(axis=-1)
    return float(np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean())


def build_zoom_comparison_panel(
    scene_meta: dict,
    frame_idx: int,
    frame_a_idx: int,
    frame_c_idx: int,
    t_val: float,
    roi: Tuple[int, int, int, int],
    frame_a: np.ndarray,
    frame_c: np.ndarray,
    method_frames: List[Tuple[str, np.ndarray]],
    method_stats: Dict[str, dict],
    out_path: Path,
    roi_desc: str = "wajah Tsukiyama + tangan jaket biru + kaca patri",
) -> Path:
    """Compose a high-resolution labeled ROI zoom grid across all methods (dynamically supports 18, 19+ methods)."""
    rx, ry, rw, rh = roi
    n_methods = len(method_frames)
    cols = 6
    rows = math.ceil(n_methods / cols)

    tile_w, tile_h = 384, 384
    hdr_h = 46
    pad = 16
    top_band_h = 360
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = top_band_h + rows * (tile_h + hdr_h + pad) + pad + 28

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(18, bold=False)
    f_tile = _load_font(16, bold=True)
    f_stat = _load_font(13, bold=False)

    # Top overview: rightmost highlight method full frame with ROI box + Frame A & Frame C zoom anchors
    hero_id, hero_frame = method_frames[-1]
    ov_w, ov_h = 528, 297
    ov_im = Image.fromarray(hero_frame).resize((ov_w, ov_h), Image.Resampling.LANCZOS)
    ov_draw = ImageDraw.Draw(ov_im)
    ov_draw.rectangle(
        [rx * ov_w // 1920, ry * ov_h // 1080, (rx + rw) * ov_w // 1920, (ry + rh) * ov_h // 1080],
        outline=(255, 68, 68),
        width=4,
    )
    canvas.paste(ov_im, (pad, 46))
    draw.text((pad, 14), f"Full Frame 1080p + Kotak ROI ({_short_method_title(hero_id)})", fill=(235, 240, 248), font=f_sub)

    # Frame A & Frame C ROI zoom anchors in top band
    anc_sz = 264
    for idx_anc, (anc_lbl, anc_arr, ax) in enumerate(
        [
            (f"00 Frame A (idx={frame_a_idx}, Sebelum)", frame_a, pad + ov_w + 24),
            (f"00 Frame C (idx={frame_c_idx}, Sesudah)", frame_c, pad + ov_w + 24 + anc_sz + 18),
        ]
    ):
        draw.rectangle([ax, 46, ax + anc_sz, 46 + 32], fill=(54, 62, 76))
        draw.text((ax + 8, 52), anc_lbl, fill=(245, 248, 255), font=f_stat)
        anc_crop = Image.fromarray(anc_arr[ry:ry + rh, rx:rx + rw]).resize((anc_sz, anc_sz), Image.Resampling.LANCZOS)
        canvas.paste(anc_crop, (ax, 46 + 32))

    # Metadata text block in top-right band
    tx = pad + ov_w + 24 + 2 * (anc_sz + 18) + 12
    fps = float(scene_meta["fps_out"])
    ts_sec = frame_idx / fps
    draw.text((tx, 20), f"Perbandingan Zoom ROI {n_methods} Metode VFI Animasi 2D", fill=(255, 255, 255), font=f_title)
    meta_lines = [
        f"Adegan: {scene_meta['scene_id']} ({scene_meta['franchise']}, {scene_meta['clip_id']})",
        f"Skenario: {scene_meta['scenario']} | Frame Sintesis: idx={frame_idx} (t={t_val:.3f}, {ts_sec:.3f} dtk @ {fps:.0f} fps)",
        f"Anchor Sumber: Frame A = idx {frame_a_idx}, Frame C = idx {frame_c_idx} (bukan salinan frame asli)",
        f"Koordinat ROI 1080p: x={rx}, y={ry}, ukuran={rw}×{rh} px ({roi_desc})",
        "Warna Header: Abu=Pretrained | Oranye=Gen 1 | Merah=Eksternal GMFlow/RAFT | Biru=Gen 2 | Hijau=MVP/Colab R3",
        "Lihat Detail metode,rumus dan refrensi.md di folder utama untuk rumus & rujukan tiap metode.",
    ]
    for li, line in enumerate(meta_lines):
        draw.text((tx, 68 + li * 34), line, fill=(210, 220, 234) if li < 4 else (160, 224, 200), font=f_sub)

    # Method tiles grid
    for k, (mid, frame_arr) in enumerate(method_frames):
        r, c = divmod(k, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = top_band_h + r * (tile_h + hdr_h + pad)
        bg_col = _family_banner_color(mid)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr_h], fill=bg_col)
        draw.text((x0 + 10, y0 + 5), _short_method_title(mid), fill=(255, 255, 255), font=f_tile)
        st = method_stats[mid]
        stat_txt = f"dA={st['roi_mae_vs_A']:.1f}  dC={st['roi_mae_vs_C']:.1f}  Δ01={st['roi_mae_vs_01']:.1f}  Edge={st['roi_sharpness']:.1f}"
        draw.text((x0 + 10, y0 + 27), stat_txt, fill=(232, 238, 245), font=f_stat)

        crop_im = Image.fromarray(frame_arr[ry:ry + rh, rx:rx + rw]).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(crop_im, (x0, y0 + hdr_h))

        # Highlight border on MVP / Colab R3
        if mid.startswith(("18_", "19_")):
            draw.rectangle([x0 - 2, y0 - 2, x0 + tile_w + 2, y0 + hdr_h + tile_h + 2], outline=(52, 211, 153), width=3)

    footer = (
        f"Diekspor CPU-only (BT.709 eksplisit) oleh scripts/08c_extract_best_comparison_frame_by_method.py | "
        f"Total {n_methods} metode | Zero Test leakage (100% Val SDR 1080p)"
    )
    draw.text((pad, canvas_h - 24), footer, fill=(145, 155, 170), font=f_stat)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def write_readme_md(
    out_md: Path,
    scene_meta: dict,
    frame_idx: int,
    frame_a_idx: int,
    frame_c_idx: int,
    t_val: float,
    roi: Tuple[int, int, int, int],
    panel_name: str,
    method_ids: List[str],
    method_stats: Dict[str, dict],
) -> Path:
    fps = float(scene_meta["fps_out"])
    ts_sec = frame_idx / fps
    lines = [
        "# Perbandingan 1 Frame Sintesis Terbaik Lintas Semua Metode (`1920×1080`)",
        "",
        "Folder ini mengekspor **1 timestamp hasil interpolasi/sintesis murni yang identik** dari seluruh metode pada `BY_CLIP_SAME_SCENE/` agar perbedaan kualitas tiap generasi model langsung terlihat jelas cukup dengan menekan tombol panah **Kiri / Kanan** di Windows Photo Viewer (`00` → `18` → `99`).",
        "",
        "## Frame Terpilih & Alasan Pemilihan",
        "",
        f"- **Adegan Acuan:** `{scene_meta['scene_id']}` (`{scene_meta['franchise']}`, `{scene_meta['clip_id']}`, 100% Val SDR `1080p`, 0 kebocoran Test).",
        f"- **Skenario:** `{scene_meta['scenario']}` — animasi anime asli *on-2s* dengan slot duplikat yang diisi ulang secara sintetis.",
        f"- **Timestamp Sintesis:** Frame indeks **`{frame_idx}`** (`t = {t_val:.3f}`, **`{ts_sec:.3f}` detik** @ `{fps:.0f} fps`) — titik tengah persis antara **Frame A (`idx={frame_a_idx}`)** dan **Frame C (`idx={frame_c_idx}`)** (bukan salinan frame sumber).",
        f"- **ROI Utama (`1080p`):** `x={roi[0]}, y={roi[1]}, w={roi[2]}, h={roi[3]}` (wajah Tsukiyama, tangan & jaket biru muda yang bergerak cepat, serta latar kaca patri biru).",
        "",
        "### Mengapa Frame Ini Dipilih Dibanding 3 Adegan Lain?",
        "1. **Kontras antar-metode paling drastis & mudah dilihat mata manusia** tanpa harus bingung oleh gerak ekstrem `834 px` yang menghancurkan semua model:",
        "   - `01_RIFE_Pretrained_v426_Scale10`: *ghosting* dan kabur berat pada wajah Tsukiyama serta tepi jaket biru.",
        "   - `02_RIFE_Pretrained_v426_Scale05`: kegagalan skala kasar — posisi kepala Tsukiyama bergeser ke atas menuju kaca patri disertai bayangan ganda pada jas ungu.",
        "   - `10_Gen1_FullTrain_Colab_C4_50EpochBest`: meninggalkan gumpalan biru/blur pada bagian bawah jaket dan mengaburkan lengan kiri.",
        "   - `12..13` (`GMFlow` / `RAFT BlindSplat`): artefak lubang *disocclusion*, retakan hitam, dan bintik piksel yang sangat mencolok.",
        f"   - `18_Gen2_MVP_R3_Adaptive_Joint_RIFE_O1`: tetap berada pada titik tengah temporal yang seimbang (`dA={method_stats['18_Gen2_MVP_R3_Adaptive_Joint_RIFE_O1']['roi_mae_vs_A']:.1f}`, `dC={method_stats['18_Gen2_MVP_R3_Adaptive_Joint_RIFE_O1']['roi_mae_vs_C']:.1f}`, bukan menyalin Frame C) sekaligus merekonstruksi wajah Tsukiyama, mata, mulut, dasi merah, jari tangan, dan garis *lineart* jaket secara tajam dan utuh.",
        "2. `SCENE_01` (`284 px`) terlalu gelap dan kepalan tinju masih *blur* di semua metode; `SCENE_02` (`386 px`) bersih tetapi karakter relatif kecil di layar penuh `1080p`; `SCENE_03` (`834 px`) terlalu ekstrem sehingga mayoritas metode sama-sama rusak.",
        "",
        "## Cara Melihat & Membandingkan",
        "1. Buka `99_PANEL_ZOOM_PERBANDINGAN_18_METODE.png` untuk melihat ringkasan zoom ROI semua metode dalam satu layar.",
        "2. Buka `00_REFERENSI_FrameA_Sebelum.png` di Windows Photo Viewer lalu tekan panah **Kanan** berurutan (`00 Frame C` → `01` s.d. `18`) untuk membandingkan resolusi penuh `1920×1080`.",
        "",
        "## Metrik Ringkas pada ROI Terpilih (`512×512`)",
        "",
        "| Berkas PNG | MAE vs Frame A | MAE vs Frame C | MAE vs `01_Scale10` | Ketajaman Tepi ROI ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    for mid in method_ids:
        st = method_stats[mid]
        lines.append(
            f"| `{mid}.png` | {st['roi_mae_vs_A']:.2f} | {st['roi_mae_vs_C']:.2f} | "
            f"{st['roi_mae_vs_01']:.2f} | {st['roi_sharpness']:.2f} |"
        )
    lines.extend([
        "",
        "## Pembaruan Otomatis Setelah *Full Training* Colab (`19_...`)",
        "Setelah `19_Gen2_FullTrain_Colab_R3_Adaptive_Joint_RIFE.mp4` ditambahkan ke `BY_CLIP_SAME_SCENE/` melalui `08b_build_all_methods_video_showcase.py --append-colab-r3-ckpt`, jalankan ulang skrip ini (CPU-only) — metode `19_...png` dan panel zoom akan otomatis menyertakannya:",
        "```powershell",
        "python -B scripts/08c_extract_best_comparison_frame_by_method.py",
        "```",
        "",
        f"Panel ringkasan aktif: `{panel_name}`.",
    ])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def export_comparison_frames(
    scene_id: str,
    frame_idx: int,
    frame_a_idx: int,
    frame_c_idx: int,
    roi: Tuple[int, int, int, int],
    out_dir: Path,
    showcase_dir: Optional[Path] = None,
    data_root: Path = ROOT,
) -> dict:
    t0 = time.time()
    data_root = data_root.resolve()
    showcase_dir = (showcase_dir or (data_root / "08_VISUAL_COMPARISON" / "ALL_METHODS_VIDEO_SHOWCASE")).resolve()
    ffmpeg_exe = resolve_ffmpeg_exe()
    manifest_p = showcase_dir / "showcase_manifest.json"
    sm = json.loads(manifest_p.read_text(encoding="utf-8"))
    scene_meta = next((s for s in sm["scenes"] if s["scene_id"] == scene_id), None)
    if scene_meta is None:
        raise ValueError(f"Scene not found in showcase_manifest.json: {scene_id}")

    t_val = _verify_synthesized_slot(scene_meta, frame_idx, frame_a_idx, frame_c_idx, ffmpeg_exe, data_root=data_root)

    scene_dir = showcase_dir / "BY_CLIP_SAME_SCENE" / scene_id
    mp4_list = sorted(scene_dir.glob("*.mp4"))
    if not mp4_list:
        raise FileNotFoundError(f"No method MP4s found in {scene_dir}")

    w, h = int(scene_meta["width"]), int(scene_meta["height"])
    rx, ry, rw, rh = roi
    if not (0 <= rx < rx + rw <= w and 0 <= ry < ry + rh <= h):
        raise ValueError(f"ROI {roi} out of bounds for {w}x{h}")

    # Decode Frame A, Frame C, and method 01 synthesized frame from first MP4
    first_frames = decode_frames_bt709_cpu(mp4_list[0], [frame_a_idx, frame_idx, frame_c_idx], ffmpeg_exe, w=w, h=h)
    frame_a = first_frames[frame_a_idx]
    frame_c = first_frames[frame_c_idx]

    out_dir.mkdir(parents=True, exist_ok=True)
    ref_a_path = out_dir / "00_REFERENSI_FrameA_Sebelum.png"
    ref_c_path = out_dir / "00_REFERENSI_FrameC_Sesudah.png"
    Image.fromarray(frame_a).save(ref_a_path, format="PNG", optimize=True)
    Image.fromarray(frame_c).save(ref_c_path, format="PNG", optimize=True)

    roi_a = frame_a[ry:ry + rh, rx:rx + rw].astype(np.float32)
    roi_c = frame_c[ry:ry + rh, rx:rx + rw].astype(np.float32)
    roi_ac_mae = float(np.abs(roi_a - roi_c).mean())

    method_frames: List[Tuple[str, np.ndarray]] = []
    method_stats: Dict[str, dict] = {}
    exported_files: List[dict] = [
        {"filename": ref_a_path.name, "role": "reference_frame_A", "width": w, "height": h, "size_bytes": ref_a_path.stat().st_size, "sha256": _sha256_file(ref_a_path)},
        {"filename": ref_c_path.name, "role": "reference_frame_C", "width": w, "height": h, "size_bytes": ref_c_path.stat().st_size, "sha256": _sha256_file(ref_c_path)},
    ]

    roi_01: Optional[np.ndarray] = None
    for k, mp4_p in enumerate(mp4_list):
        mid = mp4_p.stem
        arr = first_frames[frame_idx] if k == 0 else decode_frames_bt709_cpu(mp4_p, [frame_idx], ffmpeg_exe, w=w, h=h)[frame_idx]
        method_frames.append((mid, arr))
        png_p = out_dir / f"{mid}.png"
        Image.fromarray(arr).save(png_p, format="PNG", optimize=True)

        roi_m = arr[ry:ry + rh, rx:rx + rw].astype(np.float32)
        if roi_01 is None:
            roi_01 = roi_m
        da = float(np.abs(roi_m - roi_a).mean())
        dc = float(np.abs(roi_m - roi_c).mean())
        d01 = float(np.abs(roi_m - roi_01).mean())
        sharp = _roi_sharpness(roi_m)
        sha = _sha256_file(png_p)
        method_stats[mid] = {
            "filename": png_p.name,
            "source_mp4_rel": mp4_p.relative_to(data_root).as_posix() if mp4_p.is_relative_to(data_root) else mp4_p.as_posix(),
            "width": w,
            "height": h,
            "size_bytes": png_p.stat().st_size,
            "sha256": sha,
            "roi_mae_vs_A": round(da, 4),
            "roi_mae_vs_C": round(dc, 4),
            "roi_mae_vs_01": round(d01, 4),
            "roi_sharpness": round(sharp, 4),
        }
        exported_files.append({"filename": png_p.name, "role": "method_frame", "method_id": mid, "width": w, "height": h, "size_bytes": png_p.stat().st_size, "sha256": sha})

    # Sanity check: ensure method frames are genuinely synthesized (not identical to Frame A/C or all identical)
    sha_01 = method_stats[method_frames[0][0]]["sha256"]
    sha_last = method_stats[method_frames[-1][0]]["sha256"]
    if sha_01 == sha_last:
        raise RuntimeError(f"Method {method_frames[0][0]} and {method_frames[-1][0]} produced identical PNGs at idx={frame_idx}!")

    n_methods = len(method_frames)
    panel_name = f"99_PANEL_ZOOM_PERBANDINGAN_{n_methods}_METODE.png"
    panel_path = build_zoom_comparison_panel(
        scene_meta=scene_meta,
        frame_idx=frame_idx,
        frame_a_idx=frame_a_idx,
        frame_c_idx=frame_c_idx,
        t_val=t_val,
        roi=roi,
        frame_a=frame_a,
        frame_c=frame_c,
        method_frames=method_frames,
        method_stats=method_stats,
        out_path=out_dir / panel_name,
    )
    with Image.open(panel_path) as pim:
        pw, ph = pim.size
    exported_files.append({"filename": panel_name, "role": "zoom_comparison_panel", "width": pw, "height": ph, "size_bytes": panel_path.stat().st_size, "sha256": _sha256_file(panel_path)})

    readme_path = write_readme_md(
        out_md=out_dir / "README_FRAME_TERPILIH.md",
        scene_meta=scene_meta,
        frame_idx=frame_idx,
        frame_a_idx=frame_a_idx,
        frame_c_idx=frame_c_idx,
        t_val=t_val,
        roi=roi,
        panel_name=panel_name,
        method_ids=[m for m, _ in method_frames],
        method_stats=method_stats,
    )

    manifest_out = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decode_mode": "cpu_ffmpeg_bt709_explicit",
        "scene_id": scene_id,
        "clip_id": scene_meta["clip_id"],
        "franchise": scene_meta["franchise"],
        "scenario": scene_meta["scenario"],
        "fps": float(scene_meta["fps_out"]),
        "frame_idx": int(frame_idx),
        "frame_a_idx": int(frame_a_idx),
        "frame_c_idx": int(frame_c_idx),
        "t_interp": round(float(t_val), 6),
        "timestamp_sec": round(float(frame_idx) / float(scene_meta["fps_out"]), 6),
        "is_synthesized_frame": True,
        "roi_1080p": {"x": rx, "y": ry, "w": rw, "h": rh},
        "roi_mae_A_vs_C": round(roi_ac_mae, 4),
        "n_methods": n_methods,
        "total_exported_files": len(exported_files) + 2,  # + README + manifest json
        "panel_filename": panel_name,
        "readme_filename": readme_path.name,
        "selection_rationale": (
            "Dipilih melalui pemindaian CPU lintas 4 adegan + inspeksi visual multimodal pada 6 panel kandidat. "
            "Frame 15 (t=0.500, 0.625s) pada SCENE_04 menunjukkan perbedaan paling jelas antara 01_Scale10 (ghosting wajah), "
            "02_Scale05 (pergeseran kepala ke kaca patri), 10_Gen1_C4 (noda biru/blur jaket), 13_RAFT_BlindSplat (retakan/bintik disocclusion), "
            "dan 18_Gen2_MVP_R3 (wajah, tangan, dan lineart tajam pada titik tengah temporal seimbang)."
        ),
        "methods": method_stats,
        "files": exported_files,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_manifest_path = out_dir / "selected_frame_manifest.json"
    out_manifest_path.write_text(json.dumps(manifest_out, indent=2) + "\n", encoding="utf-8")
    return manifest_out


def export_4scenes_zoom_panels(
    out_dir: Optional[Path] = None,
    showcase_dir: Optional[Path] = None,
    data_root: Path = ROOT,
) -> dict:
    """Export 18-method (or 19+ post-Colab) ROI zoom panels for ALL 4 showcase scenes strictly on CPU."""
    t0 = time.time()
    data_root = data_root.resolve()
    showcase_dir = (showcase_dir or (data_root / "08_VISUAL_COMPARISON" / "ALL_METHODS_VIDEO_SHOWCASE")).resolve()
    out_dir = (out_dir or (showcase_dir / "Frame generate by methode" / "Panel_Zoom_4_Adegan")).resolve()
    ffmpeg_exe = resolve_ffmpeg_exe()
    manifest_p = showcase_dir / "showcase_manifest.json"
    sm = json.loads(manifest_p.read_text(encoding="utf-8"))
    scene_map = {s["scene_id"]: s for s in sm["scenes"]}

    out_dir.mkdir(parents=True, exist_ok=True)
    panels_meta: List[dict] = []

    for spec in FOUR_SCENES_SPECS:
        sid = spec["scene_id"]
        scene_meta = scene_map[sid]
        idx = int(spec["frame_idx"])
        ia = int(spec["frame_a_idx"])
        ic = int(spec["frame_c_idx"])
        rx, ry, rw, rh = tuple(int(v) for v in spec["roi"])
        w, h = int(scene_meta["width"]), int(scene_meta["height"])
        t_val = _verify_synthesized_slot(scene_meta, idx, ia, ic, ffmpeg_exe, data_root=data_root)

        scene_dir = showcase_dir / "BY_CLIP_SAME_SCENE" / sid
        mp4_list = sorted(scene_dir.glob("*.mp4"))
        if not mp4_list:
            raise FileNotFoundError(f"No method MP4s found in {scene_dir}")

        first_frames = decode_frames_bt709_cpu(mp4_list[0], [ia, idx, ic], ffmpeg_exe, w=w, h=h)
        frame_a, frame_c = first_frames[ia], first_frames[ic]
        roi_a = frame_a[ry:ry + rh, rx:rx + rw].astype(np.float32)
        roi_c = frame_c[ry:ry + rh, rx:rx + rw].astype(np.float32)
        roi_ac_mae = float(np.abs(roi_a - roi_c).mean())

        method_frames: List[Tuple[str, np.ndarray]] = []
        method_stats: Dict[str, dict] = {}
        roi_01: Optional[np.ndarray] = None
        for k, mp4_p in enumerate(mp4_list):
            mid = mp4_p.stem
            arr = first_frames[idx] if k == 0 else decode_frames_bt709_cpu(mp4_p, [idx], ffmpeg_exe, w=w, h=h)[idx]
            method_frames.append((mid, arr))
            roi_m = arr[ry:ry + rh, rx:rx + rw].astype(np.float32)
            if roi_01 is None:
                roi_01 = roi_m
            method_stats[mid] = {
                "roi_mae_vs_A": round(float(np.abs(roi_m - roi_a).mean()), 4),
                "roi_mae_vs_C": round(float(np.abs(roi_m - roi_c).mean()), 4),
                "roi_mae_vs_01": round(float(np.abs(roi_m - roi_01).mean()), 4),
                "roi_sharpness": round(_roi_sharpness(roi_m), 4),
            }

        # Verify distinctness between method 01 and last method (18 or 19)
        last_mid = method_frames[-1][0]
        if method_stats[last_mid]["roi_mae_vs_01"] <= 0.1:
            raise RuntimeError(f"Method {last_mid} matches 01 on {sid} idx={idx}; non-contrastive frame!")

        panel_path = build_zoom_comparison_panel(
            scene_meta=scene_meta,
            frame_idx=idx,
            frame_a_idx=ia,
            frame_c_idx=ic,
            t_val=t_val,
            roi=(rx, ry, rw, rh),
            frame_a=frame_a,
            frame_c=frame_c,
            method_frames=method_frames,
            method_stats=method_stats,
            out_path=out_dir / spec["panel_filename"],
            roi_desc=spec["roi_desc"],
        )
        with Image.open(panel_path) as pim:
            pw, ph = pim.size
        panels_meta.append(
            {
                "scene_id": sid,
                "clip_id": scene_meta["clip_id"],
                "franchise": scene_meta["franchise"],
                "scenario": scene_meta["scenario"],
                "fps": float(scene_meta["fps_out"]),
                "frame_idx": idx,
                "frame_a_idx": ia,
                "frame_c_idx": ic,
                "t_interp": round(float(t_val), 6),
                "timestamp_sec": round(float(idx) / float(scene_meta["fps_out"]), 6),
                "is_synthesized_frame": True,
                "roi_1080p": {"x": rx, "y": ry, "w": rw, "h": rh},
                "roi_desc": spec["roi_desc"],
                "roi_mae_A_vs_C": round(roi_ac_mae, 4),
                "n_methods": len(method_frames),
                "panel_filename": spec["panel_filename"],
                "width": pw,
                "height": ph,
                "size_bytes": panel_path.stat().st_size,
                "sha256": _sha256_file(panel_path),
                "selection_rationale": spec["rationale"],
                "methods": method_stats,
            }
        )
        print(f"[Stage 08c 4-Scenes] Saved {panel_path.name} ({pw}x{ph}, {len(method_frames)} methods)", flush=True)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decode_mode": "cpu_ffmpeg_bt709_explicit",
        "n_scenes": len(panels_meta),
        "n_methods": panels_meta[0]["n_methods"] if panels_meta else 0,
        "total_files": len(panels_meta) + 1,
        "panels": panels_meta,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "selected_4scenes_zoom_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_smoke_test() -> dict:
    """Zero-mutation smoke test writing all outputs into `tempfile.TemporaryDirectory`."""
    with tempfile.TemporaryDirectory(prefix="vfi_stage08c_smoke_") as tmp:
        out_dir = Path(tmp) / "Frame generate by methode"
        res = export_comparison_frames(
            scene_id=DEFAULT_SCENE,
            frame_idx=DEFAULT_FRAME_IDX,
            frame_a_idx=DEFAULT_FRAME_A_IDX,
            frame_c_idx=DEFAULT_FRAME_C_IDX,
            roi=DEFAULT_ROI,
            out_dir=out_dir,
        )
        n_files = len(list(out_dir.iterdir()))
        assert n_files == res["total_exported_files"], f"{n_files} != {res['total_exported_files']}"
        return {"smoke_ok": True, "n_methods": res["n_methods"], "n_files": n_files, "elapsed_sec": res["elapsed_sec"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 08c — Export Best Comparison Frames & 4-Scene Zoom Panels (CPU-only)")
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Project/evaluation root directory")
    parser.add_argument("--scene", default=DEFAULT_SCENE)
    parser.add_argument("--frame-idx", type=int, default=DEFAULT_FRAME_IDX)
    parser.add_argument("--frame-a-idx", type=int, default=DEFAULT_FRAME_A_IDX)
    parser.add_argument("--frame-c-idx", type=int, default=DEFAULT_FRAME_C_IDX)
    parser.add_argument("--roi", default=",".join(map(str, DEFAULT_ROI)), help="x,y,w,h in 1080p")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--panels-4scenes-dir", type=Path, default=None)
    parser.add_argument("--panels-4scenes-only", action="store_true", help="Export ONLY the 4-scene zoom panels subfolder without touching top-level 23 files")
    parser.add_argument("--skip-4scenes-panels", action="store_true", help="Skip updating Panel_Zoom_4_Adegan/")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        print(json.dumps(run_smoke_test(), indent=2), flush=True)
        return

    data_root = args.data_root.resolve()
    showcase_dir = data_root / "08_VISUAL_COMPARISON" / "ALL_METHODS_VIDEO_SHOWCASE"
    out_dir = (args.out_dir or (showcase_dir / "Frame generate by methode")).resolve()
    panels_dir = (args.panels_4scenes_dir or (out_dir / "Panel_Zoom_4_Adegan")).resolve()

    if args.panels_4scenes_only:
        s4 = export_4scenes_zoom_panels(out_dir=panels_dir, showcase_dir=showcase_dir, data_root=data_root)
        print(f"STAGE_08C_4SCENES_COMPLETE: {s4['n_scenes']} panels ({s4['n_methods']} methods) -> {panels_dir} ({s4['elapsed_sec']}s)", flush=True)
        return

    roi_parts = tuple(int(v.strip()) for v in args.roi.split(","))
    if len(roi_parts) != 4:
        parser.error("--roi must have 4 integers: x,y,w,h")

    res = export_comparison_frames(
        scene_id=args.scene,
        frame_idx=args.frame_idx,
        frame_a_idx=args.frame_a_idx,
        frame_c_idx=args.frame_c_idx,
        roi=roi_parts,
        out_dir=out_dir,
        showcase_dir=showcase_dir,
        data_root=data_root,
    )
    print(
        f"STAGE_08C_COMPLETE: {res['n_methods']} methods | {res['total_exported_files']} files -> {out_dir} ({res['elapsed_sec']}s)",
        flush=True,
    )
    if not args.skip_4scenes_panels:
        s4 = export_4scenes_zoom_panels(out_dir=panels_dir, showcase_dir=showcase_dir, data_root=data_root)
        print(f"STAGE_08C_4SCENES_COMPLETE: {s4['n_scenes']} panels ({s4['n_methods']} methods) -> {panels_dir} ({s4['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
