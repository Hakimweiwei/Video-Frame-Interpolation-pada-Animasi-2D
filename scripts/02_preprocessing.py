import argparse
import sys
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRIPLET_COLUMNS = [
    "triplet_id", "clip_id", "Series_Group_ID", "Series_ID", "Episode_ID",
    "segment_id", "video_path", "frame_A_path", "frame_B_path", "frame_C_path",
    "idx_A", "idx_B", "idx_C", "gap_AB", "gap_BC", "gap_diff", "gap_ratio",
    "mae_AB", "mae_BC", "motion_asym_ratio", "p95_asym_ratio",
    "motion_score", "edge_score", "motion_category", "edge_category",
    "is_scene_cut_free", "is_impact_free_A", "is_impact_free_B", "is_impact_free_C",
    "smear_A", "smear_B", "smear_C", "subset_type", "rejection_reason",
    "n_patches_normal_generated", "n_patches_wide_generated",
]

SOBEL_X = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
SOBEL_Y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)


def read_clip_frames_rgb(clip_path: Path) -> List[np.ndarray]:
    """Streaming baca seluruh frame klip MP4 lossless langsung ke RGB uint8 di RAM (tanpa 03_FRAMES/)."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise IOError(f"Tidak dapat membuka video: {clip_path}")
    frames: List[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


def calc_rgb_bhattacharyya_gpu(h1: torch.Tensor, h2: torch.Tensor) -> float:
    """Jarak Bhattacharyya per-kanal RGB (h1, h2 bentuk (3, 256)) dengan clamp anti-NaN."""
    bc = torch.sum(torch.sqrt(torch.clamp(h1 * h2, min=0.0)), dim=-1)
    dist_per_ch = torch.sqrt(torch.clamp(1.0 - bc, min=0.0))
    return float(dist_per_ch.mean().item())


def compute_rgb_hist_gpu(frame_chw_u8: torch.Tensor) -> torch.Tensor:
    """Histogram ternormalisasi 256-bin per-kanal RGB pada GPU; output (3, 256)."""
    f = frame_chw_u8.float()
    hists = []
    for c in range(3):
        h = torch.histc(f[c], bins=256, min=0.0, max=255.0)
        hists.append(h / h.sum().clamp(min=1e-12))
    return torch.stack(hists, dim=0)


def compute_unique_stats_and_diffs_gpu(
    frames_rgb: List[np.ndarray], unique_indices: List[int]
) -> Tuple[Dict[str, List], List[float], List[float], List[float]]:
    """
    Satu lintasan ter-batch di GPU (hemat VRAM 8 GB, tanpa permute CPU & tanpa transfer berulang):
    menghitung statistik per-frame unik (HSV, gray, contrast, Sobel edge, RGB hist)
    sekaligus pair_mae(|u_k - u_{k+1}|), pair_p95, dan skip2_mae(|u_k - u_{k+2}|).
    """
    mean_v_all: List[float] = []
    mean_s_all: List[float] = []
    mean_g_all: List[float] = []
    std_g_all: List[float] = []
    edge_dens_all: List[float] = []
    edge_mag_all: List[float] = []
    hists_all: List[torch.Tensor] = []
    pair_mae: List[float] = []
    pair_p95: List[float] = []
    skip2_mae: List[float] = []

    n_u = len(unique_indices)
    batch_size = 16
    prev1_u255: Optional[torch.Tensor] = None
    prev2_u255: Optional[torch.Tensor] = None

    for s in range(0, n_u, batch_size):
        batch_np = np.stack([frames_rgb[idx] for idx in unique_indices[s : s + batch_size]], axis=0)
        # Transfer HWC uint8 sekali lalu permute -> NCHW di GPU
        chunk_u8 = torch.from_numpy(batch_np).to(device, non_blocking=True).permute(0, 3, 1, 2)
        chunk_255 = chunk_u8.float()
        chunk_f = chunk_255 / 255.0  # [B, 3, H, W] in [0, 1]

        v_ch = torch.max(chunk_f, dim=1)[0]
        c_min = torch.min(chunk_f, dim=1)[0]
        s_ch = torch.where(v_ch > 1e-6, (v_ch - c_min) / v_ch.clamp(min=1e-6), torch.zeros_like(v_ch))

        gray = (0.299 * chunk_f[:, 0] + 0.587 * chunk_f[:, 1] + 0.114 * chunk_f[:, 2]).unsqueeze(1)
        gx = F.conv2d(gray, SOBEL_X, padding=1)
        gy = F.conv2d(gray, SOBEL_Y, padding=1)
        mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-12).squeeze(1)

        mean_v_all.extend(v_ch.flatten(1).mean(dim=1).cpu().tolist())
        mean_s_all.extend(s_ch.flatten(1).mean(dim=1).cpu().tolist())
        mean_g_all.extend(gray.squeeze(1).flatten(1).mean(dim=1).cpu().tolist())
        std_g_all.extend(gray.squeeze(1).flatten(1).std(dim=1).cpu().tolist())
        edge_dens_all.extend((mag > 0.05).float().flatten(1).mean(dim=1).cpu().tolist())
        edge_mag_all.extend(torch.clamp(mag, 0.0, 1.0).flatten(1).mean(dim=1).cpu().tolist())

        bsz = chunk_255.shape[0]
        for bi in range(bsz):
            cur = chunk_255[bi]
            hists = []
            for c in range(3):
                h = torch.histc(cur[c], bins=256, min=0.0, max=255.0)
                hists.append(h / h.sum().clamp(min=1e-12))
            hists_all.append(torch.stack(hists, dim=0))

            if prev1_u255 is not None:
                abs_d = torch.abs(prev1_u255 - cur)
                pair_mae.append(float(abs_d.mean().item()))
                pair_p95.append(float(torch.quantile(abs_d[:, ::4, ::4].reshape(-1), 0.95).item()))
            if prev2_u255 is not None:
                skip2_mae.append(float(torch.abs(prev2_u255 - cur).mean().item()))

            prev2_u255 = prev1_u255
            prev1_u255 = cur

    stats = {
        "mean_v": mean_v_all,
        "mean_s": mean_s_all,
        "mean_gray": mean_g_all,
        "contrast": std_g_all,
        "edge_density": edge_dens_all,
        "edge_mag_mean": edge_mag_all,
        "hists": hists_all,
    }
    return stats, pair_mae, pair_p95, skip2_mae


def is_impact_relative(stats: Dict[str, List[float]], u_pos: int, scene_cuts: set) -> bool:
    """
    Deteksi impact frame: syarat AND Blueprint ((mean_v > 0.80 | mean_s > 0.80) & contrast > 0.20)
    atau whiteout/blackout ekstrem (mean_gray > 0.94), WAJIB disertai lonjakan kecerahan/saturasi/kontras
    relatif terhadap frame unik tetangga dalam shot yang sama.
    """
    mv = stats["mean_v"][u_pos]
    ms = stats["mean_s"][u_pos]
    mg = stats["mean_gray"][u_pos]
    ct = stats["contrast"][u_pos]

    extreme_luma = mg > 0.94
    cond_abs = extreme_luma or (
        ((mv > config.IMPACT_BRIGHTNESS_THRESHOLD) or (ms > config.IMPACT_SATURATION_THRESHOLD))
        and (ct > config.IMPACT_CONTRAST_THRESHOLD)
    )
    if not cond_abs:
        return False

    n = len(stats["mean_gray"])
    neighbors = []
    if u_pos > 0 and (u_pos not in scene_cuts):
        neighbors.append(u_pos - 1)
    if u_pos + 1 < n and ((u_pos + 1) not in scene_cuts):
        neighbors.append(u_pos + 1)
    if not neighbors:
        return False

    ref_mg = float(np.mean([stats["mean_gray"][nb] for nb in neighbors]))
    ref_ms = float(np.mean([stats["mean_s"][nb] for nb in neighbors]))
    ref_ct = float(np.mean([stats["contrast"][nb] for nb in neighbors]))
    jump_g = abs(mg - ref_mg)
    jump_s = abs(ms - ref_ms)
    jump_c = abs(ct - ref_ct)
    delta_thr = 0.08 if extreme_luma else config.IMPACT_REL_JUMP_DELTA
    return max(jump_g, jump_s, jump_c) > delta_thr


def detect_smear_symmetric(target_d: float, ref1_d: float, ref2_d: float, motion_score: float) -> bool:
    """Deteksi smear berdasarkan rasio edge density terhadap rata-rata dua frame tetangga."""
    if motion_score < config.SMEAR_MIN_MOTION:
        return False
    avg_ref = 0.5 * (ref1_d + ref2_d)
    if avg_ref < 0.01:
        return False
    ratio = target_d / avg_ref
    return (ratio < config.THRESHOLD_SF_LOW) or (ratio > config.THRESHOLD_SF_HIGH)


def preprocess_clip(
    clip_id: str,
    clip_path: Path,
    video_rel: str,
    group_id: str,
    series_id: str,
    episode_id: str,
    preloaded_frames: Optional[List[np.ndarray]] = None,
) -> Tuple[List[dict], Dict[str, int]]:
    """Proses satu klip MP4 lossless menjadi triplet ber-stride=2 secara streaming GPU."""
    frames_rgb = preloaded_frames if preloaded_frames is not None else read_clip_frames_rgb(clip_path)
    counts = {"raw_frames": len(frames_rgb), "unique_frames": 0, "dropped_low_unique": 0}
    if len(frames_rgb) < 3:
        counts["dropped_low_unique"] = 1
        return [], counts

    # Deduplikasi on-twos / on-threes pada GPU secara ter-batch (MSE > MSE_THRESHOLD)
    unique_indices = [0]
    prev_gpu = torch.from_numpy(frames_rgb[0]).to(device, non_blocking=True).float()
    n_raw = len(frames_rgb)
    for s in range(1, n_raw, 16):
        chunk_raw = torch.from_numpy(np.stack(frames_rgb[s : s + 16], axis=0)).to(device, non_blocking=True).float()
        for j in range(chunk_raw.shape[0]):
            cur_gpu = chunk_raw[j]
            if float(F.mse_loss(prev_gpu, cur_gpu).item()) > config.MSE_THRESHOLD:
                unique_indices.append(s + j)
                prev_gpu = cur_gpu
    del prev_gpu

    counts["unique_frames"] = len(unique_indices)

    # Gerbang MIN_UNIQUE_FRAMES WAJIB setelah deduplikasi!
    if len(unique_indices) < config.MIN_UNIQUE_FRAMES:
        counts["dropped_low_unique"] = 1
        return [], counts

    n_u = len(unique_indices)
    stats, pair_mae, pair_p95, skip2_mae = compute_unique_stats_and_diffs_gpu(frames_rgb, unique_indices)

    # Deteksi scene cut per pasangan unique berurutan -> segment_id
    scene_cuts = set()
    seg_ids = [1] * n_u
    cur_seg = 1
    for i in range(n_u - 1):
        b_dist = calc_rgb_bhattacharyya_gpu(stats["hists"][i], stats["hists"][i + 1])
        if b_dist > config.THRESHOLD_SC:
            scene_cuts.add(i + 1)
            cur_seg += 1
        seg_ids[i + 1] = cur_seg

    triplets: List[dict] = []
    triplet_counter = 1
    stride = max(1, config.TRIPLET_STRIDE)

    # Susun kandidat indeks awal triplet: reset langkah stride di tiap awal segmen bebas-cut,
    # sekaligus tetap mencatat triplet lintas-cut sebagai jejak audit rejected SceneCut.
    candidate_starts: List[int] = []
    seg_start = 0
    for pos in range(1, n_u + 1):
        if pos == n_u or (pos in scene_cuts):
            seg_len = pos - seg_start
            if seg_len >= 3:
                candidate_starts.extend(range(seg_start, pos - 2, stride))
            if pos < n_u and pos - 1 >= 0 and pos + 1 < n_u:
                candidate_starts.append(pos - 1)  # catat 1 triplet batas cut untuk audit SceneCut
            seg_start = pos
    candidate_starts = sorted(set(candidate_starts))

    for i in candidate_starts:
        idx_A = unique_indices[i]
        idx_B = unique_indices[i + 1]
        idx_C = unique_indices[i + 2]

        is_sc_free = not ((i + 1 in scene_cuts) or (i + 2 in scene_cuts))
        gap_AB = idx_B - idx_A
        gap_BC = idx_C - idx_B
        gap_diff = abs(gap_AB - gap_BC)
        gap_ratio = (max(gap_AB, gap_BC) / min(gap_AB, gap_BC)) if min(gap_AB, gap_BC) > 0 else 999.0

        mae_AB = pair_mae[i]
        mae_BC = pair_mae[i + 1]
        p95_AB = pair_p95[i]
        p95_BC = pair_p95[i + 1]
        lo_mae, hi_mae = min(mae_AB, mae_BC), max(mae_AB, mae_BC)
        motion_asym_ratio = hi_mae / max(lo_mae, 0.5)
        p95_asym_ratio = max(p95_AB, p95_BC) / max(min(p95_AB, p95_BC), 1.0)
        is_motion_sym = (
            (motion_asym_ratio <= config.MAX_MOTION_ASYM_RATIO)
            and (p95_asym_ratio <= config.MAX_P95_MOTION_ASYM_RATIO)
            and not (lo_mae < config.MIN_STEP_MAE_HIGH_JUMP and hi_mae >= config.HIGH_JUMP_MAE_THRESHOLD)
        )

        impact_free_A = not is_impact_relative(stats, i, scene_cuts)
        impact_free_B = not is_impact_relative(stats, i + 1, scene_cuts)
        impact_free_C = not is_impact_relative(stats, i + 2, scene_cuts)

        motion_score = skip2_mae[i]  # skala [0..255], mean(|A - C|)
        edge_score = float(stats["edge_mag_mean"][i + 1])  # skala [0..1]

        dA = stats["edge_density"][i]
        dB = stats["edge_density"][i + 1]
        dC = stats["edge_density"][i + 2]
        d_prev = stats["edge_density"][i - 1] if (i > 0 and (i not in scene_cuts)) else dB
        d_next = stats["edge_density"][i + 3] if (i + 3 < n_u and ((i + 3) not in scene_cuts)) else dB
        smear_A = detect_smear_symmetric(dA, d_prev, dB, motion_score)
        smear_B = detect_smear_symmetric(dB, dA, dC, motion_score)
        smear_C = detect_smear_symmetric(dC, dB, d_next, motion_score)

        reasons: List[str] = []
        if gap_diff > config.MAX_GAP_DIFF or gap_ratio > config.MAX_GAP_RATIO:
            reasons.append("Asymmetry")
        if not is_motion_sym:
            reasons.append("MotionAsymmetry")
        if not is_sc_free:
            reasons.append("SceneCut")
        if not (impact_free_A and impact_free_B and impact_free_C):
            reasons.append("Impact")
        if smear_B:
            reasons.append("Smear_GT")

        if reasons:
            subset = "rejected"
        elif smear_A or smear_C:
            subset = "smear_context"
        else:
            subset = "strict_clean"

        triplets.append({
            "triplet_id": f"{clip_id}_T{triplet_counter:04d}",
            "clip_id": clip_id,
            "Series_Group_ID": group_id,
            "Series_ID": series_id,
            "Episode_ID": episode_id,
            "segment_id": seg_ids[i],
            "video_path": video_rel,
            "frame_A_path": f"{video_rel}#frame={idx_A}",
            "frame_B_path": f"{video_rel}#frame={idx_B}",
            "frame_C_path": f"{video_rel}#frame={idx_C}",
            "idx_A": idx_A,
            "idx_B": idx_B,
            "idx_C": idx_C,
            "gap_AB": gap_AB,
            "gap_BC": gap_BC,
            "gap_diff": gap_diff,
            "gap_ratio": round(gap_ratio, 4),
            "mae_AB": round(mae_AB, 4),
            "mae_BC": round(mae_BC, 4),
            "motion_asym_ratio": round(motion_asym_ratio, 4),
            "p95_asym_ratio": round(p95_asym_ratio, 4),
            "motion_score": round(motion_score, 4),
            "edge_score": round(edge_score, 6),
            "motion_category": "",
            "edge_category": "",
            "is_scene_cut_free": is_sc_free,
            "is_impact_free_A": impact_free_A,
            "is_impact_free_B": impact_free_B,
            "is_impact_free_C": impact_free_C,
            "smear_A": smear_A,
            "smear_B": smear_B,
            "smear_C": smear_C,
            "subset_type": subset,
            "rejection_reason": "|".join(reasons) if reasons else "None",
            "n_patches_normal_generated": 0,
            "n_patches_wide_generated": 0,
        })
        triplet_counter += 1

    return triplets, counts


def run_preprocessing(max_clips: int = 0) -> None:
    """Jalankan preprocessing GPU streaming MP4 pada semua klip PASS preflight."""
    config.set_seed()
    if not config.CSV_PREFLIGHT.exists() or not config.CSV_METADATA.exists():
        print("preflight_metadata.csv atau metadata.csv tidak ditemukan.")
        return

    df_pre = pd.read_csv(config.CSV_PREFLIGHT, keep_default_na=False)
    df_meta = pd.read_csv(config.CSV_METADATA, keep_default_na=False)
    df_merged = df_pre.merge(df_meta, on="clip_id", how="inner")
    df_pass = df_merged[df_merged["preflight_status"] == "PASS"].copy()

    if max_clips and max_clips > 0:
        df_pass = df_pass.head(max_clips)

    config.TRIPLETS_DIR.mkdir(parents=True, exist_ok=True)
    all_triplets: List[dict] = []
    total_raw = total_unique = dropped_clips = 0

    print(
        f"Memulai GPU streaming preprocessing ({device}, stride={config.TRIPLET_STRIDE}, "
        f"motion_asym<={config.MAX_MOTION_ASYM_RATIO}, p95_asym<={config.MAX_P95_MOTION_ASYM_RATIO}, "
        f"prefetch_workers=4, 0 JPG ke 03_FRAMES)..."
    )
    rows_list = list(df_pass.to_dict("records"))
    max_prefetch = 4
    with ThreadPoolExecutor(max_workers=4) as read_exec:
        pending: deque[Tuple[dict, str, Path, Future]] = deque()
        row_iter = iter(rows_list)

        def _enqueue_next() -> bool:
            try:
                rec = next(row_iter)
            except StopIteration:
                return False
            v_rel = str(rec["approved_path"]).replace("\\", "/")
            c_path = config.resolve_path(v_rel)
            pending.append((rec, v_rel, c_path, read_exec.submit(read_clip_frames_rgb, c_path)))
            return True

        for _ in range(max_prefetch):
            if not _enqueue_next():
                break

        with tqdm(total=len(rows_list)) as pbar:
            while pending:
                rec, video_rel, clip_path, fut = pending.popleft()
                _enqueue_next()
                frames_rgb = fut.result()
                triplets, counts = preprocess_clip(
                    str(rec["clip_id"]),
                    clip_path,
                    video_rel,
                    str(rec["Series_Group_ID"]),
                    str(rec["Series_ID"]),
                    str(rec["Episode_ID"]),
                    preloaded_frames=frames_rgb,
                )
                del frames_rgb
                total_raw += counts["raw_frames"]
                total_unique += counts["unique_frames"]
                dropped_clips += counts["dropped_low_unique"]
                all_triplets.extend(triplets)
                pbar.update(1)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    df_all = pd.DataFrame(all_triplets, columns=TRIPLET_COLUMNS)
    clean = df_all[df_all["subset_type"] == "strict_clean"]
    smear = df_all[df_all["subset_type"] == "smear_context"]
    rejected = df_all[df_all["subset_type"] == "rejected"]

    clean.to_csv(config.CSV_CLEAN_TRIPLETS, index=False)
    smear.to_csv(config.CSV_SMEAR_TRIPLETS, index=False)
    rejected.to_csv(config.CSV_REJECTED_TRIPLETS, index=False)

    non_half = int((clean["gap_AB"] != clean["gap_BC"]).sum()) if not clean.empty else 0
    non_half_pct = (non_half / len(clean) * 100.0) if not clean.empty else 0.0
    rej_counts: Dict[str, int] = {}
    if not rejected.empty:
        for rstr in rejected["rejection_reason"].astype(str):
            for tag in rstr.split("|"):
                if tag and tag != "None":
                    rej_counts[tag] = rej_counts.get(tag, 0) + 1
    print(
        f"EDA Funnel: clips_pass={len(df_pass)}, dropped(<{config.MIN_UNIQUE_FRAMES}_unique)={dropped_clips}, "
        f"raw_frames={total_raw:,}, unique_frames={total_unique:,} ({(total_unique / max(1, total_raw)) * 100:.1f}%)"
    )
    print(
        f"Triplets: strict_clean={len(clean):,} (t!=0.5: {non_half} / {non_half_pct:.2f}%), "
        f"smear_context={len(smear):,}, rejected={len(rejected):,} {rej_counts}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU streaming preprocessing tanpa menulis JPEG 03_FRAMES")
    parser.add_argument("--max-clips", type=int, default=0, help="Opsional: batasi jumlah klip untuk uji cepat.")
    args = parser.parse_args()
    run_preprocessing(max_clips=args.max_clips)


if __name__ == "__main__":
    main()
