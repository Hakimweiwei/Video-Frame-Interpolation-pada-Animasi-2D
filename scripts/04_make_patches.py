import argparse
import json
import os
import shutil
import sys
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_SOBEL_X = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)


def compute_sobel_edge_map(img_t: torch.Tensor) -> torch.Tensor:
    """Peta magnitudo Sobel ternormalisasi [0, 1] pada tensor RGB [C, H, W]."""
    if img_t.max() > 1.0:
        img_t = img_t / 255.0
    gray = (0.299 * img_t[0] + 0.587 * img_t[1] + 0.114 * img_t[2]).unsqueeze(0).unsqueeze(0)
    grad_x = F.conv2d(gray, _SOBEL_X, padding=1)
    grad_y = F.conv2d(gray, _SOBEL_Y, padding=1)
    edge_map = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-12).squeeze(0)
    return torch.clamp(edge_map, 0.0, 1.0)


def _compute_4map_sat(frameA: torch.Tensor, frameB: torch.Tensor, frameC: torch.Tensor) -> torch.Tensor:
    """Bangun 2D Summed-Area Table [4, H+1, W+1] (diffAC, edgeB, diffAB, diffBC) sekali di GPU."""
    edge_map = compute_sobel_edge_map(frameB).squeeze(0)
    diff_ac = torch.abs(frameA - frameC).mean(dim=0) * 255.0
    diff_ab = torch.abs(frameA - frameB).mean(dim=0) * 255.0
    diff_bc = torch.abs(frameB - frameC).mean(dim=0) * 255.0
    maps = torch.stack([diff_ac, edge_map, diff_ab, diff_bc], dim=0).double()
    return F.pad(maps, (1, 0, 1, 0)).cumsum(dim=1).cumsum(dim=2)


def _select_crops_from_sat(
    sat: torch.Tensor,
    h: int,
    w: int,
    patch_size: int,
    n_crops: int,
    stride: int,
    THRESHOLD_MA: float,
    THRESHOLD_EDGE_MIN: float,
    THRESHOLD_COMBINED_MIN: float,
    max_asym_ratio: float,
    min_step_mae: float,
    enforce_symmetry: bool,
) -> List[Tuple[int, int, float, float, float]]:
    """Evaluasi seluruh jendela kandidat dalam O(1) per kotak dari 2D integral image + NMS IoU < 0.5."""
    n_y = (h - patch_size) // stride + 1
    n_x = (w - patch_size) // stride + 1
    if n_y <= 0 or n_x <= 0:
        return []

    ys = torch.arange(n_y, device=sat.device) * stride
    xs = torch.arange(n_x, device=sat.device) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    y1, x1 = grid_y + patch_size, grid_x + patch_size
    area = float(patch_size * patch_size)
    means = (sat[:, y1, x1] - sat[:, grid_y, x1] - sat[:, y1, grid_x] + sat[:, grid_y, grid_x]) / area
    means_f = means.float().reshape(4, -1)

    motion_scores = means_f[0]
    edge_scores = means_f[1]
    mae_ab_p = means_f[2]
    mae_bc_p = means_f[3]
    combined_scores = motion_scores * edge_scores

    lo_p = torch.minimum(mae_ab_p, mae_bc_p)
    hi_p = torch.maximum(mae_ab_p, mae_bc_p)
    patch_asym_ratio = hi_p / lo_p.clamp(min=0.5)

    coord_y, coord_x = grid_y.flatten(), grid_x.flatten()
    sym_ratio_ok = patch_asym_ratio <= max_asym_ratio
    sym_full_ok = sym_ratio_ok & (lo_p >= min_step_mae)

    valid_mask = (
        (motion_scores >= THRESHOLD_MA)
        & (edge_scores >= THRESHOLD_EDGE_MIN)
        & (combined_scores >= THRESHOLD_COMBINED_MIN)
    )
    if enforce_symmetry:
        valid_mask = valid_mask & sym_full_ok

    if not bool(valid_mask.any()) and combined_scores.numel() > 0:
        if enforce_symmetry:
            if not bool(sym_ratio_ok.any()):
                return []
            masked_scores = torch.where(sym_ratio_ok, combined_scores, torch.full_like(combined_scores, -1.0))
            best_idx = int(torch.argmax(masked_scores).item())
        else:
            best_idx = int(torch.argmax(combined_scores).item())
        return [(
            int(coord_x[best_idx].item()),
            int(coord_y[best_idx].item()),
            float(combined_scores[best_idx].item()),
            float(motion_scores[best_idx].item()),
            float(edge_scores[best_idx].item()),
        )]

    scored = list(zip(
        combined_scores[valid_mask].cpu().tolist(),
        motion_scores[valid_mask].cpu().tolist(),
        edge_scores[valid_mask].cpu().tolist(),
        coord_x[valid_mask].cpu().tolist(),
        coord_y[valid_mask].cpu().tolist(),
    ))
    scored.sort(reverse=True, key=lambda item: item[0])

    selected: List[Tuple[int, int, float, float, float]] = []
    selected_boxes: List[Tuple[int, int, int, int]] = []
    for combined, motion_s, edge_s, x, y in scored:
        box = (x, y, x + patch_size, y + patch_size)
        iou_max = max([compute_iou(box, b) for b in selected_boxes], default=0.0)
        if iou_max < 0.5:
            selected.append((x, y, combined, motion_s, edge_s))
            selected_boxes.append(box)
        if len(selected) >= n_crops:
            break
    return selected


def compute_iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return (inter / union) if union > 0 else 0.0


def motion_edge_aware_crop_gpu(
    frameA: torch.Tensor,
    frameB: torch.Tensor,
    frameC: torch.Tensor,
    patch_size: int = 384,
    n_crops: int = 2,
    stride: int = 64,
    THRESHOLD_MA: float = 2.0,
    THRESHOLD_EDGE_MIN: float = 0.02,
    THRESHOLD_COMBINED_MIN: float = 0.05,
    max_asym_ratio: float = config.MAX_PATCH_MOTION_ASYM_RATIO,
    min_step_mae: float = config.MIN_PATCH_STEP_MAE,
    enforce_symmetry: bool = True,
) -> List[Tuple[int, int, float, float, float]]:
    """Pilih hingga n_crops kotak berbobot gerak x edge dengan NMS IoU < 0.5 & guard simetri lokal A-B vs B-C."""
    h, w = frameB.shape[-2:]
    sat = _compute_4map_sat(frameA, frameB, frameC)
    return _select_crops_from_sat(
        sat, h, w, patch_size, n_crops, stride,
        THRESHOLD_MA, THRESHOLD_EDGE_MIN, THRESHOLD_COMBINED_MIN,
        max_asym_ratio, min_step_mae, enforce_symmetry,
    )


def motion_edge_aware_crop_multiscale_gpu(
    frameA: torch.Tensor,
    frameB: torch.Tensor,
    frameC: torch.Tensor,
    patch_size: int = 384,
    wide_crop_size: int = 768,
    n_crops_normal: int = 2,
    n_crops_wide: int = 1,
    stride: int = 64,
    THRESHOLD_MA: float = 2.0,
    THRESHOLD_EDGE_MIN: float = 0.02,
    THRESHOLD_COMBINED_MIN: float = 0.05,
    max_asym_ratio: float = config.MAX_PATCH_MOTION_ASYM_RATIO,
    min_step_mae: float = config.MIN_PATCH_STEP_MAE,
    enforce_symmetry: bool = True,
    return_tensors: bool = True,
) -> List[dict]:
    """Ekstrak patch multi-skala (2 normal 384 + 1 wide 768->384) dari 1 integral image GPU bersama."""
    h, w = frameB.shape[-2:]
    sat = _compute_4map_sat(frameA, frameB, frameC)
    selected_normal = _select_crops_from_sat(
        sat, h, w, patch_size, n_crops_normal, stride,
        THRESHOLD_MA, THRESHOLD_EDGE_MIN, THRESHOLD_COMBINED_MIN,
        max_asym_ratio, min_step_mae, enforce_symmetry,
    )
    selected_wide = _select_crops_from_sat(
        sat, h, w, wide_crop_size, n_crops_wide, stride * 2,
        THRESHOLD_MA, THRESHOLD_EDGE_MIN, THRESHOLD_COMBINED_MIN,
        max_asym_ratio, min_step_mae, enforce_symmetry,
    )

    patches: List[dict] = []
    for x, y, _, motion_s, edge_s in selected_normal:
        patches.append({
            "scale": "normal", "x": x, "y": y,
            "frameA": frameA[:, y : y + patch_size, x : x + patch_size] if return_tensors else None,
            "frameB": frameB[:, y : y + patch_size, x : x + patch_size] if return_tensors else None,
            "frameC": frameC[:, y : y + patch_size, x : x + patch_size] if return_tensors else None,
            "motion_score": motion_s, "edge_score": edge_s,
        })

    for x, y, _, motion_s, edge_s in selected_wide:
        if return_tensors:
            cropA = frameA[:, y : y + wide_crop_size, x : x + wide_crop_size]
            cropB = frameB[:, y : y + wide_crop_size, x : x + wide_crop_size]
            cropC = frameC[:, y : y + wide_crop_size, x : x + wide_crop_size]
            rA = F.interpolate(cropA.unsqueeze(0), size=(patch_size, patch_size), mode="bilinear", align_corners=False, antialias=True).squeeze(0)
            rB = F.interpolate(cropB.unsqueeze(0), size=(patch_size, patch_size), mode="bilinear", align_corners=False, antialias=True).squeeze(0)
            rC = F.interpolate(cropC.unsqueeze(0), size=(patch_size, patch_size), mode="bilinear", align_corners=False, antialias=True).squeeze(0)
        else:
            rA = rB = rC = None
        patches.append({
            "scale": "wide", "x": x, "y": y,
            "frameA": rA, "frameB": rB, "frameC": rC,
            "motion_score": motion_s, "edge_score": edge_s,
        })
    return patches


def _clear_dir_keep_gitkeep(directory: Path) -> None:
    if not directory.exists():
        return
    for item in list(directory.iterdir()):
        if item.name == ".gitkeep":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def cleanup_non_train_folders() -> None:
    """Pastikan 05_PATCHES_384/val dan test tetap kosong sesuai Blueprint; bersihkan train & val_1080p lama."""
    for legacy_split in ("val", "test"):
        _clear_dir_keep_gitkeep(config.PATCHES_DIR / legacy_split)
    _clear_dir_keep_gitkeep(config.VAL_1080P_DIR)
    _clear_dir_keep_gitkeep(config.PATCHES_TRAIN_DIR)


def _resolve_video_and_indices(row: pd.Series) -> Tuple[Path, int, int, int]:
    vstr = str(row.get("video_path", "")).strip()
    if not vstr:
        vstr = str(row["frame_A_path"]).split("#frame=")[0]
    return config.resolve_path(vstr), int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])


def _tensor_to_rgb_uint8(t: torch.Tensor) -> np.ndarray:
    return (t.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def _write_triplet_webp_pair(
    pA: Path, pB: Path, pC: Path, arrA: np.ndarray, arrB: np.ndarray, arrC: np.ndarray, do_verify: bool
) -> float:
    config.save_lossless_webp_rgb(pA, arrA)
    config.save_lossless_webp_rgb(pB, arrB)
    config.save_lossless_webp_rgb(pC, arrC)
    if not do_verify:
        return 0.0
    worst = 0.0
    for path_check, ref_arr in ((pA, arrA), (pB, arrB), (pC, arrC)):
        loaded = config.load_rgb_uint8(path_check)
        err = float(np.mean(np.abs(loaded.astype(np.float32) - ref_arr.astype(np.float32))))
        if err > 0.0:
            raise RuntimeError(f"WebP lossless verification failed on {path_check.name}: MAE={err}")
        worst = max(worst, err)
    return worst


def _score_and_crop_split(
    split_name: str,
    csv_path: Path,
    verify_lossless: bool = False,
    io_workers: int = config.PATCH_IO_WORKERS,
) -> Tuple[pd.DataFrame, float, int]:
    """Streaming MP4 per clip_id dengan prefetch paralel untuk hitung skor Motion-Edge; simpan WebP lossless cepat khusus train."""
    df = pd.read_csv(csv_path, keep_default_na=False)
    if df.empty:
        return df, 0.0, 0

    for col in ("n_patches_normal_generated", "n_patches_wide_generated"):
        if col not in df.columns:
            df[col] = 0
    for col in ("motion_score", "edge_score"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    save_patches = (split_name == "train")
    if save_patches:
        config.PATCHES_TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    # Kelompokkan baris per clip_id agar 1 klip video cukup dibaca sekali sekuensial
    clip_groups: Dict[str, List[Tuple[int, Path, int, int, int]]] = {}
    for idx, row in df.iterrows():
        vpath, ia, ib, ic = _resolve_video_and_indices(row)
        clip_groups.setdefault(str(row["clip_id"]), []).append((idx, vpath, ia, ib, ic))

    max_mae = 0.0
    n_verified = 0
    verify_budget_triplets = 20 if verify_lossless else 0
    submitted_verify = 0
    pending_futures: List[Future] = []
    max_pending = max(32, io_workers * 6)
    skipped_asym_triplets = 0

    print(
        f"[{split_name}] Streaming MP4 ({len(df)} triplets across {len(clip_groups)} clips, "
        f"io_workers={io_workers}, patch_asym<={config.MAX_PATCH_MOTION_ASYM_RATIO})..."
    )
    executor = ThreadPoolExecutor(max_workers=max(1, io_workers)) if save_patches else None
    clip_items_list = list(clip_groups.values())
    try:
        with ThreadPoolExecutor(max_workers=2) as read_exec:
            read_queue: deque[Tuple[List[Tuple[int, Path, int, int, int]], Future]] = deque()
            clip_iter = iter(clip_items_list)

            def _enqueue_clip() -> bool:
                try:
                    c_items = next(clip_iter)
                except StopIteration:
                    return False
                vp = c_items[0][1]
                req = set()
                for _, _, a_i, b_i, c_i in c_items:
                    req.update((a_i, b_i, c_i))
                read_queue.append((c_items, read_exec.submit(config.read_video_frames_rgb_dict, vp, req)))
                return True

            for _ in range(3):
                if not _enqueue_clip():
                    break

            with tqdm(total=len(clip_items_list)) as pbar:
                while read_queue:
                    items, rf = read_queue.popleft()
                    _enqueue_clip()
                    frames_rgb = rf.result()

                    gpu_cache: Dict[int, torch.Tensor] = {}

                    def _get_gpu_frame(fidx: int) -> torch.Tensor:
                        t = gpu_cache.get(fidx)
                        if t is None:
                            if len(gpu_cache) >= 32:
                                gpu_cache.clear()
                            t = torch.from_numpy(frames_rgb[fidx]).to(device, non_blocking=True).float().permute(2, 0, 1) / 255.0
                            gpu_cache[fidx] = t
                        return t

                    for idx, _, ia, ib, ic in items:
                        if ia not in frames_rgb or ib not in frames_rgb or ic not in frames_rgb:
                            continue
                        t_A = _get_gpu_frame(ia)
                        t_B = _get_gpu_frame(ib)
                        t_C = _get_gpu_frame(ic)

                        patches = motion_edge_aware_crop_multiscale_gpu(
                            t_A, t_B, t_C,
                            patch_size=config.PATCH_SIZE,
                            wide_crop_size=config.WIDE_CROP_SIZE,
                            n_crops_normal=config.N_CROPS_NORMAL,
                            n_crops_wide=config.N_CROPS_WIDE,
                            stride=config.STRIDE,
                            THRESHOLD_MA=config.THRESHOLD_MA,
                            THRESHOLD_EDGE_MIN=config.THRESHOLD_EDGE_MIN,
                            THRESHOLD_COMBINED_MIN=config.THRESHOLD_COMBINED_MIN,
                            max_asym_ratio=config.MAX_PATCH_MOTION_ASYM_RATIO,
                            min_step_mae=config.MIN_PATCH_STEP_MAE,
                            enforce_symmetry=True,
                            return_tensors=save_patches,
                        )

                        n_norm = n_wide = 0
                        tid = str(df.at[idx, "triplet_id"])
                        gid = str(df.at[idx, "Series_Group_ID"]).strip() or "UNGROUPED"
                        cid_str = str(df.at[idx, "clip_id"]).strip() or "CLIP_UNKNOWN"
                        patch_sub_dir = config.PATCHES_TRAIN_DIR / gid / cid_str
                        if save_patches and patches:
                            patch_sub_dir.mkdir(parents=True, exist_ok=True)
                        elif save_patches and not patches:
                            skipped_asym_triplets += 1
                        for crop_idx, p in enumerate(patches):
                            scale = p["scale"]
                            if save_patches and executor is not None:
                                if scale == "normal":
                                    px, py = p["x"], p["y"]
                                    ps = config.PATCH_SIZE
                                    arrA = frames_rgb[ia][py : py + ps, px : px + ps].copy()
                                    arrB = frames_rgb[ib][py : py + ps, px : px + ps].copy()
                                    arrC = frames_rgb[ic][py : py + ps, px : px + ps].copy()
                                else:
                                    arrA = _tensor_to_rgb_uint8(p["frameA"])
                                    arrB = _tensor_to_rgb_uint8(p["frameB"])
                                    arrC = _tensor_to_rgb_uint8(p["frameC"])
                                prefix = f"{tid}_scale{scale}_c{crop_idx:02d}"
                                pA = patch_sub_dir / f"{prefix}_A.webp"
                                pB = patch_sub_dir / f"{prefix}_B.webp"
                                pC = patch_sub_dir / f"{prefix}_C.webp"
                                do_ver = submitted_verify < verify_budget_triplets
                                if do_ver:
                                    submitted_verify += 1
                                    n_verified += 3
                                fut = executor.submit(_write_triplet_webp_pair, pA, pB, pC, arrA, arrB, arrC, do_ver)
                                pending_futures.append(fut)
                                if len(pending_futures) >= max_pending:
                                    for done_f in pending_futures[: io_workers * 2]:
                                        max_mae = max(max_mae, float(done_f.result()))
                                    pending_futures = pending_futures[io_workers * 2 :]
                            if scale == "normal":
                                n_norm += 1
                            elif scale == "wide":
                                n_wide += 1

                        df.at[idx, "n_patches_normal_generated"] = n_norm
                        df.at[idx, "n_patches_wide_generated"] = n_wide
                        if patches:
                            df.at[idx, "motion_score"] = float(np.mean([p["motion_score"] for p in patches]))
                            df.at[idx, "edge_score"] = float(np.mean([p["edge_score"] for p in patches]))
                        else:
                            df.at[idx, "motion_score"] = float((torch.abs(t_A - t_C).mean() * 255.0).item())
                            df.at[idx, "edge_score"] = float(compute_sobel_edge_map(t_B).mean().item())
                    gpu_cache.clear()
                    del frames_rgb
                    pbar.update(1)

        for done_f in pending_futures:
            max_mae = max(max_mae, float(done_f.result()))
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    if save_patches:
        tot_norm = int(pd.to_numeric(df["n_patches_normal_generated"], errors="coerce").fillna(0).sum())
        tot_wide = int(pd.to_numeric(df["n_patches_wide_generated"], errors="coerce").fillna(0).sum())
        print(
            f"[train] Selesai: normal_patches={tot_norm:,}, wide_patches={tot_wide:,}, "
            f"triplets_skipped_local_asym={skipped_asym_triplets:,}"
        )

    return df, max_mae, n_verified


def compute_train_thresholds(df_train: pd.DataFrame) -> dict:
    """Hitung ambang Otsu (utama), Median, dan Tercile (persentil 66.7%) murni dari split train."""
    m_vals = df_train["motion_score"].astype(float).values
    e_vals = df_train["edge_score"].astype(float).values

    m_med = float(np.median(m_vals))
    e_med = float(np.median(e_vals))
    m_ter = float(np.percentile(m_vals, 200.0 / 3.0))
    e_ter = float(np.percentile(e_vals, 200.0 / 3.0))

    m_otsu = config.compute_otsu_threshold(m_vals)
    e_otsu = config.compute_otsu_threshold(e_vals)

    m_method = "otsu"
    if m_otsu <= float(np.min(m_vals)) or m_otsu >= float(np.max(m_vals)):
        m_otsu = m_med
        m_method = "median_fallback_unimodal"

    e_method = "otsu"
    if e_otsu <= float(np.min(e_vals)) or e_otsu >= float(np.max(e_vals)):
        e_otsu = e_med
        e_method = "median_fallback_unimodal"

    return {
        "motion": {"otsu": m_otsu, "otsu_method": m_method, "median": m_med, "tercile_q67": m_ter},
        "edge": {"otsu": e_otsu, "otsu_method": e_method, "median": e_med, "tercile_q67": e_ter},
    }


def apply_categories(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    if df.empty:
        return df
    m_th = float(thresholds["motion"]["otsu"])
    e_th = float(thresholds["edge"]["otsu"])
    df["motion_category"] = np.where(df["motion_score"].astype(float) > m_th, "High", "Low")
    df["edge_category"] = np.where(df["edge_score"].astype(float) > e_th, "High", "Low")
    return df


def export_val_1080p(df_val: pd.DataFrame, max_export: int) -> None:
    """Ekspor subset terstratifikasi val full-frame 1080p WebP lossless + val_manifest.csv untuk Colab."""
    config.VAL_1080P_DIR.mkdir(parents=True, exist_ok=True)
    if df_val.empty:
        pd.DataFrame().to_csv(config.CSV_VAL_MANIFEST, index=False)
        return

    df_val = df_val.copy()
    if len(df_val) > max_export > 0:
        strata = df_val.groupby(["Series_Group_ID", "motion_category"], group_keys=False)
        parts = []
        frac = max_export / len(df_val)
        for _, grp in strata:
            n_pick = max(1, int(round(len(grp) * frac)))
            parts.append(grp.sample(n=min(len(grp), n_pick), random_state=config.SEED))
        df_sub = pd.concat(parts, ignore_index=True)
        if len(df_sub) > max_export:
            df_sub = df_sub.sample(n=max_export, random_state=config.SEED).reset_index(drop=True)
    else:
        df_sub = df_val.reset_index(drop=True)

    clip_groups: Dict[str, List[Tuple[int, Path, int, int, int]]] = {}
    for idx, row in df_sub.iterrows():
        vpath, ia, ib, ic = _resolve_video_and_indices(row)
        clip_groups.setdefault(str(row["clip_id"]), []).append((idx, vpath, ia, ib, ic))

    manifest_rows: List[dict] = []
    print(f"[val_1080p] Mengekspor {len(df_sub)} frame validasi 1080p WebP lossless untuk Colab...")
    with ThreadPoolExecutor(max_workers=config.PATCH_IO_WORKERS) as val_exec:
        val_futs: List[Future] = []
        for _, items in tqdm(clip_groups.items(), total=len(clip_groups)):
            vpath = items[0][1]
            needed = set()
            for _, _, ia, ib, ic in items:
                needed.update((ia, ib, ic))
            frames_rgb = config.read_video_frames_rgb_dict(vpath, needed)
            for idx, _, ia, ib, ic in items:
                row = df_sub.loc[idx]
                tid = str(row["triplet_id"])
                if ia not in frames_rgb or ib not in frames_rgb or ic not in frames_rgb:
                    continue
                val_grp_dir = config.VAL_1080P_DIR / (str(row["Series_Group_ID"]).strip() or "UNGROUPED")
                val_grp_dir.mkdir(parents=True, exist_ok=True)
                pA = val_grp_dir / f"{tid}_A.webp"
                pB = val_grp_dir / f"{tid}_B.webp"
                pC = val_grp_dir / f"{tid}_C.webp"
                val_futs.append(val_exec.submit(_write_triplet_webp_pair, pA, pB, pC, frames_rgb[ia], frames_rgb[ib], frames_rgb[ic], False))
                manifest_rows.append({
                    "triplet_id": tid,
                    "clip_id": str(row["clip_id"]),
                    "Series_Group_ID": str(row["Series_Group_ID"]),
                    "idx_A": ia, "idx_B": ib, "idx_C": ic,
                    "motion_score": float(row["motion_score"]),
                    "edge_score": float(row["edge_score"]),
                    "motion_category": str(row["motion_category"]),
                    "edge_category": str(row["edge_category"]),
                    "is_high_motion": str(row["motion_category"]) == "High",
                    "frame_A_rel": pA.relative_to(config.ROOT_DIR).as_posix(),
                    "frame_B_rel": pB.relative_to(config.ROOT_DIR).as_posix(),
                    "frame_C_rel": pC.relative_to(config.ROOT_DIR).as_posix(),
                })
        for vf in val_futs:
            vf.result()

    pd.DataFrame(manifest_rows).to_csv(config.CSV_VAL_MANIFEST, index=False)
    n_hm = sum(1 for r in manifest_rows if r["is_high_motion"])
    print(f"val_manifest.csv tersimpan: {len(manifest_rows)} triplets (High-Motion={n_hm}) -> {config.CSV_VAL_MANIFEST}")


def make_patches(val_max_export: int = config.VAL_MAX_TRIPLETS_EXPORT, verify_lossless: bool = False) -> None:
    config.set_seed()
    cleanup_non_train_folders()

    if not config.CSV_TRAIN_TRIPLETS.exists():
        print("train_triplets.csv tidak ditemukan. Jalankan 03_split_dataset.py lebih dulu.")
        return

    df_train, max_mae, n_ver = _score_and_crop_split("train", config.CSV_TRAIN_TRIPLETS, verify_lossless=verify_lossless)
    thresholds = compute_train_thresholds(df_train)
    config.JSON_SPLIT_THRESHOLDS.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print(f"Ambang batas split (train-only) disimpan: {config.JSON_SPLIT_THRESHOLDS}")
    print(
        f"  Motion Otsu={thresholds['motion']['otsu']:.3f} ({thresholds['motion']['otsu_method']}), "
        f"Median={thresholds['motion']['median']:.3f}, Tercile_Q67={thresholds['motion']['tercile_q67']:.3f}"
    )
    print(
        f"  Edge   Otsu={thresholds['edge']['otsu']:.4f} ({thresholds['edge']['otsu_method']}), "
        f"Median={thresholds['edge']['median']:.4f}, Tercile_Q67={thresholds['edge']['tercile_q67']:.4f}"
    )

    df_train = apply_categories(df_train, thresholds)
    df_train.to_csv(config.CSV_TRAIN_TRIPLETS, index=False)

    updated_dfs = [df_train]
    if config.CSV_VAL_TRIPLETS.exists():
        df_val, _, _ = _score_and_crop_split("val", config.CSV_VAL_TRIPLETS, verify_lossless=False)
        df_val = apply_categories(df_val, thresholds)
        df_val.to_csv(config.CSV_VAL_TRIPLETS, index=False)
        export_val_1080p(df_val, max_export=val_max_export)
        updated_dfs.append(df_val)

    if config.CSV_TEST_TRIPLETS.exists():
        df_test, _, _ = _score_and_crop_split("test", config.CSV_TEST_TRIPLETS, verify_lossless=False)
        df_test = apply_categories(df_test, thresholds)
        df_test.to_csv(config.CSV_TEST_TRIPLETS, index=False)
        updated_dfs.append(df_test)

    # Sinkronkan kembali skor, kategori, dan jumlah patch ke clean_triplets.csv
    if config.CSV_CLEAN_TRIPLETS.exists() and updated_dfs:
        df_clean = pd.read_csv(config.CSV_CLEAN_TRIPLETS, keep_default_na=False).set_index("triplet_id")
        df_upd = pd.concat(updated_dfs, ignore_index=True).set_index("triplet_id")
        cols = ["motion_score", "edge_score", "motion_category", "edge_category", "n_patches_normal_generated", "n_patches_wide_generated"]
        avail = [c for c in cols if c in df_upd.columns and c in df_clean.columns]
        df_clean.update(df_upd[avail])
        df_clean = df_clean.reset_index()
        for ic in ("n_patches_normal_generated", "n_patches_wide_generated"):
            if ic in df_clean.columns:
                df_clean[ic] = pd.to_numeric(df_clean[ic], errors="coerce").fillna(0).astype(int)
        df_clean.to_csv(config.CSV_CLEAN_TRIPLETS, index=False)

    if verify_lossless:
        print(f"Verifikasi WebP lossless ({n_ver} berkas dicek): max MAE = {max_mae:.1f} (BIT-EXACT)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Motion-Edge Aware Multi-Scale Cropping (WebP Lossless) & Val 1080p Export")
    parser.add_argument("--val-max-export", type=int, default=config.VAL_MAX_TRIPLETS_EXPORT, help="Maks triplet val 1080p diekspor untuk Colab.")
    parser.add_argument("--verify-lossless", action="store_true", help="Verifikasi bit-exact WebP lossless MAE == 0.0 setelah menulis.")
    args = parser.parse_args()
    make_patches(val_max_export=args.val_max_export, verify_lossless=args.verify_lossless)


if __name__ == "__main__":
    main()
