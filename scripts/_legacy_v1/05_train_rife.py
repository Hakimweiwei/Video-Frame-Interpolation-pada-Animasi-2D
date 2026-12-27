import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

try:
    import mlflow
except Exception:
    mlflow = None

try:
    import lpips
except Exception:
    lpips = None

try:
    import torchvision.models as tv_models
except Exception:
    tv_models = None

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config
from model.RIFE_HDv3 import Model
from model.warplayer import warp as rife_warp

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WARP_DISAGREE_TAU = 0.05
ASYM_WEIGHT_NORM_CONST = 0.783


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _sha256_lines(items: List[str]) -> str:
    h = hashlib.sha256()
    for item in items:
        h.update(item.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _stratified_sample_indices(keys: List[str], n_keep: int, seed: int) -> List[int]:
    """Sampling proporsional deterministik per stratum (largest-remainder) agar komposisi waralaba & gerak identik."""
    total = len(keys)
    if n_keep >= total:
        return list(range(total))
    if n_keep <= 0:
        return []

    buckets: Dict[str, List[int]] = {}
    for idx, key in enumerate(keys):
        buckets.setdefault(key, []).append(idx)

    ordered_keys = sorted(buckets.keys())
    quotas = {k: (len(buckets[k]) * n_keep) / float(total) for k in ordered_keys}
    alloc = {k: min(len(buckets[k]), int(math.floor(quotas[k]))) for k in ordered_keys}
    rem = n_keep - sum(alloc.values())

    if rem > 0:
        ranked = sorted(ordered_keys, key=lambda k: (-(quotas[k] - alloc[k]), k))
        for k in ranked:
            if rem <= 0:
                break
            if alloc[k] < len(buckets[k]):
                alloc[k] += 1
                rem -= 1

    rng = random.Random(seed)
    selected: List[int] = []
    for k in ordered_keys:
        take = alloc[k]
        if take > 0:
            selected.extend(rng.sample(buckets[k], take))
    return sorted(selected)


def _capture_rng_state(train_gen: torch.Generator) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "train_gen": train_gen.get_state(),
    }


def _restore_rng_state(rng_state: Optional[dict], train_gen: torch.Generator) -> None:
    if not rng_state:
        return
    try:
        if "python" in rng_state:
            random.setstate(rng_state["python"])
        if "numpy" in rng_state:
            np.random.set_state(rng_state["numpy"])
        if "torch" in rng_state:
            torch.set_rng_state(rng_state["torch"].detach().cpu().to(torch.uint8))
        if torch.cuda.is_available() and rng_state.get("cuda") is not None:
            torch.cuda.set_rng_state_all([s.detach().cpu().to(torch.uint8) for s in rng_state["cuda"]])
        if "train_gen" in rng_state:
            train_gen.set_state(rng_state["train_gen"].detach().cpu().to(torch.uint8))
    except Exception as exc:
        print(f"INFO: Gagal memulihkan sebagian state RNG ({exc}); generator per-epoch tetap deterministik.")


def _load_triplet_meta_map(csv_paths: List[Path]) -> Dict[str, Tuple[int, int, int, str, str]]:
    triplet_map: Dict[str, Tuple[int, int, int, str, str]] = {}
    for csv_path in csv_paths:
        if csv_path is not None and Path(csv_path).exists():
            df = pd.read_csv(csv_path, keep_default_na=False)
            if {"triplet_id", "idx_A", "idx_B", "idx_C"}.issubset(df.columns):
                has_sg = "Series_Group_ID" in df.columns
                has_mc = "motion_category" in df.columns
                cols = ["triplet_id", "idx_A", "idx_B", "idx_C"]
                if has_sg:
                    cols.append("Series_Group_ID")
                if has_mc:
                    cols.append("motion_category")
                for row in df[cols].itertuples(index=False, name=None):
                    tid = str(row[0])
                    if tid in triplet_map:
                        continue
                    ia, ib, ic = int(row[1]), int(row[2]), int(row[3])
                    idx_extra = 4
                    sg = str(row[idx_extra]) if has_sg else ""
                    if has_sg:
                        idx_extra += 1
                    mc = str(row[idx_extra]) if has_mc else ""
                    triplet_map[tid] = (ia, ib, ic, sg, mc)
    return triplet_map


# ==============================================================================
# DATASET (TRAIN PATCHES .WEBP/.PNG & VALIDATION FULL-FRAME 1080P)
# ==============================================================================
class TripletDataset(Dataset):
    """Dataset patch training 384x384 (.webp lossless / .png) dengan augmentasi VFI 0-byte dan stratifikasi pilot."""

    def __init__(
        self,
        patches_dir: Path,
        triplet_csv_paths: Optional[List[Path]] = None,
        augment: bool = True,
        pilot_fraction: float = 1.0,
    ):
        found: List[str] = []
        p_root = Path(patches_dir)
        if p_root.exists():
            for dirpath, _, filenames in os.walk(p_root):
                for fname in filenames:
                    if fname.endswith(("_A.webp", "_A.png")):
                        found.append(os.path.join(dirpath, fname))
        all_paths = sorted(found)

        if triplet_csv_paths is None:
            triplet_csv_paths = [config.CSV_TRAIN_TRIPLETS, config.CSV_CLEAN_TRIPLETS]
        self.triplet_map = _load_triplet_meta_map(triplet_csv_paths)

        if 0.0 < pilot_fraction < 1.0 and len(all_paths) > 1:
            n_keep = max(1, int(round(len(all_paths) * pilot_fraction)))
            strata_keys: List[str] = []
            for p in all_paths:
                tid = self._extract_triplet_id(p)
                meta = self.triplet_map.get(tid)
                sg = (meta[3] if meta and meta[3] else Path(p).parent.name)
                mc = (meta[4] if meta and meta[4] else "Unknown")
                strata_keys.append(f"{sg}|{mc}")
            indices = _stratified_sample_indices(strata_keys, n_keep, config.SEED)
            self.patch_A_paths = [all_paths[i] for i in indices]
        else:
            self.patch_A_paths = all_paths

        self.strata_counts: Dict[str, int] = {}
        self.subset_ids: List[str] = []
        for p in self.patch_A_paths:
            pp = Path(p)
            self.subset_ids.append(f"{pp.parent.name}/{pp.name}")
            tid = self._extract_triplet_id(p)
            meta = self.triplet_map.get(tid)
            sg = (meta[3] if meta and meta[3] else pp.parent.name)
            mc = (meta[4] if meta and meta[4] else "Unknown")
            sk = f"{sg}|{mc}"
            self.strata_counts[sk] = self.strata_counts.get(sk, 0) + 1
        self.subset_hash = _sha256_lines(self.subset_ids)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.patch_A_paths)

    @staticmethod
    def _extract_triplet_id(path_a: str) -> str:
        stem = Path(path_a).stem
        if "_scale" in stem:
            return stem.split("_scale")[0]
        if stem.endswith("_A"):
            return stem[:-2]
        return stem

    @staticmethod
    def _rgb_to_tensor(rgb_u8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(rgb_u8).permute(2, 0, 1).float().div_(255.0)

    def __getitem__(self, idx: int):
        path_a = self.patch_A_paths[idx]
        suffix = "_A.webp" if path_a.endswith("_A.webp") else "_A.png"
        ext = ".webp" if suffix == "_A.webp" else ".png"
        path_b = path_a[:-len(suffix)] + f"_B{ext}"
        path_c = path_a[:-len(suffix)] + f"_C{ext}"

        img_a = self._rgb_to_tensor(config.load_rgb_uint8(path_a))
        img_b = self._rgb_to_tensor(config.load_rgb_uint8(path_b))
        img_c = self._rgb_to_tensor(config.load_rgb_uint8(path_c))

        triplet_id = self._extract_triplet_id(path_a)
        if triplet_id in self.triplet_map:
            ia, ib, ic, _, _ = self.triplet_map[triplet_id]
            timestep = config.compute_dynamic_timestep(ia, ib, ic)
        else:
            timestep = 0.5

        if self.augment:
            if random.random() < 0.5:
                img_a = torch.flip(img_a, dims=[2])
                img_b = torch.flip(img_b, dims=[2])
                img_c = torch.flip(img_c, dims=[2])
            if random.random() < 0.5:
                img_a = torch.flip(img_a, dims=[1])
                img_b = torch.flip(img_b, dims=[1])
                img_c = torch.flip(img_c, dims=[1])
            if random.random() < 0.5:
                img_a, img_c = img_c, img_a
                timestep = max(0.01, min(0.99, 1.0 - timestep))

        return img_a, img_c, img_b, torch.tensor(timestep, dtype=torch.float32)


class ValidationFullFrameDataset(Dataset):
    """
    Validasi 1080p full-frame (menggantikan center-crop buta 384x384):
    Membaca val_1080p/*.webp dari val_manifest.csv (siap Colab & lokal) atau fallback streaming MP4 lokal.
    Jika max_samples diberikan, sampling dilakukan terstratifikasi deterministik per (Series_Group_ID, is_hm).
    """

    def __init__(self, data_root: Path, max_samples: Optional[int] = None):
        self.data_root = data_root
        self.records: List[dict] = []
        self.subset_ids: List[str] = []
        self.subset_hash: str = ""
        self.strata_counts: Dict[str, int] = {}

        manifest_path = data_root / "05_PATCHES_384" / "val_1080p" / "val_manifest.csv"
        val_csv = data_root / "04_TRIPLETS" / "val_triplets.csv"
        candidates: List[dict] = []

        if manifest_path.exists():
            df = pd.read_csv(manifest_path, keep_default_na=False)
            if not df.empty:
                for _, row in df.iterrows():
                    pa = data_root / row["frame_A_rel"]
                    pb = data_root / row["frame_B_rel"]
                    pc = data_root / row["frame_C_rel"]
                    if pa.exists() and pb.exists() and pc.exists():
                        t = config.compute_dynamic_timestep(row["idx_A"], row["idx_B"], row["idx_C"])
                        hm = str(row["is_high_motion"]).strip().lower() in ("true", "1", "yes")
                        sg = str(row.get("Series_Group_ID", "")).strip() or pa.parent.name
                        tid = str(row.get("triplet_id", "")).strip() or pa.stem.replace("_A", "")
                        candidates.append({
                            "mode": "img", "pa": str(pa), "pb": str(pb), "pc": str(pc),
                            "t": t, "hm": hm, "series_group": sg, "triplet_id": tid,
                        })
        elif val_csv.exists():
            df = pd.read_csv(val_csv, keep_default_na=False)
            if not df.empty:
                for _, row in df.iterrows():
                    vstr = str(row.get("video_path", "")).strip() or str(row["frame_A_path"]).split("#frame=")[0]
                    vp = Path(vstr) if Path(vstr).is_absolute() else (data_root / vstr)
                    if vp.exists():
                        t = config.compute_dynamic_timestep(row["idx_A"], row["idx_B"], row["idx_C"])
                        hm = str(row.get("motion_category", "")).strip() == "High"
                        sg = str(row.get("Series_Group_ID", "")).strip() or vp.parent.name
                        tid = str(row.get("triplet_id", "")).strip()
                        candidates.append({
                            "mode": "mp4", "vp": str(vp),
                            "ia": int(row["idx_A"]), "ib": int(row["idx_B"]), "ic": int(row["idx_C"]),
                            "t": t, "hm": hm, "series_group": sg, "triplet_id": tid,
                        })

        candidates.sort(key=lambda r: (r["series_group"], r["triplet_id"]))
        if max_samples is not None and 0 < max_samples < len(candidates):
            strata_keys = [f"{r['series_group']}|{'High' if r['hm'] else 'Low'}" for r in candidates]
            idxs = _stratified_sample_indices(strata_keys, max_samples, config.SEED)
            self.records = [candidates[i] for i in idxs]
        else:
            self.records = candidates

        for r in self.records:
            r["lm_lpips"] = False
            self.subset_ids.append(r["triplet_id"])
            sk = f"{r['series_group']}|{'High' if r['hm'] else 'Low'}"
            self.strata_counts[sk] = self.strata_counts.get(sk, 0) + 1
        self.subset_hash = _sha256_lines(self.subset_ids)

        # Pilih subset tetap maksimal 15 frame Low-Motion terstratifikasi untuk diagnostik val_lm_lpips
        lm_indices = [i for i, r in enumerate(self.records) if not r["hm"]]
        if lm_indices:
            lm_keys = [self.records[i]["series_group"] for i in lm_indices]
            pick_local = _stratified_sample_indices(lm_keys, min(15, len(lm_indices)), config.SEED)
            self.lm_lpips_ids = []
            for li in pick_local:
                rec_idx = lm_indices[li]
                self.records[rec_idx]["lm_lpips"] = True
                self.lm_lpips_ids.append(self.records[rec_idx]["triplet_id"])
        else:
            self.lm_lpips_ids = []

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        if rec["mode"] == "img":
            a = config.load_rgb_uint8(rec["pa"])
            b = config.load_rgb_uint8(rec["pb"])
            c = config.load_rgb_uint8(rec["pc"])
        else:
            fd = config.read_video_frames_rgb_dict(rec["vp"], [rec["ia"], rec["ib"], rec["ic"]])
            a, b, c = fd[rec["ia"]], fd[rec["ib"]], fd[rec["ic"]]

        t_a = torch.from_numpy(a).permute(2, 0, 1).float().div_(255.0)
        t_b = torch.from_numpy(b).permute(2, 0, 1).float().div_(255.0)
        t_c = torch.from_numpy(c).permute(2, 0, 1).float().div_(255.0)
        return (
            t_a,
            t_c,
            t_b,
            torch.tensor(rec["t"], dtype=torch.float32),
            torch.tensor(bool(rec["hm"]), dtype=torch.bool),
            torch.tensor(bool(rec.get("lm_lpips", False)), dtype=torch.bool),
        )


# ==============================================================================
# LOSS FUNCTIONS & SMOOTHNESS REGULARIZATION
# ==============================================================================
class CharbonnierLoss(nn.Module):
    def __init__(self, epsilon: float = 1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - gt) ** 2 + self.epsilon))


def sobel_edge_loss_rgb(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
    losses = []
    for c in range(3):
        pc, gc = pred[:, c : c + 1], gt[:, c : c + 1]
        losses.append(
            F.l1_loss(F.conv2d(pc, sobel_x, padding=1), F.conv2d(gc, sobel_x, padding=1))
            + F.l1_loss(F.conv2d(pc, sobel_y, padding=1), F.conv2d(gc, sobel_y, padding=1))
        )
    return sum(losses) / len(losses)


class ColorConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=8, stride=8)
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return self.l1(self.pool(pred), self.pool(gt))


class CombinedLoss(nn.Module):
    def __init__(self, lambda_edge: float = 0.1, lambda_color: float = 0.05):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.color = ColorConsistencyLoss()
        self.lambda_edge = lambda_edge
        self.lambda_color = lambda_color

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return self.charb(pred, gt) + self.lambda_edge * sobel_edge_loss_rgb(pred, gt) + self.lambda_color * self.color(pred, gt)


class LaplacianPyramidLoss(nn.Module):
    """Piramida Laplacian 5-level (6 pita frekuensi, bobot merata) non-VGG/non-SSIM dalam float32 (aman 1080p ganjil)."""

    def __init__(self, max_levels: int = 5, channels: int = 3):
        super().__init__()
        self.max_levels = max_levels
        self.channels = channels
        k = torch.tensor(
            [
                [1.0, 4.0, 6.0, 4.0, 1.0],
                [4.0, 16.0, 24.0, 16.0, 4.0],
                [6.0, 24.0, 36.0, 24.0, 6.0],
                [4.0, 16.0, 24.0, 16.0, 4.0],
                [1.0, 4.0, 6.0, 4.0, 1.0],
            ],
            dtype=torch.float32,
        ) / 256.0
        self.register_buffer("kernel", k.repeat(channels, 1, 1, 1))

    def _downsample(self, img: torch.Tensor) -> torch.Tensor:
        k = self.kernel.to(device=img.device, dtype=img.dtype)
        return F.conv2d(F.pad(img, (2, 2, 2, 2), mode="reflect"), k, groups=self.channels)[:, :, ::2, ::2]

    def _upsample(self, img: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        n, c, h, w = img.shape
        cc = torch.cat([img, torch.zeros_like(img)], dim=3).view(n, c, h, w * 2)
        cc = cc.permute(0, 1, 3, 2)
        cc = torch.cat([cc, torch.zeros_like(cc)], dim=3).view(n, c, w * 2, h * 2).permute(0, 1, 3, 2)
        k = self.kernel.to(device=img.device, dtype=img.dtype) * 4.0
        up = F.conv2d(F.pad(cc, (2, 2, 2, 2), mode="reflect"), k, groups=c)
        return up[:, :, :target_h, :target_w]

    def _pyramid(self, img: torch.Tensor) -> List[torch.Tensor]:
        cur = img
        pyr: List[torch.Tensor] = []
        for _ in range(self.max_levels):
            if cur.shape[2] < 4 or cur.shape[3] < 4:
                break
            down = self._downsample(cur)
            up = self._upsample(down, cur.shape[2], cur.shape[3])
            pyr.append(cur - up)
            cur = down
        pyr.append(cur)
        return pyr

    def forward_per_sample(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            p_pyr = self._pyramid(pred.float())
            g_pyr = self._pyramid(gt.float())
            losses = [torch.abs(p_lv - g_lv).mean(dim=(1, 2, 3)) for p_lv, g_lv in zip(p_pyr, g_pyr)]
            return sum(losses) / float(len(losses))

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return self.forward_per_sample(pred, gt).mean()


class CensusTernaryLoss(nn.Module):
    """7x7 Ternary Census Transform (non-VGG/non-SSIM) dalam float32 pada skala [0, 255] agar bebas overflow fp16 & redaman."""

    def __init__(self, patch_size: int = 7, eps: float = 0.81):
        super().__init__()
        self.patch_size = patch_size
        self.pad = patch_size // 2
        self.eps = eps
        out_ch = patch_size * patch_size
        w = np.eye(out_ch, dtype=np.float32).reshape((patch_size, patch_size, 1, out_ch))
        w = np.transpose(w, (3, 2, 0, 1))
        self.register_buffer("w", torch.from_numpy(w))

    @staticmethod
    def _rgb2gray(rgb: torch.Tensor) -> torch.Tensor:
        return 0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]

    def _transform(self, gray: torch.Tensor) -> torch.Tensor:
        w = self.w.to(device=gray.device, dtype=gray.dtype)
        patches = F.conv2d(gray, w, padding=self.pad, bias=None)
        transf = patches - gray
        return transf / torch.sqrt(self.eps + transf * transf)

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            p_gray = self._rgb2gray(pred.float() * 255.0)
            g_gray = self._rgb2gray(gt.float() * 255.0)
            t1 = self._transform(p_gray)
            t2 = self._transform(g_gray)
            dist = (t1 - t2) ** 2
            hamming = torch.mean(dist / (0.1 + dist), dim=1, keepdim=True)
            n, _, h, w_dim = hamming.shape
            if h > 2 and w_dim > 2:
                inner = torch.ones((n, 1, h - 2, w_dim - 2), device=hamming.device, dtype=hamming.dtype)
                valid = F.pad(inner, [1, 1, 1, 1])
                return (hamming * valid).mean()
            return hamming.mean()


class LapCensusValLoss(nn.Module):
    """Fungsi validasi Jalur B (non-VGG/non-SSIM): lambda_lap * Lap_unw + lambda_census * Ternary255."""

    def __init__(self, lambda_lap: float = 0.7, lambda_census: float = 0.05):
        super().__init__()
        self.lap = LaplacianPyramidLoss(max_levels=5, channels=3)
        self.census = CensusTernaryLoss(patch_size=7, eps=0.81)
        self.lambda_lap = lambda_lap
        self.lambda_census = lambda_census

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return self.lambda_lap * self.lap(pred, gt) + self.lambda_census * self.census(pred, gt)


def occlusion_aware_warp_min_loss(w0: torch.Tensor, w1: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Supervisi best-of-two warp sadar-oklusi: min(|w0 - gt|_1, |w1 - gt|_1) dalam float32."""
    with torch.amp.autocast("cuda", enabled=False):
        gt_f = gt.float()
        e0 = torch.abs(w0.float() - gt_f).mean(dim=1, keepdim=True)
        e1 = torch.abs(w1.float() - gt_f).mean(dim=1, keepdim=True)
        return torch.minimum(e0, e1).mean()


def visibility_guided_mask_loss(
    mask_logit: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    gt: torch.Tensor,
    delta: float = 0.04,
    tau: float = 0.05,
    max_weight: float = 0.3,
) -> torch.Tensor:
    """
    Supervisi ketegasan mask anti-ghost (3x3-smoothed error + dead-zone margin delta + target lembut tau) dalam float32.
    Area selaras (|e0 - e1| <= delta) mendapat bobot 0 agar bebas hard seam; area disagree/oklusi terdorong tegas ke warp terbaik.
    """
    with torch.amp.autocast("cuda", enabled=False):
        gt_f = gt.float()
        e0_raw = torch.abs(w0.detach().float() - gt_f).mean(dim=1, keepdim=True)
        e1_raw = torch.abs(w1.detach().float() - gt_f).mean(dim=1, keepdim=True)
        e0 = F.avg_pool2d(e0_raw, kernel_size=3, stride=1, padding=1)
        e1 = F.avg_pool2d(e1_raw, kernel_size=3, stride=1, padding=1)
        w_vis = (torch.abs(e0 - e1) - delta).clamp(min=0.0, max=max_weight).detach()
        y_star = torch.sigmoid((e1 - e0) / tau).detach()
        bce = F.binary_cross_entropy_with_logits(mask_logit.float(), y_star, reduction="none")
        return (bce * w_vis).mean()


class AlexRawCosineLoss(nn.Module):
    """
    Channel-normalized cosine distance pada fitur AlexNet ImageNet-1K murni (NON-VGG, NON-BAPPS/LPIPS, NON-SSIM).
    Aman di float32 (smooth L2 norm sqrt(sum(x^2)+1e-4) anti-spike dead-ReLU) dan menjaga RNG global deterministik.
    """

    def __init__(self, taps: Tuple[int, ...] = (1, 4, 7, 9, 11)):
        super().__init__()
        if tv_models is None:
            raise RuntimeError("torchvision.models diperlukan untuk AlexRawCosineLoss.")
        py_s = random.getstate()
        np_s = np.random.get_state()
        th_s = torch.get_rng_state()
        cu_s = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            feats = tv_models.alexnet(weights=tv_models.AlexNet_Weights.IMAGENET1K_V1).features
        finally:
            random.setstate(py_s)
            np.random.set_state(np_s)
            torch.set_rng_state(th_s)
            if torch.cuda.is_available() and cu_s is not None:
                torch.cuda.set_rng_state_all(cu_s)
        max_idx = max(taps)
        self.features = nn.Sequential(*list(feats.children())[: max_idx + 1]).eval()
        for p in self.features.parameters():
            p.requires_grad = False
        self.taps = set(taps)
        self.num_taps = float(len(self.taps))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(False)
        self.features.eval()
        return self

    def forward_per_sample(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            mean = self.mean.to(device=pred.device, dtype=torch.float32)
            std = self.std.to(device=pred.device, dtype=torch.float32)
            x = (pred.float() - mean) / std
            y = (gt.float().detach() - mean) / std
            tot = None
            for i, layer in enumerate(self.features):
                x = layer(x)
                with torch.no_grad():
                    y = layer(y)
                if i in self.taps:
                    xn = x / torch.sqrt((x * x).sum(dim=1, keepdim=True) + 1e-4)
                    yn = y / torch.sqrt((y * y).sum(dim=1, keepdim=True) + 1e-4)
                    d_i = (1.0 - (xn * yn).sum(dim=1)).mean(dim=(1, 2))
                    tot = d_i if tot is None else (tot + d_i)
            return tot / self.num_taps

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return self.forward_per_sample(pred, gt).mean()


class AlexLapValLoss(nn.Module):
    """Fungsi validasi Jalur C (non-VGG/non-BAPPS/non-SSIM): lambda_lap * Lap_unw + lambda_alex * AlexRaw_Cos."""

    def __init__(self, lambda_lap: float = 0.3, lambda_alex: float = 0.8, alex_module: Optional[AlexRawCosineLoss] = None):
        super().__init__()
        self.lap = LaplacianPyramidLoss(max_levels=5, channels=3)
        self.alex = alex_module if alex_module is not None else AlexRawCosineLoss()
        self.lambda_lap = lambda_lap
        self.lambda_alex = lambda_alex

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return self.lambda_lap * self.lap(pred, gt) + self.lambda_alex * self.alex(pred, gt)


def compute_soft_asym_weights(
    img0: torch.Tensor,
    img1: torch.Tensor,
    gt: torch.Tensor,
    asym_lo: float = 1.3,
    asym_hi: float = 2.5,
    min_w: float = 0.2,
    norm_const: float = ASYM_WEIGHT_NORM_CONST,
) -> torch.Tensor:
    """Bobot lunak per patch berdasar asimetri lokal |A-B| vs |B-C|; dinormalisasi konstanta dataset (bukan mean batch)."""
    with torch.amp.autocast("cuda", enabled=False):
        gt_f = gt.float()
        ab = torch.abs(img0.float() - gt_f).mean(dim=(1, 2, 3))
        bc = torch.abs(img1.float() - gt_f).mean(dim=(1, 2, 3))
        asym = torch.maximum(ab, bc) / torch.minimum(ab, bc).clamp(min=1e-4)
        span = max(asym_hi - asym_lo, 1e-6)
        w = (1.0 - (asym - asym_lo) / span * (1.0 - min_w)).clamp(min=min_w, max=1.0)
        return (w / float(norm_const)).detach()


def alex_gated_coarse_flow_anchor(
    stu_flow_list: List[torch.Tensor],
    pre_flow_list: List[torch.Tensor],
    alex_pre_ps: torch.Tensor,
    alex_stu_ps: torch.Tensor,
    n_levels: int = 3,
    beta: float = 1.0,
) -> torch.Tensor:
    """Pagar flow coarse (block0..2) ter-gate oleh AlexRaw_Cos: aktif hanya bila student lebih buruk dari teacher."""
    with torch.amp.autocast("cuda", enabled=False):
        gate = (alex_pre_ps.detach() < alex_stu_ps.detach()).float().view(-1, 1, 1, 1)
        terms = [
            (F.smooth_l1_loss(stu_flow_list[k].float(), pre_flow_list[k].detach().float(), beta=beta, reduction="none") * gate).mean()
            for k in range(n_levels)
        ]
        return sum(terms) / float(n_levels)


def one_sided_mask_hinge_loss(
    stu_mask_logit: torch.Tensor,
    pre_mask_logit: torch.Tensor,
    disagree_pre: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Hinge satu-arah anti-ghost: hanya menghukum penyusutan |mask_logit| di bawah |mask_logit_pre| pada area disagree teacher."""
    with torch.amp.autocast("cuda", enabled=False):
        stu_abs = torch.sqrt(stu_mask_logit.float() ** 2 + eps)
        pre_abs = torch.sqrt(pre_mask_logit.detach().float() ** 2 + eps)
        return (disagree_pre.detach().float() * F.relu(pre_abs - stu_abs)).mean()


def _init_frozen_teacher(pretrained_dir: Path) -> Model:
    """Muat salinan beku Pretrained RIFE v4.26 (IFNet_HDv3) sebagai teacher anchor tanpa menggeser global RNG."""
    py_s = random.getstate()
    np_s = np.random.get_state()
    th_s = torch.get_rng_state()
    cu_s = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        t_model = Model()
        t_model.load_model(str(pretrained_dir), -1)
        t_model.device()
        t_model.flownet.eval()
        for p in t_model.flownet.parameters():
            p.requires_grad = False
        return t_model
    finally:
        random.setstate(py_s)
        np.random.set_state(np_s)
        torch.set_rng_state(th_s)
        if torch.cuda.is_available() and cu_s is not None:
            torch.cuda.set_rng_state_all(cu_s)


def edge_aware_flow_smoothness(flow: torch.Tensor, gt: torch.Tensor, alpha: float = 10.0) -> torch.Tensor:
    """Penalitas smoothness aliran optik berbobot tepi pada grid frame target B (gt), sejajar dengan flow t->0 & t->1."""
    dx_i = torch.mean(torch.abs(gt[:, :, :, 1:] - gt[:, :, :, :-1]), dim=1, keepdim=True).detach()
    dy_i = torch.mean(torch.abs(gt[:, :, 1:, :] - gt[:, :, :-1, :]), dim=1, keepdim=True).detach()
    wx = torch.exp(-alpha * dx_i)
    wy = torch.exp(-alpha * dy_i)

    def _branch(fl: torch.Tensor) -> torch.Tensor:
        dx_f = torch.abs(fl[:, :, :, 1:] - fl[:, :, :, :-1])
        dy_f = torch.abs(fl[:, :, 1:, :] - fl[:, :, :-1, :])
        return (dx_f * wx).mean() + (dy_f * wy).mean()

    return 0.5 * (_branch(flow[:, :2]) + _branch(flow[:, 2:4]))


def flow_spatial_tv(flow: torch.Tensor) -> torch.Tensor:
    """Mean spatial total variation |dx|+|dy| per sampel pada flow t->0 & t->1 (diagnostik roughness/checkerboard)."""
    def _tv(fl: torch.Tensor) -> torch.Tensor:
        dx = torch.abs(fl[:, :, :, 1:] - fl[:, :, :, :-1]).mean(dim=(1, 2, 3))
        dy = torch.abs(fl[:, :, 1:, :] - fl[:, :, :-1, :]).mean(dim=(1, 2, 3))
        return dx + dy

    return 0.5 * (_tv(flow[:, :2]) + _tv(flow[:, 2:4]))


def edge_aware_mask_smoothness(mask_logit: torch.Tensor, gt: torch.Tensor, alpha: float = 10.0) -> torch.Tensor:
    """Penalitas TV berbobot tepi pada sigmoid(mask_logit) dalam float32 agar stippling 2x2 hilang tanpa melawan MaskHinge."""
    with torch.amp.autocast("cuda", enabled=False):
        gt_f = gt.float()
        m = torch.sigmoid(mask_logit.float())
        dx_i = torch.mean(torch.abs(gt_f[:, :, :, 1:] - gt_f[:, :, :, :-1]), dim=1, keepdim=True).detach()
        dy_i = torch.mean(torch.abs(gt_f[:, :, 1:, :] - gt_f[:, :, :-1, :]), dim=1, keepdim=True).detach()
        wx = torch.exp(-alpha * dx_i)
        wy = torch.exp(-alpha * dy_i)
        dx_m = torch.abs(m[:, :, :, 1:] - m[:, :, :, :-1])
        dy_m = torch.abs(m[:, :, 1:, :] - m[:, :, :-1, :])
        return (dx_m * wx).mean() + (dy_m * wy).mean()


def mask_spatial_tv(mask_prob: torch.Tensor) -> torch.Tensor:
    """Mean spatial total variation |dx|+|dy| per sampel pada sigmoid(mask_logit) (diagnostik stippling 2x2)."""
    dx = torch.abs(mask_prob[:, :, :, 1:] - mask_prob[:, :, :, :-1]).mean(dim=(1, 2, 3))
    dy = torch.abs(mask_prob[:, :, 1:, :] - mask_prob[:, :, :-1, :]).mean(dim=(1, 2, 3))
    return dx + dy


MASK_HP3_FLAT_TAU = 0.02


def _gt_grad_mag_center(gt_f: torch.Tensor) -> torch.Tensor:
    """Magnitudo gradien GT terpusat per piksel (reflect-pad agar tepi 1px tidak bias), detached."""
    gp = F.pad(gt_f, (1, 1, 1, 1), mode="reflect")
    gx = 0.5 * (
        torch.abs(gp[:, :, 1:-1, 2:] - gp[:, :, 1:-1, 1:-1])
        + torch.abs(gp[:, :, 1:-1, 1:-1] - gp[:, :, 1:-1, :-2])
    ).mean(dim=1, keepdim=True)
    gy = 0.5 * (
        torch.abs(gp[:, :, 2:, 1:-1] - gp[:, :, 1:-1, 1:-1])
        + torch.abs(gp[:, :, 1:-1, 1:-1] - gp[:, :, :-2, 1:-1])
    ).mean(dim=1, keepdim=True)
    return (gx + gy).detach()


def _mask_hp3_map(mask_prob: torch.Tensor) -> torch.Tensor:
    """Peta high-pass 3x3 shift-invariant |m - blur3x3(m)| (reflect-pad) dalam float32."""
    m = mask_prob.float()
    m_blur = F.avg_pool2d(F.pad(m, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1, padding=0)
    return torch.abs(m - m_blur)


def flat_local_mask_hp3_hinge(
    mask_logit: torch.Tensor,
    pre_mask_logit: torch.Tensor,
    gt: torch.Tensor,
    flat_tau: float = MASK_HP3_FLAT_TAU,
    pool_k: int = 8,
) -> torch.Tensor:
    """
    Opsi B+: Hinge lokal pool8 pada energi HP3 mask HANYA di area datar (|grad GT| < flat_tau)
    relatif terhadap Teacher Pretrained. Memblokir amplifikasi dithering 1px tanpa mengikis TV_coarse
    atau tepi oklusi yang bergeser.
    """
    with torch.amp.autocast("cuda", enabled=False):
        m_s = torch.sigmoid(mask_logit.float())
        m_t = torch.sigmoid(pre_mask_logit.detach().float())
        hp3_s = _mask_hp3_map(m_s)
        hp3_t = _mask_hp3_map(m_t)
        flat = (_gt_grad_mag_center(gt.float()) < flat_tau).float().detach()
        h, w = hp3_s.shape[2], hp3_s.shape[3]
        h_p = (h // pool_k) * pool_k
        w_p = (w // pool_k) * pool_k
        if h_p > 0 and w_p > 0:
            s_loc = F.avg_pool2d((hp3_s * flat)[:, :, :h_p, :w_p], kernel_size=pool_k, stride=pool_k)
            t_loc = F.avg_pool2d((hp3_t * flat)[:, :, :h_p, :w_p], kernel_size=pool_k, stride=pool_k)
        else:
            s_loc = (hp3_s * flat).mean(dim=(2, 3))
            t_loc = (hp3_t * flat).mean(dim=(2, 3))
        return F.relu(s_loc - t_loc).mean()


def mask_hp3_metric(mask_prob: torch.Tensor) -> torch.Tensor:
    """Mean high-pass 3x3 per sampel pada sigmoid(mask_logit) (diagnostik dithering 1px)."""
    return _mask_hp3_map(mask_prob).mean(dim=(1, 2, 3))


def mask_coarse_tv(mask_prob: torch.Tensor) -> torch.Tensor:
    """Mean TV pada mask ter-downsample 2x2 per sampel (diagnostik struktur oklusi kasar TV_coarse)."""
    m = mask_prob.float()
    h2, w2 = (m.shape[2] // 2) * 2, (m.shape[3] // 2) * 2
    if h2 < 4 or w2 < 4:
        return mask_spatial_tv(m)
    m_avg2 = F.avg_pool2d(m[:, :, :h2, :w2], kernel_size=2, stride=2)
    return mask_spatial_tv(m_avg2)


# ==============================================================================
# DIAGNOSTICS, OPTIMIZER GROUPS, & TRAINING LOOP
# ==============================================================================
def detect_blend_collapse_batch_gpu(pred_B_batch: torch.Tensor, gt_B_batch: torch.Tensor, collapse_threshold: float = 0.5):
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=pred_B_batch.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=pred_B_batch.device).view(1, 1, 3, 3)

    def _edge_density(frames_tensor: torch.Tensor) -> torch.Tensor:
        f32 = frames_tensor.float()
        gray = (0.299 * f32[:, 0:1] + 0.587 * f32[:, 1:2] + 0.114 * f32[:, 2:3])
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return (mag > 0.05).float().flatten(1).mean(dim=1)

    ratio = _edge_density(pred_B_batch) / _edge_density(gt_B_batch).clamp(min=1e-6)
    return ratio < collapse_threshold, ratio


def configure_optimizer_groups(
    model: Model,
    base_lr: float,
    lr_mode: str,
    coarse_lr_mult: float = config.FLOWNET_LR_MULTIPLIER,
) -> optim.Optimizer:
    """Bangun AdamW sesuai skenario LR Pilot Study pada arsitektur IFNet_HDv3 (RIFE v4.25)."""
    for _, p in model.flownet.named_parameters():
        p.requires_grad = True

    if lr_mode == "uniform":
        groups = [{"params": list(model.flownet.parameters()), "lr": base_lr}]
    elif lr_mode == "differential":
        coarse = [
            p for n, p in model.flownet.named_parameters()
            if any(k in n.lower() for k in ("encode", "block0", "block1", "block2", "block3"))
        ]
        coarse_ids = {id(p) for p in coarse}
        fine = [p for p in model.flownet.parameters() if id(p) not in coarse_ids]
        groups = [
            {"params": coarse, "lr": base_lr * coarse_lr_mult},
            {"params": fine, "lr": base_lr},
        ]
    elif lr_mode == "freeze_tier3":
        frozen_prefixes = ("encode", "block0", "block1")
        mid_prefixes = ("block2", "block3")
        mid, fine = [], []
        for n, p in model.flownet.named_parameters():
            nl = n.lower()
            if any(k in nl for k in frozen_prefixes):
                p.requires_grad = False
            elif any(k in nl for k in mid_prefixes):
                mid.append(p)
            else:
                fine.append(p)
        groups = [
            {"params": mid, "lr": base_lr * coarse_lr_mult},
            {"params": fine, "lr": base_lr},
        ]
    else:
        raise ValueError(f"lr_mode tidak dikenali: {lr_mode}")

    return optim.AdamW([g for g in groups if g["params"]], weight_decay=1e-4)


def _init_val_lpips(enable: bool) -> Optional[nn.Module]:
    """Inisialisasi evaluator LPIPS(VGG) non-sirkular (no-grad, khusus validasi) tanpa menggeser global RNG."""
    if not enable:
        return None
    if lpips is None:
        print("INFO: Paket 'lpips' tidak tersedia; diagnostik val_hm_lpips dinonaktifkan.")
        return None
    py_s = random.getstate()
    np_s = np.random.get_state()
    th_s = torch.get_rng_state()
    cu_s = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        fn = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
        for p in fn.parameters():
            p.requires_grad = False
        return fn
    except Exception as exc:
        print(f"INFO: Gagal menginisialisasi LPIPS(VGG) validasi ({exc}); val_hm_lpips=NaN.")
        return None
    finally:
        random.setstate(py_s)
        np.random.set_state(np_s)
        torch.set_rng_state(th_s)
        if torch.cuda.is_available() and cu_s is not None:
            torch.cuda.set_rng_state_all(cu_s)


def validate_one_epoch(
    model: Model,
    val_loader: DataLoader,
    criterion: nn.Module,
    lpips_fn: Optional[nn.Module] = None,
) -> Dict[str, float]:
    """Validasi full-frame 1080p padded factor=128 + PSNR, LPIPS HM & LM (no-grad), flow_sm, mask_mid & warp_diff."""
    model.flownet.eval()
    val_loss_total = 0.0
    valid_batches = 0
    all_psnrs: List[float] = []
    hm_psnrs: List[float] = []
    hm_lpips_vals: List[float] = []
    lm_lpips_vals: List[float] = []
    hm_lpips_720_vals: List[float] = []
    lm_lpips_720_vals: List[float] = []
    all_ratios: List[torch.Tensor] = []
    all_flags: List[torch.Tensor] = []
    hm_ratios: List[torch.Tensor] = []
    hm_flags: List[torch.Tensor] = []
    all_flow_sm: List[float] = []
    hm_flow_sm: List[float] = []
    all_flow_norm: List[float] = []
    hm_flow_norm: List[float] = []
    lm_flow_norm: List[float] = []
    all_mask_mid: List[float] = []
    hm_mask_mid: List[float] = []
    all_mask_tv: List[float] = []
    hm_mask_tv: List[float] = []
    all_mask_hp3: List[float] = []
    hm_mask_hp3: List[float] = []
    all_mask_tvc: List[float] = []
    hm_mask_tvc: List[float] = []
    all_warp_diff: List[float] = []
    hm_warp_diff: List[float] = []
    all_mask_mid_dis: List[float] = []
    hm_mask_mid_dis: List[float] = []
    use_amp = torch.cuda.is_available()

    with torch.no_grad():
        for img0, img1, gt, timestep, is_hm, is_lm_lpips in val_loader:
            img0 = img0.to(device, non_blocking=True)
            img1 = img1.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            timestep_t = timestep.view(-1, 1, 1, 1).to(device, dtype=img0.dtype)

            img0_pad, orig_h, orig_w = config.pad_tensor_to_factor(img0, config.PAD_FACTOR)
            img1_pad, _, _ = config.pad_tensor_to_factor(img1, config.PAD_FACTOR)

            with torch.amp.autocast("cuda", enabled=use_amp):
                imgs = torch.cat((img0_pad, img1_pad), 1)
                flow_list, mask_logit, merged = model.flownet(imgs, timestep_t, config.RIFE_SCALE_LIST)
                pred_final = merged[-1][:, :, :orig_h, :orig_w].clamp(0.0, 1.0)
                loss = criterion(pred_final, gt)

            if not torch.isnan(loss):
                val_loss_total += float(loss.item())
                valid_batches += 1

            pred_f32 = pred_final.float()
            gt_f32 = gt.float()
            mse_b = torch.mean((pred_f32 - gt_f32) ** 2, dim=(1, 2, 3)).clamp(min=1e-10)
            psnr_b = (-10.0 * torch.log10(mse_b)).detach().cpu().tolist()
            all_psnrs.extend(psnr_b)

            flags, ratios = detect_blend_collapse_batch_gpu(pred_f32, gt_f32)
            all_ratios.append(ratios.detach().cpu())
            all_flags.append(flags.detach().cpu())

            # Diagnostik internal flow, mask (single sigmoid pada logit), & selisih warp |w0 - w1|
            flow_pad_f32 = flow_list[-1].float()
            flow_crop = flow_pad_f32[:, :, :orig_h, :orig_w]
            flow_sm_b = flow_spatial_tv(flow_crop).detach().cpu().tolist()
            all_flow_sm.extend(flow_sm_b)
            flow_norm_b = (
                0.5 * (torch.linalg.norm(flow_crop[:, :2], dim=1) + torch.linalg.norm(flow_crop[:, 2:4], dim=1))
            ).flatten(1).mean(dim=1).detach().cpu().tolist()
            all_flow_norm.extend(flow_norm_b)

            mask_prob = torch.sigmoid(mask_logit.float()[:, :, :orig_h, :orig_w])
            in_mid = (mask_prob >= 0.25) & (mask_prob <= 0.75)
            mask_mid_b = in_mid.float().flatten(1).mean(dim=1).detach().cpu().tolist()
            all_mask_mid.extend(mask_mid_b)
            mask_tv_b = mask_spatial_tv(mask_prob).detach().cpu().tolist()
            all_mask_tv.extend(mask_tv_b)
            mask_hp3_b = mask_hp3_metric(mask_prob).detach().cpu().tolist()
            all_mask_hp3.extend(mask_hp3_b)
            mask_tvc_b = mask_coarse_tv(mask_prob).detach().cpu().tolist()
            all_mask_tvc.extend(mask_tvc_b)

            w0 = rife_warp(img0_pad.float(), flow_pad_f32[:, :2])[:, :, :orig_h, :orig_w].clamp(0.0, 1.0)
            w1 = rife_warp(img1_pad.float(), flow_pad_f32[:, 2:4])[:, :, :orig_h, :orig_w].clamp(0.0, 1.0)
            warp_l1_map = torch.abs(w0 - w1).mean(dim=1, keepdim=True)
            warp_diff_b = warp_l1_map.flatten(1).mean(dim=1).detach().cpu().tolist()
            all_warp_diff.extend(warp_diff_b)

            disagree = warp_l1_map > WARP_DISAGREE_TAU
            hm_list = is_hm.bool().tolist()
            has_hm = bool(is_hm.any())
            has_lm_lp = bool(is_lm_lpips.any())
            hm_mask_cpu = is_hm.bool() if has_hm else None
            lm_mask_cpu = is_lm_lpips.bool() if has_lm_lp else None
            for bi, is_hm_item in enumerate(hm_list):
                if bool(disagree[bi].any()):
                    md_val = float(in_mid[bi][disagree[bi]].float().mean().item())
                    all_mask_mid_dis.append(md_val)
                    if is_hm_item:
                        hm_mask_mid_dis.append(md_val)

            for fn_val, fl in zip(flow_norm_b, hm_list):
                if fl:
                    hm_flow_norm.append(fn_val)
                else:
                    lm_flow_norm.append(fn_val)

            if has_hm:
                hm_ratios.append(ratios.detach().cpu()[hm_mask_cpu])
                hm_flags.append(flags.detach().cpu()[hm_mask_cpu])
                for p_val, fs_val, mm_val, mtv_val, mhp3_val, mtvc_val, wd_val, fl in zip(
                    psnr_b, flow_sm_b, mask_mid_b, mask_tv_b, mask_hp3_b, mask_tvc_b, warp_diff_b, hm_list
                ):
                    if fl:
                        hm_psnrs.append(p_val)
                        hm_flow_sm.append(fs_val)
                        hm_mask_mid.append(mm_val)
                        hm_mask_tv.append(mtv_val)
                        hm_mask_hp3.append(mhp3_val)
                        hm_mask_tvc.append(mtvc_val)
                        hm_warp_diff.append(wd_val)

            # Bebaskan semua tensor 1080p IFNet/warp SEBELUM memanggil LPIPS(VGG16) agar tidak memicu WDDM VRAM spill di 8 GB
            del img0, img1, gt, timestep_t, img0_pad, img1_pad, imgs, flow_list, mask_logit, merged, pred_final, loss
            del flow_pad_f32, flow_crop, mask_prob, in_mid, w0, w1, warp_l1_map, disagree, flags, ratios

            def _to_720_aa(t_img: torch.Tensor) -> torch.Tensor:
                if t_img.shape[2] != 720 or t_img.shape[3] != 1280:
                    return F.interpolate(t_img, size=(720, 1280), mode="bilinear", align_corners=False, antialias=True)
                return t_img

            if has_hm and lpips_fn is not None:
                hm_mask_dev = hm_mask_cpu.to(device)
                p_hm_raw = pred_f32[hm_mask_dev]
                g_hm_raw = gt_f32[hm_mask_dev]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    lp_b = lpips_fn(p_hm_raw * 2.0 - 1.0, g_hm_raw * 2.0 - 1.0).float().reshape(-1).detach().cpu().tolist()
                    p_hm720 = _to_720_aa(p_hm_raw)
                    g_hm720 = _to_720_aa(g_hm_raw)
                    lp_b720 = lpips_fn(p_hm720 * 2.0 - 1.0, g_hm720 * 2.0 - 1.0).float().reshape(-1).detach().cpu().tolist()
                hm_lpips_vals.extend(lp_b)
                hm_lpips_720_vals.extend(lp_b720)
                del p_hm_raw, g_hm_raw, p_hm720, g_hm720, hm_mask_dev

            if has_lm_lp and lpips_fn is not None:
                lm_mask_dev = lm_mask_cpu.to(device)
                p_lm_raw = pred_f32[lm_mask_dev]
                g_lm_raw = gt_f32[lm_mask_dev]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    lp_lm_b = lpips_fn(p_lm_raw * 2.0 - 1.0, g_lm_raw * 2.0 - 1.0).float().reshape(-1).detach().cpu().tolist()
                    p_lm720 = _to_720_aa(p_lm_raw)
                    g_lm720 = _to_720_aa(g_lm_raw)
                    lp_lm_b720 = lpips_fn(p_lm720 * 2.0 - 1.0, g_lm720 * 2.0 - 1.0).float().reshape(-1).detach().cpu().tolist()
                lm_lpips_vals.extend(lp_lm_b)
                lm_lpips_720_vals.extend(lp_lm_b720)
                del p_lm_raw, g_lm_raw, p_lm720, g_lm720, lm_mask_dev

            del pred_f32, gt_f32

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    avg_loss = val_loss_total / max(1, valid_batches)
    avg_psnr = float(np.mean(all_psnrs)) if all_psnrs else 0.0
    hm_psnr = float(np.mean(hm_psnrs)) if hm_psnrs else avg_psnr
    hm_lpips = float(np.mean(hm_lpips_vals)) if hm_lpips_vals else float("nan")
    lm_lpips = float(np.mean(lm_lpips_vals)) if lm_lpips_vals else float("nan")
    hm_lpips_720 = float(np.mean(hm_lpips_720_vals)) if hm_lpips_720_vals else float("nan")
    lm_lpips_720 = float(np.mean(lm_lpips_720_vals)) if lm_lpips_720_vals else float("nan")
    avg_ratio = float(torch.cat(all_ratios).mean().item()) if all_ratios else 1.0
    collapse_rate = float(torch.cat(all_flags).float().mean().item()) if all_flags else 0.0
    hm_ratio = float(torch.cat(hm_ratios).mean().item()) if hm_ratios else avg_ratio
    hm_collapse = float(torch.cat(hm_flags).float().mean().item()) if hm_flags else collapse_rate
    avg_flow_sm = float(np.mean(all_flow_sm)) if all_flow_sm else float("nan")
    val_hm_flow_sm = float(np.mean(hm_flow_sm)) if hm_flow_sm else avg_flow_sm
    avg_flow_norm = float(np.mean(all_flow_norm)) if all_flow_norm else float("nan")
    val_hm_flow_norm = float(np.mean(hm_flow_norm)) if hm_flow_norm else avg_flow_norm
    val_lm_flow_norm = float(np.mean(lm_flow_norm)) if lm_flow_norm else avg_flow_norm
    avg_mask_mid = float(np.mean(all_mask_mid)) if all_mask_mid else float("nan")
    val_hm_mask_mid = float(np.mean(hm_mask_mid)) if hm_mask_mid else avg_mask_mid
    avg_mask_tv = float(np.mean(all_mask_tv)) if all_mask_tv else float("nan")
    val_hm_mask_tv = float(np.mean(hm_mask_tv)) if hm_mask_tv else avg_mask_tv
    avg_mask_hp3 = float(np.mean(all_mask_hp3)) if all_mask_hp3 else float("nan")
    val_hm_mask_hp3 = float(np.mean(hm_mask_hp3)) if hm_mask_hp3 else avg_mask_hp3
    avg_mask_tvc = float(np.mean(all_mask_tvc)) if all_mask_tvc else float("nan")
    val_hm_mask_tvc = float(np.mean(hm_mask_tvc)) if hm_mask_tvc else avg_mask_tvc
    avg_warp_diff = float(np.mean(all_warp_diff)) if all_warp_diff else float("nan")
    val_hm_warp_diff = float(np.mean(hm_warp_diff)) if hm_warp_diff else avg_warp_diff
    avg_mask_mid_dis = float(np.mean(all_mask_mid_dis)) if all_mask_mid_dis else float("nan")
    val_hm_mask_mid_dis = float(np.mean(hm_mask_mid_dis)) if hm_mask_mid_dis else avg_mask_mid_dis

    return {
        "val_loss": avg_loss,
        "val_psnr": avg_psnr,
        "val_hm_psnr": hm_psnr,
        "val_hm_lpips": hm_lpips,
        "val_lm_lpips": lm_lpips,
        "val_hm_lpips_720": hm_lpips_720,
        "val_lm_lpips_720": lm_lpips_720,
        "val_edge_ratio": avg_ratio,
        "val_collapse_rate": collapse_rate,
        "val_hm_edge_ratio": hm_ratio,
        "val_hm_collapse_rate": hm_collapse,
        "val_flow_sm": avg_flow_sm,
        "val_hm_flow_sm": val_hm_flow_sm,
        "val_flow_norm": avg_flow_norm,
        "val_hm_flow_norm": val_hm_flow_norm,
        "val_lm_flow_norm": val_lm_flow_norm,
        "val_mask_mid": avg_mask_mid,
        "val_hm_mask_mid": val_hm_mask_mid,
        "val_mask_tv": avg_mask_tv,
        "val_hm_mask_tv": val_hm_mask_tv,
        "val_mask_hp3": avg_mask_hp3,
        "val_hm_mask_hp3": val_hm_mask_hp3,
        "val_mask_tvc": avg_mask_tvc,
        "val_hm_mask_tvc": val_hm_mask_tvc,
        "val_warp_diff": avg_warp_diff,
        "val_hm_warp_diff": val_hm_warp_diff,
        "val_mask_mid_disagree": avg_mask_mid_dis,
        "val_hm_mask_mid_disagree": val_hm_mask_mid_dis,
    }


def _load_dotenv_files(candidates: List[Path]) -> Optional[Path]:
    """Muat pasangan KEY=VALUE dari file .env lokal/Drive tanpa menimpa env yang sudah diset."""
    for env_path in candidates:
        if env_path is None or not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and v and not os.environ.get(k):
                    os.environ[k] = v
            return env_path
        except OSError:
            continue
    return None


def configure_mlflow(run_name: str, params: dict, env_search_dirs: Optional[List[Path]] = None) -> bool:
    if mlflow is None:
        return False
    try:
        search_paths = [d / ".env" for d in (env_search_dirs or [])] + [config.ROOT_DIR / ".env"]
        loaded_env = _load_dotenv_files(search_paths)
        user = os.environ.get("DAGSHUB_USER", "").strip()
        tok = os.environ.get("DAGSHUB_TOKEN", "").strip()
        if user and tok:
            os.environ["MLFLOW_TRACKING_USERNAME"] = user
            os.environ["MLFLOW_TRACKING_PASSWORD"] = tok
            tracking_uri = os.environ.get(
                "MLFLOW_TRACKING_URI",
                f"https://dagshub.com/{user}/Video-Frame-Interpolation-pada-Animasi-2D.mlflow",
            )
            mlflow.set_tracking_uri(tracking_uri)
            src_note = f" (dari {loaded_env.name})" if loaded_env else " (dari environment)"
            print(f"MLflow terhubung ke DagsHub sebagai '{user}'{src_note}.")
        mlflow.set_experiment("VFI_Animasi2D_FineTuning")
        mlflow.start_run(run_name=run_name)
        mlflow.log_params(params)
        return True
    except Exception as exc:
        print(f"INFO: MLflow tidak aktif ({exc}). Log pelatihan tetap tersimpan di training_history.csv.")
        return False


def _try_unassign_colab() -> None:
    try:
        if hasattr(os, "sync"):
            os.sync()
        try:
            from google.colab import drive  # type: ignore
            print("Menyinkronkan buffer Google Drive (flush_and_unmount) sebelum memutus runtime...")
            drive.flush_and_unmount()
        except Exception:
            time.sleep(3.0)
        from google.colab import runtime  # type: ignore
        print("Training selesai — memutus runtime Colab otomatis (runtime.unassign()) untuk menghemat CCU...")
        runtime.unassign()
    except Exception:
        pass


def train_rife(
    epochs: int = 60,
    batch_size: int = 4,
    base_lr: float = 3e-5,
    coarse_lr_mult: float = config.FLOWNET_LR_MULTIPLIER,
    warmup_epochs: int = 2,
    lambda_edge: float = 0.1,
    lambda_color: float = 0.05,
    lambda_smooth: float = config.LAMBDA_SMOOTH_DEFAULT,
    lambda_lap: float = 0.7,
    lambda_census: float = 0.05,
    lambda_warp_min: float = 0.25,
    lambda_mask_vis: float = 0.5,
    lambda_alex: float = 0.8,
    lambda_flow_anchor: float = 0.005,
    lambda_mask_hinge: float = 0.08,
    lambda_mask_tv: float = 0.0,
    lambda_mask_hp3_hinge: float = 0.0,
    no_asym_weight: bool = False,
    loss_mode: str = "merged4",
    lr_mode: str = "differential",
    patience: int = 10,
    num_workers: int = 2,
    pilot_fraction: float = 1.0,
    max_steps: Optional[int] = None,
    val_limit: Optional[int] = None,
    no_augment: bool = False,
    data_root: Path = config.ROOT_DIR,
    ckpt_dir: Path = config.CHECKPOINTS_DIR,
    resume: bool = False,
    resume_path: Optional[Path] = None,
    stop_after_epoch: Optional[int] = None,
    auto_disconnect_colab: bool = False,
    no_mlflow: bool = False,
    no_val_lpips: bool = False,
) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    config.set_seed()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best"
    best_ckpt.mkdir(parents=True, exist_ok=True)
    best_lpips_ckpt = ckpt_dir / "best_hm_lpips"
    best_lpips_ckpt.mkdir(parents=True, exist_ok=True)

    train_patches_dir = data_root / "05_PATCHES_384" / "train"
    train_csvs = [data_root / "04_TRIPLETS" / "train_triplets.csv", data_root / "04_TRIPLETS" / "clean_triplets.csv"]
    train_dataset = TripletDataset(
        train_patches_dir,
        triplet_csv_paths=train_csvs,
        augment=not no_augment,
        pilot_fraction=pilot_fraction,
    )
    if len(train_dataset) == 0:
        print(f"ERROR: Tidak ada patch training di {train_patches_dir}.")
        return

    pin_mem = torch.cuda.is_available()
    train_gen = torch.Generator().manual_seed(config.SEED)
    val_gen = torch.Generator().manual_seed(config.SEED)
    drop_last_train = len(train_dataset) >= batch_size
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last_train,
        num_workers=max(0, num_workers),
        pin_memory=pin_mem,
        worker_init_fn=_seed_worker,
        generator=train_gen,
        persistent_workers=False,
    )

    val_dataset = ValidationFullFrameDataset(data_root, max_samples=val_limit)
    val_workers = max(0, min(2, num_workers))
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=val_workers,
            pin_memory=pin_mem,
            worker_init_fn=_seed_worker,
            generator=val_gen,
            persistent_workers=(val_workers > 0),
        )
        if len(val_dataset) > 0
        else None
    )

    val_hm_count = sum(1 for r in val_dataset.records if r["hm"])
    subset_manifest = {
        "seed": config.SEED,
        "pilot_fraction": pilot_fraction,
        "batch_size": batch_size,
        "drop_last_train": drop_last_train,
        "steps_per_epoch": len(train_loader),
        "train_count": len(train_dataset),
        "train_subset_hash": train_dataset.subset_hash,
        "train_strata_counts": train_dataset.strata_counts,
        "val_limit": val_limit,
        "val_count": len(val_dataset),
        "val_hm_count": val_hm_count,
        "val_subset_hash": val_dataset.subset_hash,
        "val_strata_counts": val_dataset.strata_counts,
        "val_triplet_ids": val_dataset.subset_ids,
        "val_lm_lpips_ids": val_dataset.lm_lpips_ids,
    }
    (ckpt_dir / "subset_manifest.json").write_text(json.dumps(subset_manifest, indent=2), encoding="utf-8")

    print(
        f"Train patches={len(train_dataset):,} (pilot_frac={pilot_fraction}, hash={train_dataset.subset_hash}, "
        f"steps/ep={len(train_loader)}, drop_last={drop_last_train}, augment={not no_augment}) | "
        f"Val 1080p={len(val_dataset)} (HM={val_hm_count}, LM_LPIPS={len(val_dataset.lm_lpips_ids)}, hash={val_dataset.subset_hash}) | "
        f"loss={loss_mode}, lr_mode={lr_mode}, base_lr={base_lr:.2e}, coarse_mult={coarse_lr_mult}, warmup_ep={warmup_epochs}"
    )

    model = Model()
    pretrained_dir = data_root / "06_CHECKPOINTS" / "pretrained"
    if not (pretrained_dir / "flownet.pkl").exists():
        pretrained_dir = config.PRETRAINED_DIR
    model.load_model(str(pretrained_dir), -1)
    model.device()

    lpips_fn = _init_val_lpips(enable=(not no_val_lpips) and (val_loader is not None))

    optimizer = configure_optimizer_groups(model, base_lr=base_lr, lr_mode=lr_mode, coarse_lr_mult=coarse_lr_mult)
    if warmup_epochs <= 0 or epochs <= 1:
        eff_warmup = 0
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-7)
    else:
        eff_warmup = min(warmup_epochs, epochs - 1)
        warmup_sched = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=eff_warmup)
        cosine_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - eff_warmup), eta_min=1e-7)
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[eff_warmup])

    is_path_b = loss_mode in ("lap_census_warp", "lap_census_warp_mask")
    is_path_c = loss_mode in ("alex_lap", "alex_lap_anchor")
    if lambda_mask_hp3_hinge > 0.0 and loss_mode != "alex_lap_anchor":
        raise ValueError("--lambda-mask-hp3-hinge membutuhkan --loss-mode alex_lap_anchor (frozen teacher).")
    teacher_model: Optional[Model] = None
    if is_path_b:
        criterion = LapCensusValLoss(lambda_lap=lambda_lap, lambda_census=lambda_census).to(device)
    elif is_path_c:
        criterion = AlexLapValLoss(lambda_lap=lambda_lap, lambda_alex=lambda_alex).to(device)
        if loss_mode == "alex_lap_anchor":
            teacher_model = _init_frozen_teacher(pretrained_dir)
    else:
        criterion = CombinedLoss(lambda_edge=lambda_edge, lambda_color=lambda_color).to(device)
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_loss = float("inf")
    best_hm_lpips = float("inf")
    best_hm_lpips_720 = float("inf")
    patience_counter = 0
    scheduler_is_cosine_tail = False
    history: List[dict] = []
    history_csv = ckpt_dir / "training_history.csv"
    last_state_path = resume_path if resume_path else (ckpt_dir / "last_state.pt")

    if resume and last_state_path.exists():
        state = torch.load(last_state_path, map_location=device, weights_only=False)
        model.flownet.load_state_dict(state["model"])
        start_epoch = int(state["epoch"]) + 1
        prev_planned_epochs = state.get("planned_epochs")
        if prev_planned_epochs is None:
            sch_sd = state.get("scheduler", {})
            if isinstance(sch_sd, dict) and "_schedulers" in sch_sd and len(sch_sd["_schedulers"]) >= 2:
                ms_list = sch_sd.get("milestones", sch_sd.get("_milestones", [eff_warmup]))
                ms0 = int(ms_list[0]) if ms_list else eff_warmup
                prev_planned_epochs = ms0 + int(sch_sd["_schedulers"][1].get("T_max", 18))
            elif isinstance(sch_sd, dict) and "T_max" in sch_sd:
                prev_planned_epochs = int(sch_sd["T_max"])
            else:
                prev_planned_epochs = epochs
        prev_planned_epochs = int(prev_planned_epochs)
        prev_is_cosine_tail = bool(state.get("scheduler_is_cosine_tail", False))
        try:
            optimizer.load_state_dict(state["optimizer"])
            if prev_planned_epochs != epochs and start_epoch > eff_warmup:
                rem_epochs = max(1, epochs - start_epoch + 1)
                for g in optimizer.param_groups:
                    g["initial_lr"] = float(g["lr"])
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=rem_epochs, eta_min=1e-7)
                scheduler_is_cosine_tail = True
                print(
                    f"INFO: Batas epoch diperluas ({prev_planned_epochs} -> {epochs}); "
                    f"CosineAnnealingLR disambung mulus untuk sisa {rem_epochs} epoch (Epoch {start_epoch}..{epochs})."
                )
            else:
                if prev_is_cosine_tail:
                    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1, eta_min=1e-7)
                    scheduler_is_cosine_tail = True
                scheduler.load_state_dict(state["scheduler"])
        except Exception as exc:
            print(f"INFO: Optimizer/scheduler state dimulai ulang karena perbedaan parameter group ({exc}).")
        if "scaler" in state and use_amp:
            scaler.load_state_dict(state["scaler"])
        _restore_rng_state(state.get("rng_state"), train_gen)
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        best_hm_lpips = float(state.get("best_hm_lpips", float("inf")))
        best_hm_lpips_720 = float(state.get("best_hm_lpips_720", float("inf")))
        patience_counter = int(state.get("patience_counter", 0))
        if history_csv.exists():
            history = pd.read_csv(history_csv).to_dict("records")
            # Dedup jika ada pengulangan nomor epoch sebelum start_epoch
            dedup_hist = {}
            for row_h in history:
                ep_h = int(row_h.get("epoch", -1))
                if ep_h < start_epoch:
                    dedup_hist[ep_h] = row_h
            history = [dedup_hist[k] for k in sorted(dedup_hist.keys())]
        print(
            f"Resumed dari {last_state_path} -> lanjut Epoch {start_epoch}/{epochs} "
            f"(best_val={best_val_loss:.4f}, best_hm_lpips_720={best_hm_lpips_720:.4f})"
        )

    if stop_after_epoch is not None and stop_after_epoch < 1:
        raise ValueError("--stop-after-epoch harus bernilai >= 1.")
    target_end_epoch = min(epochs, stop_after_epoch) if stop_after_epoch is not None else epochs

    run_name = f"{loss_mode}_{lr_mode}_lr{base_lr:.0e}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    mlflow_on = False if no_mlflow else configure_mlflow(
        run_name,
        {
            "base_lr": base_lr, "coarse_lr_mult": coarse_lr_mult, "warmup_epochs": eff_warmup, "batch_size": batch_size, "epochs": epochs,
            "stop_after_epoch": stop_after_epoch if stop_after_epoch is not None else epochs,
            "loss_mode": loss_mode, "lr_mode": lr_mode, "pilot_fraction": pilot_fraction,
            "lambda_edge": lambda_edge, "lambda_color": lambda_color, "lambda_smooth": lambda_smooth,
            "lambda_lap": lambda_lap, "lambda_census": lambda_census,
            "lambda_warp_min": lambda_warp_min, "lambda_mask_vis": lambda_mask_vis,
            "lambda_alex": lambda_alex, "lambda_flow_anchor": lambda_flow_anchor,
            "lambda_mask_hinge": lambda_mask_hinge, "lambda_mask_tv": lambda_mask_tv,
            "lambda_mask_hp3_hinge": lambda_mask_hp3_hinge, "use_asym_weight": not no_asym_weight,
            "seed": config.SEED, "train_subset_hash": train_dataset.subset_hash,
            "val_subset_hash": val_dataset.subset_hash,
        },
        env_search_dirs=[data_root, ckpt_dir, ckpt_dir.parent],
    )

    def _fmt_nan(v: float, fmt: str = ".4f") -> str:
        return "NaN" if not math.isfinite(v) else format(v, fmt)

    try:
        if start_epoch == 1 and val_loader is not None:
            b_val = validate_one_epoch(model, val_loader, criterion, lpips_fn=lpips_fn)
            print(
                f"--> Epoch [0/{epochs}] [PRETRAINED BASELINE] Val={b_val['val_loss']:.4f} | "
                f"PSNR={b_val['val_psnr']:.2f}dB (HM={b_val['val_hm_psnr']:.2f}dB) | "
                f"HM_LPIPS={_fmt_nan(b_val['val_hm_lpips'])}(720:{_fmt_nan(b_val['val_hm_lpips_720'])}) | "
                f"LM_LPIPS={_fmt_nan(b_val['val_lm_lpips'])}(720:{_fmt_nan(b_val['val_lm_lpips_720'])}) | "
                f"HM_FlowSM={_fmt_nan(b_val['val_hm_flow_sm'], '.3f')} | "
                f"FlowNorm(HM={_fmt_nan(b_val['val_hm_flow_norm'], '.1f')},LM={_fmt_nan(b_val['val_lm_flow_norm'], '.1f')}) | "
                f"HM_MaskMid={_fmt_nan(b_val['val_hm_mask_mid'] * 100, '.1f')}% "
                f"(Dis={_fmt_nan(b_val['val_hm_mask_mid_disagree'] * 100, '.1f')}%, "
                f"MaskTV={_fmt_nan(b_val['val_hm_mask_tv'], '.3f')}, "
                f"HP3={_fmt_nan(b_val['val_hm_mask_hp3'], '.3f')}, "
                f"TVc={_fmt_nan(b_val['val_hm_mask_tvc'], '.3f')}, "
                f"WarpDiff={_fmt_nan(b_val['val_hm_warp_diff'], '.4f')}) | "
                f"EdgeRatio={b_val['val_edge_ratio']:.3f} (HM={b_val['val_hm_edge_ratio']:.3f}) | "
                f"Collapse={b_val['val_collapse_rate'] * 100:.1f}% (HM={b_val['val_hm_collapse_rate'] * 100:.1f}%)"
            )
            rec0 = {
                "epoch": 0, "loss_mode": loss_mode, "lr_mode": lr_mode,
                "lr_coarse": float("nan"), "lr_fine": float("nan"),
                "grad_norm_mean": float("nan"), "grad_norm_max": float("nan"),
                "train_loss": float("nan"),
                **b_val,
            }
            history.append(rec0)
            pd.DataFrame(history).to_csv(history_csv, index=False)
            if mlflow_on and mlflow is not None:
                mlflow.log_metrics({k: v for k, v in b_val.items() if math.isfinite(v)}, step=0)
        elif start_epoch > 1 and history and mlflow_on and mlflow is not None:
            try:
                _non_metric_keys = {"epoch", "stage", "loss_mode", "lr_mode"}
                for _prev in history:
                    _ep_prev = int(_prev.get("epoch", -1))
                    if 0 <= _ep_prev < start_epoch:
                        _m_prev = {
                            k: float(v) for k, v in _prev.items()
                            if k not in _non_metric_keys and isinstance(v, (int, float)) and math.isfinite(float(v))
                        }
                        if _m_prev:
                            mlflow.log_metrics(_m_prev, step=_ep_prev)
            except Exception as _mlf_exc:
                print(f"INFO: Replay histori ke MLflow dilewati ({_mlf_exc}).")

        trainable_params = [p for p in model.flownet.parameters() if p.requires_grad]

        if start_epoch > target_end_epoch:
            print(
                f"INFO: Checkpoint sudah mencapai Epoch {start_epoch - 1} (>= batas akhir {target_end_epoch}). "
                f"Tidak ada epoch baru dijalankan; hapus atau naikkan --stop-after-epoch untuk melanjutkan."
            )

        for epoch in range(start_epoch, target_end_epoch + 1):
            # Deterministik per epoch agar urutan batch & augmentasi worker identik lintas-run maupun pasca --resume
            train_gen.manual_seed(config.SEED + epoch * 10007)
            active_lrs = [float(g["lr"]) for g in optimizer.param_groups]
            lr_coarse = active_lrs[0]
            lr_fine = active_lrs[-1]
            print(f"=== Epoch [{epoch}/{epochs}] Active LR (pre-update): coarse={lr_coarse:.2e}, fine={lr_fine:.2e} ===")

            model.flownet.train()
            train_loss_total = 0.0
            valid_steps = 0
            grad_norms: List[float] = []

            for step_i, (img0, img1, gt, timestep) in enumerate(train_loader):
                if max_steps and step_i >= max_steps:
                    break
                img0 = img0.to(device, non_blocking=True)
                img1 = img1.to(device, non_blocking=True)
                gt = gt.to(device, non_blocking=True)
                timestep_t = timestep.view(-1, 1, 1, 1).to(device, dtype=img0.dtype)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    imgs = torch.cat((img0, img1), 1)
                    flow_list, mask_logit, merged = model.flownet(imgs, timestep_t, config.RIFE_SCALE_LIST)

                    if loss_mode == "multiscale":
                        loss = 0.0
                        for m in merged:
                            if isinstance(m, tuple):
                                loss = loss + (criterion(m[0], gt) + criterion(m[1], gt)) * 0.5
                            else:
                                loss = loss + criterion(m, gt)
                    elif loss_mode == "merged4":
                        loss = criterion(merged[-1], gt)
                    elif loss_mode == "merged4_smooth":
                        loss = criterion(merged[-1], gt) + lambda_smooth * edge_aware_flow_smoothness(flow_list[-1], gt)
                    elif is_path_b:
                        with torch.amp.autocast("cuda", enabled=False):
                            pred_f = merged[-1].float()
                            gt_f = gt.float()
                            flow_f = flow_list[-1].float()
                            w0_f = rife_warp(img0.float(), flow_f[:, :2])
                            w1_f = rife_warp(img1.float(), flow_f[:, 2:4])
                            loss = (
                                criterion(pred_f, gt_f)
                                + lambda_warp_min * occlusion_aware_warp_min_loss(w0_f, w1_f, gt_f)
                                + lambda_smooth * edge_aware_flow_smoothness(flow_f, gt_f)
                            )
                            if loss_mode == "lap_census_warp_mask":
                                loss = loss + lambda_mask_vis * visibility_guided_mask_loss(
                                    mask_logit.float(), w0_f, w1_f, gt_f
                                )
                    elif is_path_c:
                        with torch.amp.autocast("cuda", enabled=False):
                            pred_f = merged[-1].float()
                            gt_f = gt.float()
                            flow_f = flow_list[-1].float()
                            lap_ps = criterion.lap.forward_per_sample(pred_f, gt_f)
                            alex_stu_ps = criterion.alex.forward_per_sample(pred_f, gt_f)
                            if no_asym_weight:
                                w_asym = torch.ones_like(lap_ps)
                            else:
                                w_asym = compute_soft_asym_weights(img0, img1, gt_f)
                            loss = (
                                ((lambda_lap * lap_ps + lambda_alex * alex_stu_ps) * w_asym).mean()
                                + lambda_smooth * edge_aware_flow_smoothness(flow_f, gt_f)
                            )
                            if lambda_mask_tv > 0.0:
                                loss = loss + lambda_mask_tv * edge_aware_mask_smoothness(mask_logit, gt_f)
                            if loss_mode == "alex_lap_anchor" and teacher_model is not None:
                                with torch.no_grad():
                                    with torch.amp.autocast("cuda", enabled=use_amp):
                                        t_flist, t_ml, t_mg = teacher_model.flownet(imgs, timestep_t, config.RIFE_SCALE_LIST)
                                    t_pred_f = t_mg[-1].float().clamp(0.0, 1.0)
                                    alex_pre_ps = criterion.alex.forward_per_sample(t_pred_f, gt_f)
                                    t_f4 = t_flist[-1].float()
                                    w0_pre = rife_warp(img0.float(), t_f4[:, :2]).clamp(0.0, 1.0)
                                    w1_pre = rife_warp(img1.float(), t_f4[:, 2:4]).clamp(0.0, 1.0)
                                    disagree_pre = (torch.abs(w0_pre - w1_pre).mean(dim=1, keepdim=True) > WARP_DISAGREE_TAU).float()
                                loss = (
                                    loss
                                    + lambda_flow_anchor * alex_gated_coarse_flow_anchor(flow_list, t_flist, alex_pre_ps, alex_stu_ps)
                                    + lambda_mask_hinge * one_sided_mask_hinge_loss(mask_logit, t_ml, disagree_pre)
                                )
                                if lambda_mask_hp3_hinge > 0.0:
                                    loss = loss + lambda_mask_hp3_hinge * flat_local_mask_hp3_hinge(mask_logit, t_ml, gt_f)
                    else:
                        raise ValueError(f"loss_mode tidak dikenali: {loss_mode}")

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                raw_gn = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                gn_val = float(raw_gn.item()) if torch.is_tensor(raw_gn) else float(raw_gn)
                if math.isfinite(gn_val):
                    grad_norms.append(gn_val)
                scaler.step(optimizer)
                scaler.update()

                if not torch.isnan(loss):
                    train_loss_total += float(loss.item())
                    valid_steps += 1
                if step_i % 100 == 0:
                    print(
                        f"Epoch [{epoch}/{epochs}] Step [{step_i}/{len(train_loader)}] "
                        f"Loss={loss.item():.4f} GradNorm={_fmt_nan(gn_val, '.3f')} t={timestep.mean().item():.3f}"
                    )

            avg_train_loss = train_loss_total / max(1, valid_steps)
            gn_mean = float(np.mean(grad_norms)) if grad_norms else float("nan")
            gn_max = float(np.max(grad_norms)) if grad_norms else float("nan")
            scheduler.step()

            # Lepas seluruh tensor batch & cache VRAM latihan sebelum validasi 1080p + LPIPS
            optimizer.zero_grad(set_to_none=True)
            img0 = img1 = gt = timestep_t = imgs = flow_list = mask_logit = merged = loss = None
            pred_f = gt_f = flow_f = w0_f = w1_f = None
            lap_ps = alex_stu_ps = w_asym = t_flist = t_ml = t_mg = t_pred_f = alex_pre_ps = t_f4 = w0_pre = w1_pre = disagree_pre = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if val_loader is not None:
                v_res = validate_one_epoch(model, val_loader, criterion, lpips_fn=lpips_fn)
            else:
                v_res = {
                    "val_loss": avg_train_loss, "val_psnr": 0.0, "val_hm_psnr": 0.0,
                    "val_hm_lpips": float("nan"), "val_lm_lpips": float("nan"),
                    "val_hm_lpips_720": float("nan"), "val_lm_lpips_720": float("nan"),
                    "val_edge_ratio": 1.0, "val_collapse_rate": 0.0,
                    "val_hm_edge_ratio": 1.0, "val_hm_collapse_rate": 0.0,
                    "val_flow_sm": float("nan"), "val_hm_flow_sm": float("nan"),
                    "val_flow_norm": float("nan"), "val_hm_flow_norm": float("nan"), "val_lm_flow_norm": float("nan"),
                    "val_mask_mid": float("nan"), "val_hm_mask_mid": float("nan"),
                    "val_mask_tv": float("nan"), "val_hm_mask_tv": float("nan"),
                    "val_mask_hp3": float("nan"), "val_hm_mask_hp3": float("nan"),
                    "val_mask_tvc": float("nan"), "val_hm_mask_tvc": float("nan"),
                    "val_warp_diff": float("nan"), "val_hm_warp_diff": float("nan"),
                    "val_mask_mid_disagree": float("nan"), "val_hm_mask_mid_disagree": float("nan"),
                }

            val_loss = v_res["val_loss"]
            val_hm_lpips = v_res["val_hm_lpips"]
            val_hm_lpips_sel = v_res["val_hm_lpips_720"] if math.isfinite(v_res["val_hm_lpips_720"]) else val_hm_lpips
            print(
                f"--> Epoch [{epoch}/{epochs}] Train={avg_train_loss:.4f} (GN={_fmt_nan(gn_mean, '.2f')}/{_fmt_nan(gn_max, '.2f')}) | "
                f"Val={val_loss:.4f} | PSNR={v_res['val_psnr']:.2f}dB (HM={v_res['val_hm_psnr']:.2f}dB) | "
                f"HM_LPIPS={_fmt_nan(val_hm_lpips)}(720:{_fmt_nan(v_res['val_hm_lpips_720'])}) | "
                f"LM_LPIPS={_fmt_nan(v_res['val_lm_lpips'])}(720:{_fmt_nan(v_res['val_lm_lpips_720'])}) | "
                f"HM_FlowSM={_fmt_nan(v_res['val_hm_flow_sm'], '.3f')} | "
                f"FlowNorm(HM={_fmt_nan(v_res['val_hm_flow_norm'], '.1f')},LM={_fmt_nan(v_res['val_lm_flow_norm'], '.1f')}) | "
                f"HM_MaskMid={_fmt_nan(v_res['val_hm_mask_mid'] * 100, '.1f')}% "
                f"(Dis={_fmt_nan(v_res['val_hm_mask_mid_disagree'] * 100, '.1f')}%, "
                f"MaskTV={_fmt_nan(v_res['val_hm_mask_tv'], '.3f')}, "
                f"HP3={_fmt_nan(v_res['val_hm_mask_hp3'], '.3f')}, "
                f"TVc={_fmt_nan(v_res['val_hm_mask_tvc'], '.3f')}, "
                f"WarpDiff={_fmt_nan(v_res['val_hm_warp_diff'], '.4f')}) | "
                f"EdgeRatio={v_res['val_edge_ratio']:.3f} (HM={v_res['val_hm_edge_ratio']:.3f}) | "
                f"Collapse={v_res['val_collapse_rate'] * 100:.1f}% (HM={v_res['val_hm_collapse_rate'] * 100:.1f}%)"
            )
            if v_res["val_hm_collapse_rate"] > 0.5:
                print(f"WARNING [Blend-Collapse HM]: Collapse rate High-Motion {v_res['val_hm_collapse_rate'] * 100:.1f}% (>50%)!")

            rec = {
                "epoch": epoch, "loss_mode": loss_mode, "lr_mode": lr_mode,
                "lr_coarse": lr_coarse, "lr_fine": lr_fine,
                "grad_norm_mean": gn_mean, "grad_norm_max": gn_max,
                "train_loss": avg_train_loss,
                **v_res,
            }
            history.append(rec)
            pd.DataFrame(history).to_csv(history_csv, index=False)

            if mlflow_on and mlflow is not None:
                log_m = {
                    "train_loss": avg_train_loss, "lr_coarse": lr_coarse, "lr_fine": lr_fine,
                    "grad_norm_mean": gn_mean, "grad_norm_max": gn_max,
                    **v_res,
                }
                mlflow.log_metrics({k: v for k, v in log_m.items() if math.isfinite(v)}, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                model.save_model(str(best_ckpt))
                print(f"    [BEST val_loss] Val Loss terbaik baru ({best_val_loss:.4f}) -> {best_ckpt / 'flownet.pkl'}")
            else:
                patience_counter += 1
                print(f"    [EarlyStopping] Tidak membaik ({patience_counter}/{patience})")

            if math.isfinite(val_hm_lpips) and val_hm_lpips < best_hm_lpips:
                best_hm_lpips = val_hm_lpips
            if math.isfinite(val_hm_lpips_sel) and val_hm_lpips_sel < best_hm_lpips_720:
                best_hm_lpips_720 = val_hm_lpips_sel
                model.save_model(str(best_lpips_ckpt))
                print(f"    [BEST hm_lpips_720] HM LPIPS(720p_aa) terbaik baru ({best_hm_lpips_720:.4f}) -> {best_lpips_ckpt / 'flownet.pkl'}")

            if epoch % 10 == 0 or (stop_after_epoch is not None and epoch == target_end_epoch):
                ep_dir = ckpt_dir / f"epoch_{epoch}"
                ep_dir.mkdir(parents=True, exist_ok=True)
                model.save_model(str(ep_dir))

            torch.save({
                "epoch": epoch,
                "planned_epochs": epochs,
                "scheduler_is_cosine_tail": scheduler_is_cosine_tail,
                "model": model.flownet.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng_state": _capture_rng_state(train_gen),
                "best_val_loss": best_val_loss,
                "best_hm_lpips": best_hm_lpips,
                "best_hm_lpips_720": best_hm_lpips_720,
                "patience_counter": patience_counter,
                "loss_mode": loss_mode,
                "lr_mode": lr_mode,
            }, ckpt_dir / "last_state.pt")

            if patience_counter >= patience:
                print(f"Early Stopping terpicu di Epoch {epoch} (best_val={best_val_loss:.4f}).")
                break
            if stop_after_epoch is not None and epoch == target_end_epoch and target_end_epoch < epochs:
                print(
                    f"Gerbang bertahap tercapai di Epoch {epoch}/{epochs} "
                    f"(best_val={best_val_loss:.4f}, best_hm_lpips_720={_fmt_nan(best_hm_lpips_720)}). "
                    f"Lanjutkan Epoch {epoch + 1}..{epochs} dengan --resume tanpa --stop-after-epoch."
                )
                break
    finally:
        if mlflow_on and mlflow is not None:
            mlflow.end_run()

    print(
        f"Training tuntas! Best Val Loss={best_val_loss:.4f} | "
        f"Best HM LPIPS(720)={_fmt_nan(best_hm_lpips_720)} | History={history_csv}"
    )
    if auto_disconnect_colab:
        _try_unassign_colab()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-Tuning RIFE v4.26 (IFNet_HDv3; Lokal RTX 4060 Ti & Colab Pro A100/L4)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-lr", type=float, default=3e-5, help="Base LR sesuai Tabel 3.5 (1e-5 sampai 5e-5).")
    parser.add_argument("--coarse-lr-mult", type=float, default=config.FLOWNET_LR_MULTIPLIER, help="Pengali LR coarse (encode+block0..3) pada mode differential/freeze_tier3 (default 0.1).")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Jumlah epoch warmup linear (2 untuk full, 1 untuk pilot singkat).")
    parser.add_argument("--lambda-edge", type=float, default=0.1)
    parser.add_argument("--lambda-color", type=float, default=0.05)
    parser.add_argument("--lambda-smooth", type=float, default=config.LAMBDA_SMOOTH_DEFAULT)
    parser.add_argument("--lambda-lap", type=float, default=0.7, help="Bobot Lap_unw (6 level) untuk mode Jalur B/C.")
    parser.add_argument("--lambda-census", type=float, default=0.05, help="Bobot Ternary255 Census untuk mode Jalur B.")
    parser.add_argument("--lambda-warp-min", type=float, default=0.25, help="Bobot Warp_min sadar-oklusi untuk mode Jalur B.")
    parser.add_argument("--lambda-mask-vis", type=float, default=0.5, help="Bobot MaskVis anti-ghost untuk mode lap_census_warp_mask.")
    parser.add_argument("--lambda-alex", type=float, default=0.8, help="Bobot AlexRaw_Cos (ImageNet murni non-VGG/non-BAPPS) untuk Jalur C.")
    parser.add_argument("--lambda-flow-anchor", type=float, default=0.005, help="Bobot Gated Coarse Flow Anchor untuk mode alex_lap_anchor.")
    parser.add_argument("--lambda-mask-hinge", type=float, default=0.08, help="Bobot One-Sided Mask Hinge untuk mode alex_lap_anchor.")
    parser.add_argument("--lambda-mask-tv", type=float, default=0.0, help="Bobot edge-aware TV pada sigmoid(mask_logit) anti-stippling 2x2.")
    parser.add_argument("--lambda-mask-hp3-hinge", type=float, default=0.0, help="Bobot Opsi B+ local pool8 flat-area HP3 hinge terhadap Teacher (anti-dithering 1px tanpa mengikis TV_coarse).")
    parser.add_argument("--no-asym-weight", action="store_true", help="Nonaktifkan pembobotan lunak asimetri patch w_asym pada Jalur C.")
    parser.add_argument(
        "--loss-mode",
        choices=["multiscale", "merged4", "merged4_smooth", "lap_census_warp", "lap_census_warp_mask", "alex_lap", "alex_lap_anchor"],
        default="merged4",
    )
    parser.add_argument("--lr-mode", choices=["uniform", "differential", "freeze_tier3"], default="differential")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pilot-fraction", type=float, default=1.0, help="Fraksi terstratifikasi deterministik patch train untuk Pilot Study.")
    parser.add_argument("--max-steps", type=int, default=None, help="Batas langkah per epoch (untuk uji cepat/smoke-test).")
    parser.add_argument("--val-limit", type=int, default=None, help="Batas terstratifikasi jumlah sampel validasi per epoch.")
    parser.add_argument("--no-augment", action="store_true", help="Nonaktifkan random flip H/V & temporal reversal.")
    parser.add_argument("--data-root", type=Path, default=config.ROOT_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=config.CHECKPOINTS_DIR)
    parser.add_argument("--resume", action="store_true", help="Lanjutkan dari last_state.pt di --ckpt-dir.")
    parser.add_argument("--resume-path", type=Path, default=None)
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help="Hentikan rapi setelah epoch ke-N sambil menjaga jadwal cosine --epochs utuh untuk --resume bertahap.",
    )
    parser.add_argument("--auto-disconnect-colab", action="store_true", help="Putus VM Colab otomatis setelah selesai.")
    parser.add_argument("--no-mlflow", action="store_true", help="Nonaktifkan logging MLflow/DagsHub (cocok untuk sanity-check cepat).")
    parser.add_argument("--no-val-lpips", action="store_true", help="Nonaktifkan diagnostik val_hm_lpips saat validasi.")
    args = parser.parse_args()

    train_rife(
        epochs=args.epochs, batch_size=args.batch_size, base_lr=args.base_lr, coarse_lr_mult=args.coarse_lr_mult, warmup_epochs=args.warmup_epochs,
        lambda_edge=args.lambda_edge, lambda_color=args.lambda_color, lambda_smooth=args.lambda_smooth,
        lambda_lap=args.lambda_lap, lambda_census=args.lambda_census,
        lambda_warp_min=args.lambda_warp_min, lambda_mask_vis=args.lambda_mask_vis,
        lambda_alex=args.lambda_alex, lambda_flow_anchor=args.lambda_flow_anchor,
        lambda_mask_hinge=args.lambda_mask_hinge, lambda_mask_tv=args.lambda_mask_tv,
        lambda_mask_hp3_hinge=args.lambda_mask_hp3_hinge, no_asym_weight=args.no_asym_weight,
        loss_mode=args.loss_mode, lr_mode=args.lr_mode, patience=args.patience,
        num_workers=args.num_workers, pilot_fraction=args.pilot_fraction, max_steps=args.max_steps,
        val_limit=args.val_limit, no_augment=args.no_augment, data_root=args.data_root,
        ckpt_dir=args.ckpt_dir, resume=args.resume, resume_path=args.resume_path,
        stop_after_epoch=args.stop_after_epoch,
        auto_disconnect_colab=args.auto_disconnect_colab, no_mlflow=args.no_mlflow,
        no_val_lpips=args.no_val_lpips,
    )


if __name__ == "__main__":
    main()
