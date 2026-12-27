"""Colab full training for Adaptive Joint RIFE and recoverable Drive checkpoints."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Optional

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model.IFNet_HDv3 import IFNet
from model.refine import Contextnet, Unet
from model.warplayer import warp as rife_warp
from scripts.vfi_v2.losses_and_ema import ModelEMA, VFILoss
from scripts.vfi_v2.metrics_and_stats_1080p import DISTSMetric, psnr_01, quantize_u8_01, to720_aa
from scripts.vfi_v2.rife_refine_models import pad_to_factor

ROOT = Path(__file__).resolve().parents[1]
PAD_FACTOR_10, PAD_FACTOR_05 = 128, 256
SCALE_10_LIST = (16, 8, 4, 2, 1)
SCALE_05_LIST = (32, 16, 8, 4, 2)
O1_FLOW_DIV, O1_INIT_STD = 64.0, 1e-3
R3_FROZEN_IFNET_MODULES = ("encode", "block0", "block1")
R3_TRAINABLE_IFNET_MODULES = ("block2", "block3", "block4")
TRAIN_MANIFEST = "06_CHECKPOINTS/colab_v2_r3/train_v2_r3_crops_manifest.csv"
VAL_MANIFEST = "05_PATCHES_576_V2/val_1080p/val_manifest_v2.csv"
LEGACY_VAL_MANIFEST = "05_PATCHES_384/val_1080p/val_manifest.csv"
BUNDLE_MANIFEST = "colab_v2_r3_bundle_manifest.json"


@torch.no_grad()
def rife_coarse_flow_p95(
    flownet: nn.Module,
    img0: torch.Tensor,
    img1: torch.Tensor,
) -> torch.Tensor:
    """
    Pure input-only coarse motion probe using frozen `IFNet.encode` + `IFNet.block0(scale=8)`
    at canonical `t=0.5`. ZERO access to GT B!
    Returns tensor `[B]` containing per-sample 95th percentile of `|f_{0.5->0}| + |f_{0.5->1}|` in pixels.
    """
    a_p, _, _ = pad_to_factor(img0.float(), PAD_FACTOR_10)
    c_p, _, _ = pad_to_factor(img1.float(), PAD_FACTOR_10)
    b, _, h, w = a_p.shape
    t05 = torch.full((b, 1, h, w), 0.5, device=a_p.device, dtype=torch.float32)
    f0 = flownet.encode(a_p[:, :3])
    f1 = flownet.encode(c_p[:, :3])
    fl0, _, _ = flownet.block0(torch.cat((a_p[:, :3], c_p[:, :3], f0, f1, t05), dim=1), None, scale=8)
    # Trim padding before computing quantile
    _, _, h0, w0 = img0.shape
    fl0 = fl0[:, :, :h0, :w0]
    mag = torch.hypot(fl0[:, 0], fl0[:, 1]) + torch.hypot(fl0[:, 2], fl0[:, 3])  # [B, H, W]
    # Subsample stride-2 if > 512px for fast exact-like quantile without large sort overhead
    if h0 > 600:
        mag = mag[:, ::2, ::2]
    return torch.quantile(mag.reshape(b, -1), 0.95, dim=1)


class RifeRefineO1Wrapper(nn.Module):
    """
    RIFE + ContextNet + Unet wrapper implementing:
      - Recipe O1: `std=1e-3` output conv init (`0.0` for O0 control) and `flow / flow_div`
        ONLY on `Unet` concatenation channels (preserving raw pixel `flow` for `rife_warp` & `Contextnet`).
      - `joint_fine=False` (`R1b`): `IFNet` 100% frozen (`scale=1.0`).
      - `joint_fine=True`  (`R3`): `IFNet.{encode,block0,block1}` strictly frozen,
        `IFNet.{block2,block3,block4}` trainable at `lr_flow`, PLUS input-only adaptive scale routing
        (`s=0.5` when `rife_coarse_flow_p95(flownet, a, c) >= tau_route` else `s=1.0`).
    """

    def __init__(
        self,
        flownet: nn.Module,
        scale_mode: str = "1.0",
        tau_route: Optional[float] = None,
        joint_fine: bool = False,
        flow_div: float = O1_FLOW_DIV,
        init_std: float = O1_INIT_STD,
    ) -> None:
        super().__init__()
        if scale_mode not in ("1.0", "0.5", "adaptive"):
            raise ValueError(f"Invalid scale_mode: {scale_mode}")
        if scale_mode == "adaptive" and tau_route is None:
            raise ValueError("tau_route is required for adaptive scale_mode")
        self.scale_mode = scale_mode
        self.tau_route = float(tau_route) if tau_route is not None else None
        self.joint_fine = bool(joint_fine)
        self.flow_div = float(flow_div)
        self.init_std = float(init_std)

        # Own copy of IFNet when joint fine-tuning so shared pretrained flownet is NEVER mutated!
        self.flownet = copy.deepcopy(flownet) if joint_fine else flownet
        for p in self.flownet.parameters():
            p.requires_grad_(False)
        if joint_fine:
            for mod_name in R3_TRAINABLE_IFNET_MODULES:
                for p in getattr(self.flownet, mod_name).parameters():
                    p.requires_grad_(True)

        self.contextnet = Contextnet()
        self.unet = Unet()
        if init_std == 0.0:
            nn.init.zeros_(self.unet.conv.weight)
        else:
            nn.init.normal_(self.unet.conv.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.unet.conv.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.joint_fine:
            self.flownet.eval()
        else:
            for mod_name in R3_FROZEN_IFNET_MODULES:
                getattr(self.flownet, mod_name).eval()
        return self

    def _run_fixed_scale(
        self,
        a: torch.Tensor,
        c: torch.Tensor,
        t_tensor: torch.Tensor,
        use_s05: bool,
    ) -> torch.Tensor:
        _, _, h, w = a.shape
        pf = PAD_FACTOR_05 if use_s05 else PAD_FACTOR_10
        sl = list(SCALE_05_LIST if use_s05 else SCALE_10_LIST)
        ap, _, _ = pad_to_factor(a, pf)
        cp, _, _ = pad_to_factor(c, pf)

        if self.joint_fine:
            fl, ml, mg = self.flownet(torch.cat([ap, cp], dim=1), timestep=t_tensor, scale_list=sl)
        else:
            with torch.no_grad():
                fl, ml, mg = self.flownet(torch.cat([ap, cp], dim=1), timestep=t_tensor, scale_list=sl)

        flow = fl[4]
        mask = torch.sigmoid(ml)
        base = mg[4]
        w0 = rife_warp(ap, flow[:, :2])
        w1 = rife_warp(cp, flow[:, 2:4])
        # Contextnet uses RAW pixel flow for internal feature warping!
        c0 = self.contextnet(ap, flow[:, :2])
        c1 = self.contextnet(cp, flow[:, 2:4])
        # Unet receives SCALED flow (`flow / 64.0` in O1) ONLY on concatenation channels!
        flow_for_unet = flow / self.flow_div if self.flow_div != 1.0 else flow
        tmp = self.unet(ap, cp, w0, w1, mask, flow_for_unet, c0, c1)
        res = tmp[:, :3] * 2.0 - 1.0
        return torch.clamp(base + res, 0.0, 1.0)[:, :, :h, :w]

    def forward(self, img0: torch.Tensor, img1: torch.Tensor, timestep=0.5) -> torch.Tensor:
        b = img0.shape[0]
        if torch.is_tensor(timestep):
            tt = timestep.to(device=img0.device, dtype=img0.dtype).view(b, 1, 1, 1)
        else:
            tt = torch.full((b, 1, 1, 1), float(timestep), device=img0.device, dtype=img0.dtype)

        if self.scale_mode == "1.0":
            return self._run_fixed_scale(img0, img1, tt, use_s05=False)
        if self.scale_mode == "0.5":
            return self._run_fixed_scale(img0, img1, tt, use_s05=True)

        # Input-only adaptive scale routing using frozen block0!
        with torch.no_grad():
            with torch.autocast(img0.device.type, enabled=False):
                p95 = rife_coarse_flow_p95(self.flownet, img0, img1)
            use_05_mask = p95 >= float(self.tau_route)

        if bool(use_05_mask.all().item()):
            return self._run_fixed_scale(img0, img1, tt, use_s05=True)
        if bool((~use_05_mask).all().item()):
            return self._run_fixed_scale(img0, img1, tt, use_s05=False)

        # Mixed batch: split cleanly by routed scale, 100% out-of-place differentiable
        idx05 = torch.nonzero(use_05_mask, as_tuple=False).squeeze(1)
        idx10 = torch.nonzero(~use_05_mask, as_tuple=False).squeeze(1)
        out05 = self._run_fixed_scale(img0[idx05], img1[idx05], tt[idx05], use_s05=True)
        out10 = self._run_fixed_scale(img0[idx10], img1[idx10], tt[idx10], use_s05=False)
        out = torch.zeros_like(img0, dtype=out10.dtype)
        out = out.index_copy(0, idx05, out05.to(dtype=out10.dtype))
        out = out.index_copy(0, idx10, out10)
        return out


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class Triplets(Dataset):
    def __init__(self, root, rows, training, seed, crop_size=512):
        self.root, self.rows, self.training = root.resolve(), rows, training
        self.seed, self.crop_size, self.epoch = seed, crop_size, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        paths = [row[f"rel_{k}" if self.training else f"frame_{k}_rel"] for k in "ABC"]
        images = []
        for rel in paths:
            path = (self.root / rel).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("Frame path escapes data root")
            with Image.open(path) as image:
                images.append(np.array(image.convert("RGB")))
        t = float(row["t_pts"])
        if not 0 < t < 1 or len({im.shape for im in images}) != 1:
            raise ValueError(f"Invalid frame triplet {row['triplet_id']}")
        if self.training:
            rng = random.Random((self.seed << 40) + (self.epoch << 24) + index)
            h, w = images[0].shape[:2]
            # Restrict offsets so every 512 crop includes the audited 456 core.
            margin = 4 if row.get("shared_core") == "456" else 0
            y = rng.randint(margin, h-self.crop_size-margin)
            x = rng.randint(margin, w-self.crop_size-margin)
            hflip, vflip = rng.randrange(2), rng.randrange(2)
            images = [im[y:y+self.crop_size, x:x+self.crop_size] for im in images]
            images = [im[::1-2*vflip, ::1-2*hflip] for im in images]
            if rng.randrange(2):
                images.reverse()
                t = 1.0 - t
        tensors = [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1) for im in images]
        return *tensors, torch.tensor(t, dtype=torch.float32), row["triplet_id"]


def load_data(root, bundle_manifest=None):
    train_path, val_path = root / TRAIN_MANIFEST, root / VAL_MANIFEST
    if not val_path.is_file():
        val_path = root / LEGACY_VAL_MANIFEST
    train, val = read_csv(train_path), read_csv(val_path)
    v2 = read_csv(root / "04_TRIPLETS/v2/val_triplets_v2.csv")
    anchors = {r["triplet_id"]: r for r in v2}
    candidates = (bundle_manifest, train_path.with_name(BUNDLE_MANIFEST), root / BUNDLE_MANIFEST)
    metadata = next((p for p in candidates if p is not None and p.is_file()), None)
    if metadata is not None:
        summary = json.loads(metadata.read_text(encoding="utf-8-sig"))
        if (len(train), len(val)) != (summary["train_triplets"], summary["val_triplets"]):
            raise ValueError("Triplet counts differ from the bundle manifest")
        if hashlib.sha256(train_path.read_bytes()).hexdigest() != summary["train_crop_manifest_sha256"]:
            raise ValueError("Train crop manifest hash differs from the bundle manifest")
        if summary.get("val_manifest", val_path.relative_to(root).as_posix()) != val_path.relative_to(root).as_posix():
            raise ValueError("Validation manifest path differs from the bundle manifest")
        if summary.get("crop_shared_core") == 456:
            for row in train:
                row["shared_core"] = "456"
    elif val_path.relative_to(root).as_posix() == VAL_MANIFEST:
        raise FileNotFoundError("The clean dataset requires colab_v2_r3_bundle_manifest.json")
    if not train or not val:
        raise ValueError("Empty Train or Val manifest")
    for rows in (train, val):
        if len({r["triplet_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate triplet ID")
    for row in val:
        anchor = anchors[row["triplet_id"]]
        if any(row[key] != anchor[key] for key in ("clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C")):
            raise ValueError("Validation frame identity mismatch")
        # Keep the same frame-index conditioning as the fixed Stage A/C2 protocol.
        a, b, c = (int(row[f"idx_{letter}"]) for letter in "ABC")
        row["t_pts"] = str((b - a) / (c - a))
    if {r["clip_id"] for r in train} & {r["clip_id"] for r in val}:
        raise ValueError("Train/Val clip overlap")
    digest = hashlib.sha256(train_path.read_bytes() + val_path.read_bytes()).hexdigest()
    return train, val, digest


def load_backbone(path, device):
    model = IFNet()
    state = torch.load(path, map_location="cpu", weights_only=True)
    student = {key.removeprefix("module."): value for key, value in state.items()}
    # The original checkpoint contains training-only teacher and caltime branches.
    student = {key: value for key, value in student.items() if not key.startswith(("teacher.", "caltime."))}
    model.load_state_dict(student, strict=True)
    return model.to(device).eval()


def optimizer_for(model, lr_flow, lr_head):
    partitions = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            lr = lr_flow if name.startswith("flownet.") else lr_head
            wd = 1e-4 if param.ndim >= 2 else 0.0
            partitions.setdefault((lr, wd), []).append(param)
    groups = [{"params": params, "lr": lr, "initial_lr": lr, "weight_decay": wd}
              for (lr, wd), params in partitions.items()]
    return torch.optim.AdamW(groups)


def set_lr(optimizer, step, warmup, total):
    for group in optimizer.param_groups:
        base = group["initial_lr"]
        if step < warmup:
            group["lr"] = base * (step + 1) / warmup
        else:
            fraction = (step - warmup) / max(1, total - warmup - 1)
            group["lr"] = 1e-6 + (base - 1e-6) * (1 + math.cos(math.pi * fraction)) / 2


def save_atomic(path, contents):
    # Drive never sees a partially written checkpoint under its final name.
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(contents, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_history(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def rng_state(device):
    return {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def pack_state(model, optimizer, scaler, ema, progress, signature, device):
    return dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                ema=ema.state_dict() if ema is not None else None, progress=progress,
                signature=signature, rng=rng_state(device))


def resume_state(path, model, optimizer, scaler, signature, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if signature != checkpoint["signature"]:
        raise ValueError("Resume configuration or dataset differs from the saved run")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler.is_enabled() and checkpoint["scaler"]:
        scaler.load_state_dict(checkpoint["scaler"])
    ema = None
    if checkpoint["ema"] is not None:
        ema = ModelEMA(model, decay=.999, tau=2000.0)
        ema.load_state_dict(checkpoint["ema"])
    restore_rng(checkpoint["rng"], device)
    return checkpoint["progress"], ema


@torch.no_grad()
def pre_rife(model, a, c, t, adaptive):
    use_s05 = adaptive and bool(rife_coarse_flow_p95(model.flownet, a, c)[0] >= model.tau_route)
    fp = PAD_FACTOR_05 if use_s05 else PAD_FACTOR_10
    scales = SCALE_05_LIST if use_s05 else SCALE_10_LIST
    h, w = a.shape[-2:]
    ap, _, _ = pad_to_factor(a, fp)
    cp, _, _ = pad_to_factor(c, fp)
    return model.flownet(torch.cat((ap, cp), 1), timestep=t.view(-1, 1, 1, 1),
                         scale_list=list(scales))[2][-1][..., :h, :w]


def transfer(items, device):
    a, b, c, t, names = items
    return *(x.to(device=device, dtype=torch.float32, non_blocking=True).div_(255) for x in (a, b, c)), t.to(device), names


@torch.inference_mode()
def validate(model, dataset, device, dists, lpips, loss_fn, epoch, tags, smoke):
    training_precision = dists.use_bf16_backbone
    dists.use_bf16_backbone = False
    try:
        batch_size = 1
        if tags == ("r3_ema",):
            if smoke:
                batch_size = 2
            elif device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 20*1024**3:
                batch_size = 4
        try:
            return validate_batches(model, dataset, device, dists, lpips, loss_fn, epoch, tags, smoke, batch_size)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
        torch.cuda.empty_cache()
        print("Batch validation did not fit in GPU memory. Retrying with batch size 1.", flush=True)
        return validate_batches(model, dataset, device, dists, lpips, loss_fn, epoch, tags, smoke, 1)
    finally:
        dists.use_bf16_backbone = training_precision


def validate_batches(model, dataset, device, dists, lpips, loss_fn, epoch, tags, smoke, batch_size):
    model.eval()
    seen, results = set(), {tag: [] for tag in tags}
    by_id = {r["triplet_id"]: r for r in dataset.rows}
    next_log = 100
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0 if smoke else 4,
                        pin_memory=device.type == "cuda")
    for items in loader:
        a, b, c, t, names = transfer(items, device)
        if seen.intersection(names) or len(set(names)) != len(names):
            raise ValueError("Repeated validation triplet")
        seen.update(names)
        gt = quantize_u8_01(b)
        gt_features = dists.prepare_target_cache(gt) if len(tags) > 1 else None
        gt_lp = (gt if smoke else to720_aa(gt)) * 2 - 1
        for tag in tags:
            pred = model(a, c, t) if tag == "r3_ema" else pre_rife(model, a, c, t, tag == "pre_adaptive_nohead")
            pred = quantize_u8_01(pred)
            scores = (dists.forward_per_sample(pred, gt).tolist() if gt_features is None
                      else [dists.forward_with_target_cache(pred, gt_features)])
            lp = lpips((pred if smoke else to720_aa(pred))*2-1, gt_lp).flatten(1).mean(1).tolist()
            for i, tid in enumerate(names):
                p, q = pred[i:i+1], gt[i:i+1]
                loss = float(loss_fn.charb(p, q) + loss_fn.lap_weight * loss_fn.lap(p, q))
                values = (loss + loss_fn.lambda_dists*scores[i], psnr_01(p, q), scores[i], lp[i])
                if not all(math.isfinite(x) for x in values):
                    raise FloatingPointError(f"Non-finite validation metric at {tid}")
                high = by_id[tid]["is_high_motion"].lower() in {"true", "1"}
                results[tag].append((high, *values))
        if len(seen) >= next_log or len(seen) == len(dataset):
            print(f"Epoch {epoch} validation: {len(seen)}/{len(dataset)}", flush=True)
            next_log += 100
    if seen != by_id.keys():
        raise ValueError("Validation ID bijection failed")
    entries = []
    for tag, values in results.items():
        all_values = np.array(values)
        hm = all_values[all_values[:, 0] == 1]
        lm = all_values[all_values[:, 0] == 0]
        if not len(hm) or not len(lm):
            raise ValueError("Validation requires both HM and LM")
        entries.append(dict(epoch=epoch, model=tag, val_loss=float(all_values[:, 1].mean()),
                            PSNR=float(all_values[:, 2].mean()), HM_PSNR=float(hm[:, 2].mean()),
                            LM_PSNR=float(lm[:, 2].mean()), DISTS=float(all_values[:, 3].mean()),
                            HM_DISTS=float(hm[:, 3].mean()), LPIPS_720p=float(all_values[:, 4].mean()),
                            HM_LPIPS=float(hm[:, 4].mean()), LM_LPIPS=float(lm[:, 4].mean())))
    return entries


def create_smoke_data(root):
    rows = []
    rng = np.random.default_rng(11)
    for i in range(2):
        paths = []
        a = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        for j in range(3):
            path = f"sample{i}_{j}.png"
            Image.fromarray(np.roll(a, j, axis=1)).save(root / path)
            paths.append(path)
        row = dict(triplet_id=str(i), t_pts=str(1/3 if i else .5), is_high_motion=str(not i))
        for letter, path in zip("ABC", paths):
            row.update({f"rel_{letter}": path, f"frame_{letter}_rel": path})
        rows.append(row)
    return rows, rows, "synthetic-r3-smoke-v1"


def open_tracker(args):
    if not args.mlflow:
        return None
    import dagshub
    import mlflow
    if not args.dagshub_repo or "/" not in args.dagshub_repo:
        raise ValueError("--mlflow requires --dagshub-repo OWNER/REPO")
    owner, name = args.dagshub_repo.split("/", 1)
    dagshub.init(repo_owner=owner, repo_name=name, mlflow=True)
    mlflow.set_experiment("VFI-v2-R3")
    return mlflow


def run(args, root, ckpt_dir, smoke=False, stop_after_epoch=None):
    import lpips

    use_cuda = torch.cuda.is_available()
    if not use_cuda and not smoke:
        raise RuntimeError("Select a GPU runtime in Colab")
    device = torch.device("cuda" if use_cuda else "cpu")
    if smoke:
        from model import warplayer

        warplayer.device = device
        warplayer.backwarp_tenGrid.clear()
    torch.backends.cudnn.deterministic = args.deterministic
    torch.backends.cudnn.benchmark = not args.deterministic and use_cuda
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if smoke:
        torch.set_num_threads(2)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
    dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    train_rows, val_rows, fingerprint = (create_smoke_data(root) if smoke else
                                         load_data(root, ckpt_dir.parent / BUNDLE_MANIFEST))
    train = Triplets(root, train_rows, True, args.seed, 128 if smoke else 512)
    val = Triplets(root, val_rows, False, args.seed)
    batch = 2 if smoke else args.batch_size
    micro = 1 if smoke else min(batch, args.micro_batch_size or batch)
    epochs = 2 if smoke else args.epochs
    steps = math.ceil(len(train) / batch)
    signature = dict(fingerprint=fingerprint, epochs=epochs, batch_size=batch,
                     lr_flow=args.lr_flow, lr_head=args.lr_head, seed=args.seed, tau_route=args.tau_route,
                     deterministic=args.deterministic, pretrained_hash=hashlib.sha256(args.pretrained.read_bytes()).hexdigest())
    backbone = load_backbone(args.pretrained, device)
    model = RifeRefineO1Wrapper(backbone, "adaptive", args.tau_route, joint_fine=True).to(device)
    del backbone
    optimizer = optimizer_for(model, args.lr_flow, args.lr_head)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and dtype == torch.float16)
    dists = DISTSMetric(pretrained=True, use_bf16_backbone=use_cuda).to(device).eval()
    lpips_model = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    criterion = VFILoss(dists, lambda_dists=.5, lap_weight=.25, lap_levels=3)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last = ckpt_dir / "last_state.pt"
    history_path = ckpt_dir / "training_history_v2_r3.csv"

    if args.resume and last.is_file():
        progress, ema = resume_state(last, model, optimizer, scaler, signature, device)
        history = progress["history"]
        write_history(history_path, history)
        print(f"Resumed epoch {progress['epoch'] + 1}, batch {progress['batch'] + 1}", flush=True)
    else:
        if last.exists() or history_path.exists():
            raise FileExistsError("Checkpoint directory already contains a run. Use --resume.")
        ema = None
        history = validate(model, val, device, dists, lpips_model, criterion, 0,
                           ("pre_s10", "pre_adaptive_nohead"), smoke)
        progress = dict(epoch=0, batch=0, history=history, best_hm=math.inf, best_loss=math.inf)
        save_atomic(last, pack_state(model, optimizer, scaler, ema, progress, signature, device))
        write_history(history_path, history)
        print(f"Epoch 0: {history}", flush=True)

    tracker = open_tracker(args) if not smoke else None
    if tracker:
        tracker.start_run(run_id=progress.get("mlflow_run_id"))
        progress["mlflow_run_id"] = tracker.active_run().info.run_id
        tracker.log_params({k: v for k, v in signature.items() if k != "fingerprint"})

    for epoch in range(progress["epoch"], epochs):
        model.train()
        train.epoch = epoch
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        start_batch = progress["batch"]
        sampler = [order[i:i + batch] for i in range(start_batch * batch, len(order), batch)]
        batches = DataLoader(train, batch_sampler=sampler, num_workers=0 if smoke else args.workers,
                             pin_memory=use_cuda, generator=torch.Generator().manual_seed(args.seed + epoch))
        for batch_num, items in enumerate(batches, start_batch):
            a, b, c, t, _ = transfer(items, device)
            set_lr(optimizer, epoch * steps + batch_num, steps, epochs * steps)
            optimizer.zero_grad(set_to_none=True)
            running = 0.0
            for start in range(0, len(a), micro):
                group = slice(start, start + micro)
                with torch.autocast(device.type, dtype=dtype, enabled=use_cuda):
                    pred = model(a[group], c[group], t[group])
                    loss, _ = criterion(pred, b[group])
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite train loss")
                weight = len(a[group]) / len(a)
                scaler.scale(loss * weight).backward()
                running += float(loss.detach()) * weight
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            if not scaler.is_enabled() and not bool(torch.isfinite(grad)):
                raise FloatingPointError("Non-finite train gradients")
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None and scaler.get_scale() >= old_scale:
                ema.update(model)
            progress.update(epoch=epoch, batch=batch_num + 1)
            if (batch_num + 1) % 100 == 0 or batch_num + 1 == steps:
                print(f"Epoch {epoch+1}/{epochs} batch {batch_num+1}/{steps} loss={running:.5f}", flush=True)
            if (batch_num + 1) % args.save_every == 0:
                save_atomic(last, pack_state(model, optimizer, scaler, ema, progress, signature, device))
        if ema is None:
            ema = ModelEMA(model, decay=.999, tau=2000.0)
        progress.update(epoch=epoch, batch=steps)
        save_atomic(last, pack_state(model, optimizer, scaler, ema, progress, signature, device))
        metric, = validate(ema.ema, val, device, dists, lpips_model, criterion, epoch + 1, ("r3_ema",), smoke)
        history.append(metric)
        baseline = history[0]
        lm_safe = (metric["LM_LPIPS"] - baseline["LM_LPIPS"] <= .003
                   and metric["LM_PSNR"] - baseline["LM_PSNR"] >= -.15)
        model_export = dict(model=ema.ema.state_dict(), tau_route=args.tau_route, epoch=epoch + 1, metrics=metric)
        if metric["val_loss"] < progress["best_loss"]:
            progress["best_loss"] = metric["val_loss"]
            save_atomic(ckpt_dir / "best_val_loss.pt", model_export)
        if lm_safe and metric["HM_LPIPS"] < progress["best_hm"]:
            progress["best_hm"] = metric["HM_LPIPS"]
            save_atomic(ckpt_dir / "best_hm_lpips.pt", model_export)
        progress.update(epoch=epoch + 1, batch=0)
        save_atomic(last, pack_state(model, optimizer, scaler, ema, progress, signature, device))
        write_history(history_path, history)
        print(f"Validation complete: {metric}; lm_safe={lm_safe}", flush=True)
        if tracker:
            tracker.log_metrics({k: v for k, v in metric.items() if k not in {"model", "epoch"}}, step=epoch + 1)
        if stop_after_epoch == epoch + 1:
            break
    if tracker:
        tracker.end_run()
    return progress


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "06_CHECKPOINTS/colab_v2_r3/checkpoints_v2_r3_clean")
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr-flow", type=float, default=3e-5)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--tau-route", type=float, default=130.512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--dagshub-repo")
    parser.add_argument("--auto-disconnect-colab", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.save_every) <= 0 or min(args.workers, args.micro_batch_size) < 0:
        parser.error("Invalid training dimensions")
    args.pretrained = args.pretrained or args.data_root / "06_CHECKPOINTS/pretrained/flownet.pkl"
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="vfi_r3_smoke_") as tmp:
            root = Path(tmp)
            args.resume = False
            first = run(args, root, root / "ckpt", smoke=True, stop_after_epoch=1)
            args.resume = True
            second = run(args, root, root / "ckpt", smoke=True)
            assert first["epoch"] == 1 and second["epoch"] == 2
            assert len(second["history"]) == 4
            saved = torch.load(root / "ckpt/last_state.pt", map_location="cpu", weights_only=True)
            assert saved["ema"]["updates"] == 1
            assert all(int(state["step"]) == 2 for state in saved["optimizer"]["state"].values())
            assert (root / "ckpt/best_val_loss.pt").is_file()
            print("R3 training + evaluation + resume smoke passed.", flush=True)
    else:
        progress = run(args, args.data_root, args.ckpt_dir)
        if args.auto_disconnect_colab and progress["epoch"] == args.epochs:
            from google.colab import runtime
            runtime.unassign()


if __name__ == "__main__":
    cli()
