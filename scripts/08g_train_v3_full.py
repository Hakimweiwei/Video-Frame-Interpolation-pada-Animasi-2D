#!/usr/bin/env python3
"""
Fine-Tuning Skala Penuh Train v3 (4.697 Triplet Full-BG) & Screening Bobot DISTS (08g).

Skrip terpisah dari `08f_run_v3_nobg_pilot.py` agar skrip dan artefak pilot 300 tetap
100% beku demi reproduksibilitas Bab IV. Komponen teruji diimpor ulang dari `08f`
tanpa memodifikasi `08f`.

Fitur utama:
  1. Mengunci SHA-256 `train_v3_clean_manifest.csv` (4.697 triplet Full-BG, tanpa `_alpha/`),
     `val_v3_clean_manifest.csv` (890 triplet Val v3), dan `pretrained/flownet.pkl`.
  2. Subcommand `train`:
       - Default screening: `--lambdas 0.5,0.1,0.0`, `--seeds 42`, `--epochs 2`
         (`2.350` optimizer step pada `batch_size=4`), warmup + cosine selesai utuh di `total_steps`.
       - Simpan checkpoint EMA di akhir SETIAP epoch (`ema_ep{ep}_step{steps}.pt`)
         plus `ema_step{total_steps}.pt` dan `last_state.pt`.
       - Opsi tahap 3: `--unfreeze-coarse` (membuka `block0..1` dengan `--coarse-lr-scale 0.3`
         dan memisahkan direktori checkpoint/eval agar tidak menimpa run beku).
       - Invarian `08f` penuh: hitung hanya optimizer step aktual bebas FP16 overflow skip,
         hard-fail jika `optimizer_steps != total_steps` atau `ema.updates != total_steps`,
         dan validasi signature + hitungan step saat `--resume`.
  3. Subcommand `eval`:
       - Reuse `--val-prep-dir` dan `--pretrained-cache-dir` HANYA jika signature identik
         (`val_manifest_sha256`, `val_alpha_manifest_sha256`, hash bytes seluruh PNG `alpha_B`,
         `expected_tids_sha256`, `metrics_config`, dan `ckpt_sha256` pretrained); jika tidak
         cocok wajib hitung ulang.
       - Flag opsional `--eval-all-epochs` untuk mengevaluasi checkpoint per-epoch dan
         mengecek konsistensi peringkat lintas epoch.
       - Aturan eliminasi screening terkunci (`evaluate_lambda_screening_rule`) pada Val v3 (`ALL`)
         dengan `Whole DISTS` dipisahkan sebagai metrik *in-objective*.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _lib08f():
    """Import modul `08f_run_v3_nobg_pilot` secara malas tanpa memicu import `torch`."""
    return importlib.import_module("scripts.08f_run_v3_nobg_pilot")


# ----------------------------------------------------------------------------- Konstanta Terkunci

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_V3_MANIFEST_REL = Path("05_PATCHES_576_V3_CLEAN/train_v3_clean_manifest.csv")
DEFAULT_VAL_V3_MANIFEST_REL = Path("05_PATCHES_V3_EVAL/val_1080p_v3/val_v3_clean_manifest.csv")
DEFAULT_PRETRAINED_REL = Path("06_CHECKPOINTS/pretrained/flownet.pkl")
DEFAULT_OUT_DIR_REL = Path("08_VISUAL_COMPARISON/V3_FULL_LAMBDA_ABLATION")
DEFAULT_VAL_PREP_REL = Path("08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT/prep")
DEFAULT_PRETRAINED_CACHE_REL = Path("08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT/eval")

LOCKED_TRAIN_V3_SHA256 = "d2c541b93e1461a9ebd7ee7a3b1d9738feb2aae414117c92f384d3b58ae000da"
LOCKED_VAL_V3_SHA256 = "56c5fece02af8f28d15c0df40073c4aa7e8be4f2ff443d81ac91b0c8b9da72a0"
LOCKED_FLOWNET_SHA256 = "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f"

EXTRA_FROZEN_OUT_DIRS = (
    "08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT",
)

COARSE_IFNET_MODULES = ("block0", "block1")
ALWAYS_FROZEN_IFNET_MODULES = ("encode",)

DEFAULT_LAMBDAS = (0.5, 0.1, 0.0)
DEFAULT_SEEDS = (42,)
DEFAULT_EPOCHS = 2
DEFAULT_BATCH_SIZE = 4
DEFAULT_MICRO_BATCH_SIZE = 2
DEFAULT_LR_FLOW = 3e-5
DEFAULT_COARSE_LR_SCALE = 0.3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_LAP_WEIGHT = 0.25
DEFAULT_LAP_LEVELS = 3
DEFAULT_EMA_DECAY = 0.99
DEFAULT_EMA_TAU = 0.0
DEFAULT_BOOTSTRAP_B = 2000

EVAL_SPLITS: Tuple[str, ...] = ("ALL", "LM", "MM", "HM", "S1", "S2")

SCREENING_PSNR_DROP_LIMIT = 0.10
SCREENING_LPIPS_MARGIN = 0.0015

# Metrik objektif non-loss vs metrik in-objective (DISTS dipisah tegas)
OBJECTIVE_EVAL_METRICS = (
    "whole_psnr",
    "whole_ssim",
    "whole_lpips",
    "char_roi_psnr",
    "char_roi_ssim",
    "char_roi_lpips",
    "bg_roi_psnr",
    "bg_roi_ssim",
    "bg_roi_lpips",
)
IN_OBJECTIVE_METRICS = ("whole_dists",)


# ----------------------------------------------------------------------------- Helper Umum & Guardrail


def assert_not_frozen_full_output(data_root: Path, out_dir: Path) -> Path:
    """Pastikan `out_dir` tidak menimpa folder beku `08f` maupun folder hasil pilot `V3_PILOT_NOBG_FT`."""
    m = _lib08f()
    resolved = m.assert_not_frozen_output(data_root, out_dir)
    root = Path(data_root).resolve()
    for rel in EXTRA_FROZEN_OUT_DIRS:
        frozen = (root / rel).resolve()
        if resolved == frozen or frozen in resolved.parents:
            raise ValueError(
                f"Output dir {resolved} berada di dalam folder pilot beku {frozen}; "
                "gunakan direktori terpisah seperti 08_VISUAL_COMPARISON/V3_FULL_LAMBDA_ABLATION."
            )
    return resolved


def lambda_tag(lam: float) -> str:
    """Konversi nilai `lambda_dists` ke tag direktori deterministik yang aman di semua OS."""
    val = float(lam)
    if not (math.isfinite(val) and val >= 0.0):
        raise ValueError(f"lambda_dists harus >= 0 dan finite, diterima: {lam!r}")
    if val == 0.0:
        val = 0.0  # normalisasi -0.0
    txt = f"{val:.6g}"
    if "." not in txt and "e" not in txt and "E" not in txt:
        txt = f"{txt}.0"
    return "lam" + txt.replace(".", "p").replace("-", "m").replace("+", "")


def parse_lambdas(spec: str) -> List[float]:
    vals: List[float] = []
    seen_tags = set()
    for tok in str(spec).split(","):
        s = tok.strip()
        if not s:
            continue
        v = float(s)
        tag = lambda_tag(v)
        if tag in seen_tags:
            raise ValueError(f"Duplikat nilai lambda pada --lambdas: {spec!r}")
        seen_tags.add(tag)
        vals.append(v)
    if not vals:
        raise ValueError("--lambdas tidak boleh kosong")
    return vals


def parse_seeds(spec: str) -> List[int]:
    vals = [int(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    if not vals:
        raise ValueError("--seeds tidak boleh kosong")
    if len(set(vals)) != len(vals):
        raise ValueError(f"Duplikat seed pada --seeds: {spec!r}")
    return vals


def _run_subdirs(out_dir: Path, unfreeze_coarse: bool) -> Tuple[Path, Path, str]:
    if unfreeze_coarse:
        return (
            out_dir / "checkpoints_unfrozen_coarse",
            out_dir / "eval_unfrozen_coarse",
            "LAPORAN_V3_FULL_UNFROZEN_COARSE.md",
        )
    return (
        out_dir / "checkpoints",
        out_dir / "eval",
        "LAPORAN_V3_FULL_SCREENING.md",
    )


def _compute_warmup_steps(steps_per_epoch: int, total_steps: int, warmup_override: Optional[int] = None) -> int:
    if warmup_override is not None:
        w = int(warmup_override)
        if w < 0 or w >= total_steps:
            raise ValueError(f"warmup_steps ({w}) harus dalam [0, {total_steps - 1}]")
        return w
    return min(int(steps_per_epoch), max(1, int(total_steps) // 10))


# ----------------------------------------------------------------------------- Dataset Full-BG Train v3


class V3FullDataset:
    """
    Dataset map-style top-level (picklable di Windows untuk `--workers > 0`) untuk `Train v3` penuh
    (576x576 Full-BG, tanpa `_alpha/`). Memakai `deterministic_aug_params` dari `08f` agar augmentasi
    berpasangan identik lintas `lambda`, tanpa memicu import `torch` saat import modul.
    """

    def __init__(
        self,
        clean_root: Path,
        rows: Sequence[Mapping[str, str]],
        seed: int = 42,
    ) -> None:
        self.clean_root = Path(clean_root)
        self.rows = [dict(r) for r in rows]
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        m = _lib08f()
        row = self.rows[index]
        imgs = [
            m._load_rgb_u8(m.resolve_safe_relpath(self.clean_root, str(row[f"rel_{fk}"]).strip()))
            for fk in ("A", "B", "C")
        ]
        aug = m.deterministic_aug_params(self.seed, self.epoch, index)
        sy = slice(None, None, -1) if aug["vflip"] else slice(None)
        sx = slice(None, None, -1) if aug["hflip"] else slice(None)
        imgs = [np.ascontiguousarray(im[sy, sx]) for im in imgs]
        if aug["reverse"]:
            imgs.reverse()

        t_imgs = [torch.from_numpy(im).permute(2, 0, 1).float().div_(255.0) for im in imgs]
        return (
            t_imgs[0],
            t_imgs[1],
            t_imgs[2],
            torch.tensor(0.5, dtype=torch.float32),
            str(row["triplet_id"]),
        )


def make_v3_full_dataset(
    clean_root: Path,
    rows: Sequence[Mapping[str, str]],
    seed: int = 42,
) -> V3FullDataset:
    """Bangun `V3FullDataset` top-level yang picklable di Windows (`--workers >= 0`)."""
    return V3FullDataset(clean_root=clean_root, rows=rows, seed=seed)


# ----------------------------------------------------------------------------- Model & Optimizer (Support --unfreeze-coarse)


def build_full_ifnet_model(
    pretrained_path: Path,
    device,
    trainable: bool = True,
    unfreeze_coarse: bool = False,
):
    """
    Bangun model `PureIFNetFixedScale` dari `08f`.
    - `unfreeze_coarse=False` (default): identik dengan `08f` (`block2..4` trainable, `encode/block0/block1` beku).
    - `unfreeze_coarse=True`: membuka `block0..1` bersama `block2..4`; hanya `encode` yang tetap beku & `.eval()`.
    """
    import types

    m = _lib08f()
    model = m.build_pure_ifnet_model(pretrained_path, device=device, trainable=trainable)
    if trainable and unfreeze_coarse and hasattr(model, "flownet"):
        for mod_name in COARSE_IFNET_MODULES:
            if hasattr(model.flownet, mod_name):
                for p in getattr(model.flownet, mod_name).parameters():
                    p.requires_grad_(True)

        def _train_unfrozen_coarse(self, mode: bool = True):
            super(type(self), self).train(mode)
            if not getattr(self, "allow_train", True):
                self.flownet.eval()
            else:
                for mod_name in ALWAYS_FROZEN_IFNET_MODULES:
                    if hasattr(self.flownet, mod_name):
                        getattr(self.flownet, mod_name).eval()
            return self

        model.train = types.MethodType(_train_unfrozen_coarse, model)
    return model


def build_full_optimizer(
    model,
    lr_flow: float = DEFAULT_LR_FLOW,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    unfreeze_coarse: bool = False,
    coarse_lr_scale: float = DEFAULT_COARSE_LR_SCALE,
):
    """
    Bangun AdamW tanpa weight decay pada parameter 1D/bias.
    Saat `unfreeze_coarse=True`, parameter pada `block0`/`block1` mendapat `lr = lr_flow * coarse_lr_scale`.
    """
    import torch
    from scripts.vfi_v2.losses_and_ema import build_adamw_no_decay_1d

    if not unfreeze_coarse:
        opt = build_adamw_no_decay_1d(model, lr=float(lr_flow), weight_decay=float(weight_decay))
        for grp in opt.param_groups:
            grp["initial_lr"] = float(grp["lr"])
        return opt

    coarse_lr = float(lr_flow) * float(coarse_lr_scale)
    if not (math.isfinite(coarse_lr) and coarse_lr > 0.0):
        raise ValueError(f"coarse_lr harus > 0 dan finite (lr_flow={lr_flow}, coarse_lr_scale={coarse_lr_scale})")

    groups_map: Dict[Tuple[str, bool], List[Any]] = {
        ("coarse", True): [],
        ("coarse", False): [],
        ("fine", True): [],
        ("fine", False): [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_coarse = any(f".{cm}." in f".{name}" or name.startswith(f"{cm}.") for cm in COARSE_IFNET_MODULES)
        use_decay = not (p.ndim < 2 or name.endswith(".bias"))
        groups_map[("coarse" if is_coarse else "fine", use_decay)].append(p)

    param_groups = []
    for (tier, use_decay), params in groups_map.items():
        if not params:
            continue
        lr_val = coarse_lr if tier == "coarse" else float(lr_flow)
        param_groups.append(
            {
                "params": params,
                "lr": lr_val,
                "initial_lr": lr_val,
                "weight_decay": float(weight_decay) if use_decay else 0.0,
                "tier": tier,
            }
        )
    if not param_groups:
        raise RuntimeError("Tidak ada parameter trainable pada model untuk optimizer.")
    return torch.optim.AdamW(param_groups)


# ----------------------------------------------------------------------------- Stage 1: train


def run_train(
    data_root: Path,
    out_dir: Path,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    target_steps: Optional[int] = None,
    warmup_steps_override: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    micro_batch_size: int = DEFAULT_MICRO_BATCH_SIZE,
    lr_flow: float = DEFAULT_LR_FLOW,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    lap_weight: float = DEFAULT_LAP_WEIGHT,
    ema_decay: float = DEFAULT_EMA_DECAY,
    ema_tau: float = DEFAULT_EMA_TAU,
    unfreeze_coarse: bool = False,
    coarse_lr_scale: float = DEFAULT_COARSE_LR_SCALE,
    workers: int = 0,
    device_arg: str = "auto",
    resume: bool = True,
    skip_sha_check: bool = False,
    pretrained_path: Optional[Path] = None,
    train_manifest_path: Optional[Path] = None,
    model_factory: Optional[Callable[[Any], Any]] = None,
    dists_factory: Optional[Callable[[Any], Any]] = None,
) -> Dict[str, Any]:
    """
    Latih kandidat `lambda_dists` x `seeds` pada `Train v3` penuh (`4.697` triplet Full-BG).
    Menyimpan checkpoint EMA di akhir setiap epoch (`ema_ep{ep}_step{steps}.pt`)
    plus `ema_step{total_steps}.pt` dan `last_state.pt`.
    """
    import torch
    from torch.utils.data import DataLoader
    from scripts.vfi_v2.losses_and_ema import ModelEMA, VFILoss
    from scripts.vfi_v2.metrics_and_stats_1080p import DISTSMetric

    m = _lib08f()
    data_root = Path(data_root)
    out_dir = assert_not_frozen_full_output(data_root, Path(out_dir))
    ckpt_root, _, _ = _run_subdirs(out_dir, unfreeze_coarse=unfreeze_coarse)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    pre_p = Path(pretrained_path) if pretrained_path else (data_root / DEFAULT_PRETRAINED_REL)
    train_p = Path(train_manifest_path) if train_manifest_path else (data_root / DEFAULT_TRAIN_V3_MANIFEST_REL)
    sha_flow = m.verify_sha256(pre_p, LOCKED_FLOWNET_SHA256, "pretrained/flownet.pkl", skip=skip_sha_check)
    sha_train = m.verify_sha256(train_p, LOCKED_TRAIN_V3_SHA256, "train_v3_clean_manifest.csv", skip=skip_sha_check)

    train_rows = m._read_csv(train_p)
    if not train_rows:
        raise RuntimeError(f"train_v3_clean_manifest.csv kosong: {train_p}")
    clean_root = train_p.parent

    if int(batch_size) <= 0 or int(micro_batch_size) <= 0:
        raise ValueError("batch_size dan micro_batch_size harus > 0")
    if int(epochs) <= 0 and target_steps is None:
        raise ValueError("epochs harus > 0 bila target_steps tidak diset")

    steps_per_epoch = math.ceil(len(train_rows) / int(batch_size))
    total_steps = int(target_steps) if target_steps is not None else int(epochs) * steps_per_epoch
    if total_steps <= 0:
        raise ValueError(f"total_steps harus > 0, dihitung: {total_steps}")
    warmup_steps = _compute_warmup_steps(steps_per_epoch, total_steps, warmup_override=warmup_steps_override)
    micro = min(int(micro_batch_size), int(batch_size))

    device = m._resolve_device(device_arg)
    use_cuda = device.type == "cuda"
    amp_dtype = torch.float16 if use_cuda else torch.float32

    lam_list = [float(x) for x in lambdas]
    seed_list = [int(s) for s in seeds]
    for lam in lam_list:
        lambda_tag(lam)  # validasi awal sebelum memulai loop

    # Muat train_summary.json lama bila --resume agar run sebelumnya tetap tercatat
    summary_path = ckpt_root / "train_summary.json"
    results: Dict[str, Any] = {}
    if resume and summary_path.is_file():
        try:
            old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(old_summary, dict) and isinstance(old_summary.get("runs"), dict):
                results.update(old_summary["runs"])
        except (OSError, ValueError):
            pass

    for seed in seed_list:
        for lam in lam_list:
            ltag = lambda_tag(lam)
            run_key = f"{ltag}/seed_{seed}"
            run_dir = ckpt_root / ltag / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            final_ckpt_name = f"ema_step{total_steps}.pt"
            final_ckpt = run_dir / final_ckpt_name
            last_ckpt = run_dir / "last_state.pt"
            hist_csv = run_dir / "train_history.csv"

            signature = {
                "script": "08g_train_v3_full",
                "lambda_dists": float(lam),
                "lam_tag": ltag,
                "seed": int(seed),
                "n_train": len(train_rows),
                "train_manifest_sha256": sha_train,
                "pretrained_sha256": sha_flow,
                "patch_size": int(m.PATCH_SIZE),
                "epochs": int(epochs),
                "total_steps": int(total_steps),
                "warmup_steps": int(warmup_steps),
                "batch_size": int(batch_size),
                "lr_flow": float(lr_flow),
                "weight_decay": float(weight_decay),
                "lap_weight": float(lap_weight),
                "lap_levels": int(DEFAULT_LAP_LEVELS),
                "ema_decay": float(ema_decay),
                "ema_tau": float(ema_tau),
                "unfreeze_coarse": bool(unfreeze_coarse),
                "coarse_lr_scale": float(coarse_lr_scale) if unfreeze_coarse else 0.0,
            }

            if resume and final_ckpt.is_file():
                blob = torch.load(final_ckpt, map_location="cpu", weights_only=True)
                sig_ok = isinstance(blob, dict) and blob.get("signature") == signature
                opt_ok = isinstance(blob, dict) and int(blob.get("optimizer_steps", -1)) == total_steps
                ema_ok = isinstance(blob, dict) and int(blob.get("ema_updates", -1)) == total_steps
                if sig_ok and opt_ok and ema_ok:
                    ep_ckpts = sorted(str(p) for p in run_dir.glob("ema_ep*_step*.pt"))
                    print(f"[train:{run_key}] skip (--resume, {final_ckpt_name} cocok)", flush=True)
                    results[run_key] = {
                        "status": "skipped_resume",
                        "lam_tag": ltag,
                        "lambda_dists": float(lam),
                        "seed": int(seed),
                        "checkpoint": str(final_ckpt),
                        "epoch_checkpoints": ep_ckpts,
                        "total_steps": total_steps,
                        "optimizer_steps": int(blob.get("optimizer_steps", total_steps)),
                        "skipped_overflow_steps": int(blob.get("skipped_overflow_steps", 0)),
                        "ema_updates": int(blob.get("ema_updates", total_steps)),
                    }
                    del blob
                    continue
                raise ValueError(
                    f"Checkpoint final tidak valid pada {final_ckpt} untuk --resume "
                    f"(sig_ok={sig_ok}, optimizer_steps={blob.get('optimizer_steps') if isinstance(blob, dict) else None}, "
                    f"ema_updates={blob.get('ema_updates') if isinstance(blob, dict) else None}, expected={total_steps}); "
                    f"gunakan --out-dir baru atau hapus run lama."
                )

            run_t0 = time.perf_counter()
            m._seed_everything(seed, device)
            model = (
                model_factory(device)
                if model_factory is not None
                else build_full_ifnet_model(pre_p, device=device, trainable=True, unfreeze_coarse=unfreeze_coarse)
            )
            optimizer = build_full_optimizer(
                model,
                lr_flow=float(lr_flow),
                weight_decay=float(weight_decay),
                unfreeze_coarse=unfreeze_coarse,
                coarse_lr_scale=float(coarse_lr_scale),
            )
            min_lr = min(1e-6, min(float(g["initial_lr"]) for g in optimizer.param_groups))
            scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
            dists = (
                dists_factory(device)
                if dists_factory is not None
                else DISTSMetric(pretrained=True, use_bf16_backbone=False).to(device).eval()
            )
            criterion = VFILoss(
                dists,
                lambda_dists=float(lam),
                lap_weight=float(lap_weight),
                lap_levels=int(DEFAULT_LAP_LEVELS),
            )
            ema = ModelEMA(model, decay=float(ema_decay), tau=float(ema_tau))

            start_epoch = 0
            optimizer_steps = 0
            skipped_overflow_steps = 0
            history_rows: List[Dict[str, Any]] = []
            epoch_ckpts: List[str] = []
            if resume and last_ckpt.is_file():
                st = torch.load(last_ckpt, map_location="cpu", weights_only=True)
                if st.get("signature") != signature:
                    raise ValueError(f"Konfigurasi --resume untuk {run_key} berbeda dari {last_ckpt}")
                model.load_state_dict(st["model"])
                optimizer.load_state_dict(st["optimizer"])
                if scaler.is_enabled() and st.get("scaler"):
                    scaler.load_state_dict(st["scaler"])
                if st.get("ema") is not None:
                    ema.load_state_dict(st["ema"])
                start_epoch = int(st.get("epoch", 0))
                optimizer_steps = int(st.get("optimizer_steps", ema.updates))
                skipped_overflow_steps = int(st.get("skipped_overflow_steps", 0))
                history_rows = list(st.get("history", []))
                epoch_ckpts = sorted(str(p) for p in run_dir.glob("ema_ep*_step*.pt"))
                del st
                print(
                    f"[train:{run_key}] resume dari epoch {start_epoch} (opt_steps={optimizer_steps}/{total_steps})",
                    flush=True,
                )

            ds = make_v3_full_dataset(clean_root, train_rows, seed=seed)
            max_batches_cap = max(total_steps * 2, total_steps + steps_per_epoch)
            batches_seen_total = 0

            try:
                epoch = start_epoch
                while optimizer_steps < total_steps:
                    ep_t0 = time.perf_counter()
                    model.train()
                    ds.epoch = epoch
                    gen = torch.Generator().manual_seed(int(seed) + epoch)
                    order = torch.randperm(len(ds), generator=gen).tolist()
                    batch_indices = [order[i : i + int(batch_size)] for i in range(0, len(order), int(batch_size))]
                    loader = DataLoader(
                        ds,
                        batch_sampler=batch_indices,
                        num_workers=int(workers),
                        pin_memory=use_cuda,
                    )

                    ep_loss = ep_charb = ep_lap = ep_dists = 0.0
                    n_batches = 0
                    ep_opt_steps = 0
                    for step_in_ep, batch in enumerate(loader):
                        if optimizer_steps >= total_steps:
                            break
                        if batches_seen_total >= max_batches_cap:
                            raise RuntimeError(
                                f"Terlalu banyak FP16 overflow skip pada {run_key}: "
                                f"optimizer_steps={optimizer_steps}/{total_steps}, skipped={skipped_overflow_steps}"
                            )
                        batches_seen_total += 1
                        a, b, c, t_pts, _tids = batch
                        a = a.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                        b = b.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                        c = c.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                        t_pts = t_pts.to(device=device, dtype=torch.float32, non_blocking=use_cuda)

                        m._set_cosine_lr(optimizer, optimizer_steps, warmup_steps, total_steps, min_lr=min_lr)
                        optimizer.zero_grad(set_to_none=True)

                        b_loss = b_charb = b_lap = b_dists = 0.0
                        bsz = len(a)
                        for st_i in range(0, bsz, micro):
                            sl = slice(st_i, st_i + micro)
                            frac = float(len(a[sl])) / float(bsz)
                            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_cuda):
                                pred = model(a[sl], c[sl], t_pts[sl])
                                loss, parts = criterion(pred, b[sl], spatial_weight=None)
                            if not bool(torch.isfinite(loss)):
                                raise FloatingPointError(
                                    f"Non-finite train loss pada {run_key} ep={epoch + 1} step={step_in_ep + 1}"
                                )
                            scaler.scale(loss * frac).backward()
                            b_loss += float(parts["total"]) * frac
                            b_charb += float(parts["charb"]) * frac
                            b_lap += float(parts["lap"]) * frac
                            b_dists += float(parts["dists"]) * frac

                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            (p for p in model.parameters() if p.requires_grad), 1.0
                        )
                        if not scaler.is_enabled() and not bool(torch.isfinite(grad_norm)):
                            raise FloatingPointError(f"Non-finite gradient pada {run_key} ep={epoch + 1}")
                        old_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()

                        stepped = (not scaler.is_enabled()) or (scaler.get_scale() >= old_scale)
                        if stepped:
                            optimizer_steps += 1
                            ep_opt_steps += 1
                            ema.update(model)
                        else:
                            skipped_overflow_steps += 1

                        ep_loss += b_loss
                        ep_charb += b_charb
                        ep_lap += b_lap
                        ep_dists += b_dists
                        n_batches += 1

                    lrs = sorted({float(g["lr"]) for g in optimizer.param_groups})
                    row_hist = {
                        "epoch": epoch + 1,
                        "step": optimizer_steps,
                        "ep_opt_steps": ep_opt_steps,
                        "n_batches": n_batches,
                        "skipped_overflow_steps": skipped_overflow_steps,
                        "lr_min": lrs[0],
                        "lr_max": lrs[-1],
                        "loss_total": round(ep_loss / max(1, n_batches), 6),
                        "loss_charb": round(ep_charb / max(1, n_batches), 6),
                        "loss_lap": round(ep_lap / max(1, n_batches), 6),
                        "loss_dists": round(ep_dists / max(1, n_batches), 6),
                        "ema_updates": int(ema.updates),
                        "elapsed_sec": round(time.perf_counter() - ep_t0, 2),
                    }
                    history_rows.append(row_hist)
                    m._write_csv_atomic(history_rows, list(row_hist.keys()), hist_csv)
                    epoch += 1

                    # Simpan checkpoint EMA akhir tiap epoch (mis. Ep1 & Ep2) untuk cek konsistensi peringkat
                    ep_ckpt_path = run_dir / f"ema_ep{epoch}_step{optimizer_steps}.pt"
                    ep_export = {
                        "lam_tag": ltag,
                        "lambda_dists": float(lam),
                        "seed": int(seed),
                        "epoch": epoch,
                        "total_steps": total_steps,
                        "optimizer_steps": optimizer_steps,
                        "skipped_overflow_steps": skipped_overflow_steps,
                        "signature": signature,
                        "ema_updates": int(ema.updates),
                        "model": {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                        "history": history_rows,
                    }
                    m._save_torch_atomic(ep_export, ep_ckpt_path)
                    if str(ep_ckpt_path) not in epoch_ckpts:
                        epoch_ckpts.append(str(ep_ckpt_path))

                    state_blob = {
                        "lam_tag": ltag,
                        "lambda_dists": float(lam),
                        "seed": int(seed),
                        "epoch": epoch,
                        "optimizer_steps": optimizer_steps,
                        "skipped_overflow_steps": skipped_overflow_steps,
                        "signature": signature,
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "ema": {
                            "ema": {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                            "updates": int(ema.updates),
                        },
                        "history": history_rows,
                    }
                    m._save_torch_atomic(state_blob, last_ckpt)
                    print(
                        f"[train:{run_key}] ep {epoch} opt_steps={optimizer_steps}/{total_steps} "
                        f"(skip_ovf={skipped_overflow_steps}) loss={row_hist['loss_total']:.5f} "
                        f"(charb={row_hist['loss_charb']:.5f}, lap={row_hist['loss_lap']:.5f}, "
                        f"dists={row_hist['loss_dists']:.5f}) ema={ema.updates} in {row_hist['elapsed_sec']}s",
                        flush=True,
                    )

                if optimizer_steps != total_steps or int(ema.updates) != total_steps:
                    raise RuntimeError(
                        f"Invarian step gagal pada {run_key}: optimizer_steps={optimizer_steps}, "
                        f"ema.updates={ema.updates}, expected={total_steps}"
                    )

                final_export = {
                    "lam_tag": ltag,
                    "lambda_dists": float(lam),
                    "seed": int(seed),
                    "epoch": epoch,
                    "total_steps": total_steps,
                    "optimizer_steps": optimizer_steps,
                    "skipped_overflow_steps": skipped_overflow_steps,
                    "signature": signature,
                    "ema_updates": int(ema.updates),
                    "model": {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                    "history": history_rows,
                }
                m._save_torch_atomic(final_export, final_ckpt)

                full_ep_rows = [r for r in history_rows if int(r.get("n_batches", 0)) >= steps_per_epoch]
                ref_hist = full_ep_rows[-1] if full_ep_rows else (history_rows[-1] if history_rows else {})
                results[run_key] = {
                    "status": "trained",
                    "lam_tag": ltag,
                    "lambda_dists": float(lam),
                    "seed": int(seed),
                    "checkpoint": str(final_ckpt),
                    "epoch_checkpoints": sorted(epoch_ckpts),
                    "total_steps": total_steps,
                    "optimizer_steps": optimizer_steps,
                    "skipped_overflow_steps": skipped_overflow_steps,
                    "ema_updates": int(ema.updates),
                    "last_full_epoch": int(ref_hist.get("epoch", epoch)) if ref_hist else epoch,
                    "last_full_epoch_loss": float(ref_hist.get("loss_total", float("nan"))) if ref_hist else float("nan"),
                    "elapsed_sec": round(time.perf_counter() - run_t0, 2),
                }
            finally:
                del model, optimizer, scaler, dists, criterion, ema
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()

            m._write_json_atomic(
                {
                    "config": {
                        "lambdas": lam_list,
                        "seeds": seed_list,
                        "epochs": int(epochs),
                        "total_steps": int(total_steps),
                        "warmup_steps": int(warmup_steps),
                        "batch_size": int(batch_size),
                        "micro_batch_size": int(micro),
                        "lr_flow": float(lr_flow),
                        "lap_weight": float(lap_weight),
                        "unfreeze_coarse": bool(unfreeze_coarse),
                        "coarse_lr_scale": float(coarse_lr_scale) if unfreeze_coarse else 0.0,
                        "train_manifest_sha256": sha_train,
                        "pretrained_sha256": sha_flow,
                    },
                    "runs": results,
                },
                summary_path,
            )

    return results


# ----------------------------------------------------------------------------- Aturan Eliminasi Screening Terkunci


def evaluate_lambda_screening_rule(
    summary_rows: Sequence[Mapping[str, Any]],
    lambdas: Sequence[float],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    psnr_drop_limit: float = SCREENING_PSNR_DROP_LIMIT,
    lpips_margin: float = SCREENING_LPIPS_MARGIN,
) -> Dict[str, Any]:
    """
    Aturan eliminasi screening terkunci pada `Val v3` (`ALL`, 890 triplet):
      - `guard_psnr = pretrained_whole_psnr - psnr_drop_limit` (~20,30 dB).
      - Safeguard: jika SEMUA kandidat `< guard_psnr`, jangan gugurkan lewat PSNR
        (`all_failed_psnr_guard = True`, catat sebagai temuan) dan eliminasi hanya jika
        `whole_lpips > best_whole_lpips + lpips_margin`.
      - Jika >=1 kandidat lulus `guard_psnr`, gugurkan kandidat dengan `whole_psnr < guard_psnr`
        atau `whole_lpips > best_surviving_lpips + lpips_margin`.
      - `whole_dists` TIDAK dipakai dalam eliminasi (hanya dicatat sebagai in-objective).
    """
    seed_list = [int(s) for s in seeds]
    target_seed_lbl = "mean_across_seeds" if len(seed_list) > 1 else str(seed_list[0])
    by_key = {(str(r["arm"]), str(r["seed"]), str(r["split"])): r for r in summary_rows}

    pre_row = by_key.get(("pretrained", "shared", "ALL"))
    if pre_row is None:
        raise KeyError("Baris baseline ('pretrained', 'shared', 'ALL') tidak ditemukan pada summary_rows.")

    pre_psnr = float(pre_row["whole_psnr_mean"])
    pre_lpips = float(pre_row["whole_lpips_mean"])
    pre_dists = float(pre_row["whole_dists_mean"])
    guard_psnr = pre_psnr - float(psnr_drop_limit)

    cands: List[Dict[str, Any]] = []
    for lam in lambdas:
        ltag = lambda_tag(lam)
        row = by_key.get((ltag, target_seed_lbl, "ALL"))
        if row is None:
            raise KeyError(f"Baris kandidat ({ltag!r}, {target_seed_lbl!r}, 'ALL') tidak ditemukan.")
        wpsnr = float(row["whole_psnr_mean"])
        wlpips = float(row["whole_lpips_mean"])
        wdists = float(row["whole_dists_mean"])
        psnr_pass = bool(math.isfinite(wpsnr) and wpsnr >= guard_psnr)
        cands.append(
            {
                "lam_tag": ltag,
                "lambda_dists": float(lam),
                "whole_psnr": wpsnr,
                "delta_whole_psnr": wpsnr - pre_psnr,
                "whole_ssim": float(row["whole_ssim_mean"]),
                "whole_lpips": wlpips,
                "delta_whole_lpips": wlpips - pre_lpips,
                "char_roi_lpips": float(row["char_roi_lpips_mean"]),
                "bg_roi_lpips": float(row["bg_roi_lpips_mean"]),
                "whole_dists_in_objective": wdists,
                "delta_whole_dists_in_objective": wdists - pre_dists,
                "psnr_pass": psnr_pass,
            }
        )

    all_failed_psnr_guard = all(not c["psnr_pass"] for c in cands)
    if all_failed_psnr_guard:
        pool = cands
        finding = (
            f"ALL_FAILED_PSNR_GUARD: seluruh kandidat turun > {psnr_drop_limit:.2f} dB "
            f"di bawah pretrained ({pre_psnr:.2f} dB); eliminasi hanya memakai Whole LPIPS."
        )
    else:
        pool = [c for c in cands if c["psnr_pass"]]
        finding = "PSNR_GUARD_ACTIVE"

    best_lpips = min(c["whole_lpips"] for c in pool)
    lpips_cutoff = best_lpips + float(lpips_margin)

    surviving: List[str] = []
    eliminated: List[str] = []
    for c in cands:
        reasons: List[str] = []
        if not all_failed_psnr_guard and not c["psnr_pass"]:
            reasons.append(f"whole_psnr<{guard_psnr:.4f}")
        if c["whole_lpips"] > lpips_cutoff:
            reasons.append(f"whole_lpips>{lpips_cutoff:.6f}")
        c["lpips_pass"] = bool(c["whole_lpips"] <= lpips_cutoff)
        c["survives"] = len(reasons) == 0
        c["elimination_reasons"] = reasons
        if c["survives"]:
            surviving.append(c["lam_tag"])
        else:
            eliminated.append(c["lam_tag"])

    ranked = sorted(cands, key=lambda x: (not x["survives"], x["whole_lpips"], -x["whole_psnr"]))
    for rank_idx, item in enumerate(ranked, start=1):
        item["rank"] = rank_idx

    return {
        "seed_scope": target_seed_lbl,
        "pretrained_whole_psnr": pre_psnr,
        "pretrained_whole_lpips": pre_lpips,
        "pretrained_whole_dists_in_objective": pre_dists,
        "psnr_drop_limit": float(psnr_drop_limit),
        "guard_psnr": guard_psnr,
        "lpips_margin": float(lpips_margin),
        "best_reference_lpips": best_lpips,
        "lpips_cutoff": lpips_cutoff,
        "all_failed_psnr_guard": all_failed_psnr_guard,
        "finding": finding,
        "surviving_lambdas": surviving,
        "eliminated_lambdas": eliminated,
        "candidates": ranked,
    }


# ----------------------------------------------------------------------------- Stage 2: eval


def _resolve_full_checkpoint(
    ckpt_root: Path,
    ltag: str,
    seed: int,
    fallback_steps: int,
    runs_map: Mapping[str, Any],
) -> Path:
    """
    Resolve checkpoint final untuk `(ltag, seed)` dengan validasi ketat anggaran step (`fallback_steps`).
    Mencegah `eval` diam-diam memakai checkpoint screening (mis. 2.350 step) saat diminta anggaran berbeda
    (mis. 11.750 step).
    """
    expected_steps = int(fallback_steps)
    run_key = f"{ltag}/seed_{seed}"
    direct = ckpt_root / ltag / f"seed_{seed}" / f"ema_step{expected_steps}.pt"
    rinfo = runs_map.get(run_key)
    if isinstance(rinfo, dict) and rinfo.get("checkpoint"):
        rec_total = int(rinfo.get("total_steps", -1))
        rec_opt = int(rinfo.get("optimizer_steps", rec_total))
        rec_ema = int(rinfo.get("ema_updates", rec_total))
        p = Path(str(rinfo["checkpoint"]))
        if rec_total == expected_steps and rec_opt == expected_steps and rec_ema == expected_steps and p.is_file():
            return p
        if direct.is_file():
            return direct
        if rec_total != expected_steps or rec_opt != expected_steps or rec_ema != expected_steps:
            raise ValueError(
                f"Anggaran step checkpoint tidak cocok untuk {run_key}: eval meminta {expected_steps} step, "
                f"tetapi train_summary.json mencatat total_steps={rec_total}, optimizer_steps={rec_opt}, "
                f"ema_updates={rec_ema} ({p}) dan {direct} tidak ditemukan."
            )
    return direct


def _validate_checkpoint_step_budget(
    ckpt_p: Optional[Path],
    expected_steps: int,
    run_key: str,
    strict_load: bool = True,
) -> None:
    """Validasi metadata `total_steps`, `optimizer_steps`, dan `ema_updates` di dalam berkas checkpoint."""
    import torch

    if ckpt_p is None or not ckpt_p.is_file():
        if strict_load:
            raise FileNotFoundError(f"Checkpoint untuk {run_key} tidak ditemukan: {ckpt_p}")
        return
    try:
        blob = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    except Exception as exc:
        if strict_load:
            raise ValueError(f"Gagal memuat checkpoint {ckpt_p} untuk {run_key}: {exc}") from exc
        return
    if not isinstance(blob, dict):
        if strict_load:
            raise ValueError(f"Format checkpoint tidak valid pada {ckpt_p} untuk {run_key}")
        return
    exp = int(expected_steps)
    got_total = blob.get("total_steps")
    got_opt = blob.get("optimizer_steps")
    got_ema = blob.get("ema_updates")
    has_any = (got_total is not None) or (got_opt is not None) or (got_ema is not None)
    if strict_load and (got_total is None or got_opt is None or got_ema is None):
        raise ValueError(
            f"Metadata anggaran step pada checkpoint {ckpt_p} tidak lengkap untuk {run_key}: "
            f"wajib memuat total_steps, optimizer_steps, dan ema_updates "
            f"(got total_steps={got_total}, optimizer_steps={got_opt}, ema_updates={got_ema})."
        )
    if has_any:
        if (
            got_total is None
            or got_opt is None
            or got_ema is None
            or int(got_total) != exp
            or int(got_opt) != exp
            or int(got_ema) != exp
        ):
            raise ValueError(
                f"Anggaran step di dalam checkpoint {ckpt_p} tidak cocok untuk {run_key}: "
                f"expected={exp}, got total_steps={got_total}, optimizer_steps={got_opt}, ema_updates={got_ema}."
            )


def _discover_epoch_checkpoints(
    ckpt_root: Path,
    ltag: str,
    seed: int,
    runs_map: Mapping[str, Any],
    expected_steps: Optional[int] = None,
) -> List[Tuple[int, Path]]:
    """Temukan checkpoint per-epoch `ema_ep{ep}_step{st}.pt` terurut naik menurut nomor epoch."""
    run_key = f"{ltag}/seed_{seed}"
    rinfo = runs_map.get(run_key)
    paths: List[Path] = []
    if isinstance(rinfo, dict) and isinstance(rinfo.get("epoch_checkpoints"), list):
        rec_total = int(rinfo.get("total_steps", -1))
        if expected_steps is None or rec_total == int(expected_steps):
            for s in rinfo["epoch_checkpoints"]:
                p = Path(str(s))
                if p.is_file():
                    paths.append(p)
    if not paths:
        run_dir = ckpt_root / ltag / f"seed_{seed}"
        if run_dir.is_dir():
            paths = list(run_dir.glob("ema_ep*_step*.pt"))

    parsed: List[Tuple[int, Path]] = []
    seen = set()
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        stem = p.stem  # ema_ep1_step1175
        ep_num = -1
        if stem.startswith("ema_ep") and "_step" in stem:
            try:
                ep_num = int(stem.split("ema_ep", 1)[1].split("_step", 1)[0])
            except ValueError:
                ep_num = -1
        if ep_num > 0:
            parsed.append((ep_num, p))
    parsed.sort(key=lambda x: x[0])
    return parsed


def _try_load_cached_eval(
    cache_csv: Path,
    cache_meta: Path,
    expected_sig: Mapping[str, Any],
    expected_tids: Sequence[str],
) -> Optional[List[Dict[str, Any]]]:
    m = _lib08f()
    if not (cache_csv.is_file() and cache_meta.is_file()):
        return None
    try:
        meta_blob = json.loads(cache_meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if meta_blob.get("signature") != expected_sig:
        return None
    cached = m._read_csv(cache_csv)
    cached_tids = [str(r.get("triplet_id") or "").strip() for r in cached]
    if cached_tids != list(expected_tids):
        return None
    parsed = []
    for r in cached:
        nr = dict(r)
        for k in (*m.EVAL_METRICS, "char_roi_frac", "bg_roi_frac"):
            nr[k] = float(r[k])
        parsed.append(nr)
    return parsed


def run_eval(
    data_root: Path,
    out_dir: Path,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    target_steps: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    unfreeze_coarse: bool = False,
    eval_all_epochs: bool = False,
    val_prep_dir: Optional[Path] = None,
    pretrained_cache_dir: Optional[Path] = None,
    device_arg: str = "auto",
    resume: bool = True,
    skip_sha_check: bool = False,
    pretrained_path: Optional[Path] = None,
    train_manifest_path: Optional[Path] = None,
    val_manifest_path: Optional[Path] = None,
    infer_factory: Optional[Callable[[str, Optional[Path], Any], Tuple[Callable, List[Any]]]] = None,
    dists_factory: Optional[Callable[[Any], Tuple[Callable, List[Any]]]] = None,
    lpips_factory: Optional[Callable[[Any], Tuple[Callable, List[Any]]]] = None,
) -> Dict[str, Any]:
    """
    Evaluasi `pretrained` + seluruh kandidat `(lambda_dists, seed)` pada `Val v3` (`890` triplet),
    menerapkan aturan eliminasi terkunci (`evaluate_lambda_screening_rule`) dengan `DISTS` terpisah
    sebagai metrik *in-objective*.
    """
    import torch
    from scripts.vfi_v2.metrics_and_stats_1080p import DISTSMetric

    m = _lib08f()
    t0 = time.perf_counter()
    data_root = Path(data_root)
    out_dir = assert_not_frozen_full_output(data_root, Path(out_dir))
    ckpt_root, eval_dir, report_name = _run_subdirs(out_dir, unfreeze_coarse=unfreeze_coarse)
    eval_dir.mkdir(parents=True, exist_ok=True)

    prep_dir = Path(val_prep_dir) if val_prep_dir is not None else (data_root / DEFAULT_VAL_PREP_REL)
    pre_cache_dir = (
        Path(pretrained_cache_dir) if pretrained_cache_dir is not None else (data_root / DEFAULT_PRETRAINED_CACHE_REL)
    )

    pre_p = Path(pretrained_path) if pretrained_path else (data_root / DEFAULT_PRETRAINED_REL)
    train_p = Path(train_manifest_path) if train_manifest_path else (data_root / DEFAULT_TRAIN_V3_MANIFEST_REL)
    val_p = Path(val_manifest_path) if val_manifest_path else (data_root / DEFAULT_VAL_V3_MANIFEST_REL)
    sha_flow = m.verify_sha256(pre_p, LOCKED_FLOWNET_SHA256, "pretrained/flownet.pkl", skip=skip_sha_check)
    sha_train = m.verify_sha256(train_p, LOCKED_TRAIN_V3_SHA256, "train_v3_clean_manifest.csv", skip=skip_sha_check)
    sha_val = m.verify_sha256(val_p, LOCKED_VAL_V3_SHA256, "val_v3_clean_manifest.csv", skip=skip_sha_check)

    val_alpha_manifest_p = prep_dir / "val_alpha_manifest.csv"
    if not val_alpha_manifest_p.is_file():
        raise FileNotFoundError(
            f"Cache alpha_B Val tidak ditemukan di {val_alpha_manifest_p}. "
            "Pastikan --val-prep-dir mengarah ke hasil prep_val_alpha yang valid."
        )
    sha_val_alpha = m.sha256_file(val_alpha_manifest_p)
    alpha_rows_by_tid = {str(r["triplet_id"]).strip(): r for r in m._read_csv(val_alpha_manifest_p)}
    val_rows = m._read_csv(val_p)
    val_base = val_p.parent

    enriched_val: List[Dict[str, Any]] = []
    for row in val_rows:
        tid = str(row["triplet_id"]).strip()
        if tid not in alpha_rows_by_tid:
            raise KeyError(f"triplet_id {tid} tidak ditemukan pada val_alpha_manifest.csv")
        arow = alpha_rows_by_tid[tid]
        try:
            t_pts_val = float(arow["t_pts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Kolom t_pts invalid pada val_alpha_manifest.csv untuk {tid}") from exc
        if not (math.isfinite(t_pts_val) and 0.0 < t_pts_val < 1.0):
            raise RuntimeError(f"Nilai t_pts tidak valid ({t_pts_val}) untuk {tid}")

        ab = float(row.get("core_flow_p50_ab") or "nan")
        bc = float(row.get("core_flow_p50_bc") or "nan")
        cf_mean = 0.5 * (ab + bc) if (math.isfinite(ab) and math.isfinite(bc)) else float("nan")
        step_val = int(float(row.get("step") or 2))
        enriched_val.append(
            {
                "triplet_id": tid,
                "clip_id": str(row["clip_id"]).strip(),
                "Series_Group_ID": str(row["Series_Group_ID"]).strip(),
                "stratum": m.classify_val_stratum(cf_mean),
                "step": f"S{step_val}",
                "rel_A": str(row["rel_A"]).strip(),
                "rel_B": str(row["rel_B"]).strip(),
                "rel_C": str(row["rel_C"]).strip(),
                "alpha_B_rel": str(arow["alpha_B_rel"]).strip(),
                "t_pts": t_pts_val,
            }
        )

    expected_tids = [item["triplet_id"] for item in enriched_val]
    expected_tids_sha = hashlib.sha256("\n".join(expected_tids).encode("utf-8")).hexdigest()
    alpha_png_hasher = hashlib.sha256()
    for item in sorted(enriched_val, key=lambda x: x["triplet_id"]):
        ap = m.resolve_safe_relpath(prep_dir, item["alpha_B_rel"])
        alpha_png_hasher.update(item["triplet_id"].encode("utf-8"))
        alpha_png_hasher.update(b"\x00")
        alpha_png_hasher.update(ap.read_bytes())
        alpha_png_hasher.update(b"\x00")
    val_alpha_pngs_sha = alpha_png_hasher.hexdigest()

    # Signature identik dengan `08f` agar reuse cache pretrained 100% terverifikasi ketat
    metrics_cfg_sig = {
        "metrics": list(m.EVAL_METRICS),
        "char_alpha": m.CHAR_ROI_ALPHA_THRESH,
        "char_min_frac": m.CHAR_ROI_MIN_FRAC,
        "bg_alpha": m.BG_ROI_ALPHA_THRESH,
        "bg_min_frac": m.BG_ROI_MIN_FRAC,
        "stratum_p33": m.STRATUM_P33,
        "stratum_p66": m.STRATUM_P66,
    }

    train_rows = m._read_csv(train_p)
    fallback_steps = (
        int(target_steps) if target_steps is not None else (int(epochs) * math.ceil(len(train_rows) / int(batch_size)))
    )
    train_summary_runs: Dict[str, Any] = {}
    ts_path = ckpt_root / "train_summary.json"
    if ts_path.is_file():
        try:
            ts_blob = json.loads(ts_path.read_text(encoding="utf-8"))
            if isinstance(ts_blob, dict) and isinstance(ts_blob.get("runs"), dict):
                train_summary_runs = ts_blob["runs"]
        except (OSError, ValueError):
            train_summary_runs = {}

    lam_list = [float(x) for x in lambdas]
    seed_list = [int(s) for s in seeds]
    lam_tags = [lambda_tag(x) for x in lam_list]

    eval_jobs: List[Tuple[str, str, Optional[Path]]] = [("pretrained", "shared", None)]
    for s in seed_list:
        for ltag in lam_tags:
            ckpt = _resolve_full_checkpoint(ckpt_root, ltag, s, fallback_steps, train_summary_runs)
            _validate_checkpoint_step_budget(
                ckpt,
                expected_steps=fallback_steps,
                run_key=f"{ltag}/seed_{s}",
                strict_load=(infer_factory is None),
            )
            eval_jobs.append((ltag, str(s), ckpt))

    epoch_jobs: List[Tuple[str, str, int, Path]] = []
    if eval_all_epochs:
        for s in seed_list:
            for ltag in lam_tags:
                for ep_num, ep_p in _discover_epoch_checkpoints(
                    ckpt_root, ltag, s, train_summary_runs, expected_steps=fallback_steps
                ):
                    epoch_jobs.append((ltag, str(s), ep_num, ep_p))

    device = m._resolve_device(device_arg)
    dists_fn = None
    dists_objs: List[Any] = []
    lpips_fn = None
    lpips_objs: List[Any] = []

    def _ensure_metrics_models():
        nonlocal dists_fn, dists_objs, lpips_fn, lpips_objs
        if dists_fn is None:
            if dists_factory is not None:
                dists_fn, dists_objs = dists_factory(device)
            else:
                dists_net = DISTSMetric(pretrained=True, use_bf16_backbone=False).to(device).eval()

                def _dists_fn(p_t, g_t) -> float:
                    return float(dists_net.forward_per_sample(p_t, g_t, require_grad=False).mean().item())

                dists_fn, dists_objs = _dists_fn, [dists_net]
        if lpips_fn is None:
            if lpips_factory is not None:
                lpips_fn, lpips_objs = lpips_factory(device)
            else:
                import lpips

                lp_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
                lpips_fn, lpips_objs = lp_net, [lp_net]
        return dists_fn, lpips_fn

    triplet_cols = [
        "arm",
        "seed",
        "triplet_id",
        "clip_id",
        "Series_Group_ID",
        "stratum",
        "step",
        *m.EVAL_METRICS,
        "char_roi_frac",
        "bg_roi_frac",
    ]

    all_triplet_rows: List[Dict[str, Any]] = []
    rows_by_arm_seed: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    pretrained_cache_reused = False
    pretrained_cache_source = "computed"

    def _evaluate_one(
        arm_name: str,
        seed_lbl: str,
        ckpt_p: Optional[Path],
        cache_stem: str,
        allow_external_pretrained_cache: bool = False,
    ) -> Tuple[List[Dict[str, Any]], bool, str]:
        cache_csv = eval_dir / f"{cache_stem}.csv"
        cache_meta = eval_dir / f"{cache_stem}.meta.json"
        if arm_name == "pretrained":
            ckpt_sha = sha_flow
        elif ckpt_p is not None and ckpt_p.is_file():
            ckpt_sha = m.sha256_file(ckpt_p)
        else:
            ckpt_sha = "mock_or_missing"

        eval_sig = {
            "arm": arm_name,
            "seed": seed_lbl,
            "ckpt_sha256": ckpt_sha,
            "val_manifest_sha256": sha_val,
            "val_alpha_manifest_sha256": sha_val_alpha,
            "val_alpha_pngs_sha256": val_alpha_pngs_sha,
            "expected_tids_sha256": expected_tids_sha,
            "metrics_config": metrics_cfg_sig,
        }

        if resume:
            local_hit = _try_load_cached_eval(cache_csv, cache_meta, eval_sig, expected_tids)
            if local_hit is not None:
                print(f"[eval:{arm_name}/seed_{seed_lbl}] skip (--resume lokal cocok, {len(local_hit)} triplet)", flush=True)
                return local_hit, True, "local_eval_cache"

        if allow_external_pretrained_cache and pre_cache_dir.is_dir():
            ext_csv = pre_cache_dir / "per_triplet_pretrained_seed_shared.csv"
            ext_meta = pre_cache_dir / "per_triplet_pretrained_seed_shared.meta.json"
            ext_hit = _try_load_cached_eval(ext_csv, ext_meta, eval_sig, expected_tids)
            if ext_hit is not None:
                m._write_csv_atomic(ext_hit, triplet_cols, cache_csv)
                m._write_json_atomic(
                    {"signature": eval_sig, "n_triplets": len(ext_hit), "reused_from": str(ext_csv)},
                    cache_meta,
                )
                print(
                    f"[eval:{arm_name}/seed_{seed_lbl}] reuse cache pretrained terverifikasi dari {pre_cache_dir}",
                    flush=True,
                )
                return ext_hit, True, str(ext_csv)
            print(
                f"[eval:{arm_name}/seed_{seed_lbl}] cache eksternal di {pre_cache_dir} tidak cocok/tidak ada, hitung ulang...",
                flush=True,
            )

        d_fn, l_fn = _ensure_metrics_models()
        if infer_factory is not None:
            infer_fn, cleanup_objs = infer_factory(arm_name, ckpt_p, device)
        else:
            infer_fn, cleanup_objs = m._default_build_infer_fn(arm_name, ckpt_p, pre_p, device)

        arm_rows: List[Dict[str, Any]] = []
        try:
            for idx, item in enumerate(enriched_val, start=1):
                fa = m._load_rgb_u8(m.resolve_safe_relpath(val_base, item["rel_A"]))
                fb = m._load_rgb_u8(m.resolve_safe_relpath(val_base, item["rel_B"]))
                fc = m._load_rgb_u8(m.resolve_safe_relpath(val_base, item["rel_C"]))
                ab = m._load_alpha_u8(m.resolve_safe_relpath(prep_dir, item["alpha_B_rel"])).astype(np.float32) / 255.0
                pred = infer_fn(fa, fc, float(item["t_pts"]))
                scores = m.score_triplet_metrics(pred, fb, ab, d_fn, l_fn, device)
                arm_rows.append(
                    {
                        "arm": arm_name,
                        "seed": seed_lbl,
                        "triplet_id": item["triplet_id"],
                        "clip_id": item["clip_id"],
                        "Series_Group_ID": item["Series_Group_ID"],
                        "stratum": item["stratum"],
                        "step": item["step"],
                        **scores,
                    }
                )
                if idx % 100 == 0 or idx == len(enriched_val):
                    print(f"[eval:{arm_name}/seed_{seed_lbl}] {idx}/{len(enriched_val)}", flush=True)
        finally:
            for obj in cleanup_objs:
                del obj
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        m._write_csv_atomic(arm_rows, triplet_cols, cache_csv)
        m._write_json_atomic({"signature": eval_sig, "n_triplets": len(arm_rows)}, cache_meta)
        return arm_rows, False, "computed"

    try:
        for arm_name, seed_lbl, ckpt_p in eval_jobs:
            rows_out, reused, src = _evaluate_one(
                arm_name=arm_name,
                seed_lbl=seed_lbl,
                ckpt_p=ckpt_p,
                cache_stem=f"per_triplet_{arm_name}_seed_{seed_lbl}",
                allow_external_pretrained_cache=(arm_name == "pretrained"),
            )
            if arm_name == "pretrained":
                pretrained_cache_reused = reused
                pretrained_cache_source = src
            rows_by_arm_seed[(arm_name, seed_lbl)] = rows_out
            all_triplet_rows.extend(rows_out)

        # Opsional: evaluasi checkpoint per-epoch untuk cek konsistensi peringkat lintas epoch
        epoch_eval_rows: List[Dict[str, Any]] = []
        if eval_all_epochs and epoch_jobs:
            for ltag, seed_lbl, ep_num, ep_p in epoch_jobs:
                ep_arm = f"{ltag}_ep{ep_num}"
                ep_rows, _, _ = _evaluate_one(
                    arm_name=ep_arm,
                    seed_lbl=seed_lbl,
                    ckpt_p=ep_p,
                    cache_stem=f"per_triplet_{ep_arm}_seed_{seed_lbl}",
                    allow_external_pretrained_cache=False,
                )
                epoch_eval_rows.append(
                    {
                        "lam_tag": ltag,
                        "seed": seed_lbl,
                        "epoch": ep_num,
                        "checkpoint": str(ep_p),
                        "whole_psnr_mean": m._nanmean_finite([float(r["whole_psnr"]) for r in ep_rows]),
                        "whole_ssim_mean": m._nanmean_finite([float(r["whole_ssim"]) for r in ep_rows]),
                        "whole_lpips_mean": m._nanmean_finite([float(r["whole_lpips"]) for r in ep_rows]),
                        "char_roi_lpips_mean": m._nanmean_finite([float(r["char_roi_lpips"]) for r in ep_rows]),
                        "whole_dists_mean_in_objective": m._nanmean_finite([float(r["whole_dists"]) for r in ep_rows]),
                    }
                )
    finally:
        for obj in (*dists_objs, *lpips_objs):
            del obj
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    m._write_csv_atomic(all_triplet_rows, triplet_cols, eval_dir / "per_triplet_metrics.csv")

    # Ringkasan per (arm, seed, split) + rata-rata lintas seed bila multi-seed
    def _norm_step(val: Any) -> str:
        s = str(val or "").strip().upper()
        if s.startswith("S"):
            return s
        try:
            return f"S{int(float(s))}"
        except (TypeError, ValueError):
            return s

    def _filter_split(rows: Sequence[Mapping[str, Any]], sp: str) -> List[Mapping[str, Any]]:
        if sp == "ALL":
            return list(rows)
        if sp in ("LM", "MM", "HM"):
            return [r for r in rows if r["stratum"] == sp]
        if sp in ("S1", "S2"):
            return [r for r in rows if _norm_step(r.get("step")) == sp]
        return []

    summary_rows: List[Dict[str, Any]] = []
    all_arms = ["pretrained", *lam_tags]
    for arm_name in all_arms:
        seed_labels = ["shared"] if arm_name == "pretrained" else [str(s) for s in seed_list]
        for s_lbl in seed_labels:
            if (arm_name, s_lbl) not in rows_by_arm_seed:
                continue
            src_rows = rows_by_arm_seed[(arm_name, s_lbl)]
            for sp in EVAL_SPLITS:
                sub = _filter_split(src_rows, sp)
                rec: Dict[str, Any] = {
                    "arm": arm_name,
                    "seed": s_lbl,
                    "split": sp,
                    "n_triplets": len(sub),
                    "n_clusters": len({r["clip_id"] for r in sub}),
                }
                for met in m.EVAL_METRICS:
                    rec[f"{met}_mean"] = m._nanmean_finite([float(r[met]) for r in sub])
                rec["n_char_valid"] = sum(1 for r in sub if math.isfinite(float(r["char_roi_lpips"])))
                rec["n_bg_valid"] = sum(1 for r in sub if math.isfinite(float(r["bg_roi_lpips"])))
                summary_rows.append(rec)

        if arm_name != "pretrained" and len(seed_labels) > 1:
            avg_rows = m.average_rows_across_seeds({sl: rows_by_arm_seed[(arm_name, sl)] for sl in seed_labels})
            for sp in EVAL_SPLITS:
                sub = _filter_split(avg_rows, sp)
                rec = {
                    "arm": arm_name,
                    "seed": "mean_across_seeds",
                    "split": sp,
                    "n_triplets": len(sub),
                    "n_clusters": len({r["clip_id"] for r in sub}),
                }
                for met in m.EVAL_METRICS:
                    rec[f"{met}_mean"] = m._nanmean_finite([float(r[met]) for r in sub])
                rec["n_char_valid"] = sum(1 for r in sub if math.isfinite(float(r["char_roi_lpips"])))
                rec["n_bg_valid"] = sum(1 for r in sub if math.isfinite(float(r["bg_roi_lpips"])))
                summary_rows.append(rec)

    summary_cols = [
        "arm",
        "seed",
        "split",
        "n_triplets",
        "n_clusters",
        *[f"{met}_mean" for met in m.EVAL_METRICS],
        "n_char_valid",
        "n_bg_valid",
    ]
    m._write_csv_atomic(summary_rows, summary_cols, eval_dir / "eval_summary.csv")

    # Paired clip-clustered bootstrap CI: tiap kandidat vs pretrained + antar kandidat
    comparisons: List[Tuple[str, str]] = [(ltag, "pretrained") for ltag in lam_tags]
    for i in range(len(lam_tags)):
        for j in range(i + 1, len(lam_tags)):
            comparisons.append((lam_tags[i], lam_tags[j]))

    paired_rows: List[Dict[str, Any]] = []
    seed_modes: List[Tuple[str, Dict[str, List[Dict[str, Any]]]]] = []
    for s in seed_list:
        s_lbl = str(s)
        dmap: Dict[str, List[Dict[str, Any]]] = {"pretrained": rows_by_arm_seed[("pretrained", "shared")]}
        for ltag in lam_tags:
            dmap[ltag] = rows_by_arm_seed[(ltag, s_lbl)]
        seed_modes.append((s_lbl, dmap))
    if len(seed_list) > 1:
        avg_map: Dict[str, List[Dict[str, Any]]] = {"pretrained": rows_by_arm_seed[("pretrained", "shared")]}
        for ltag in lam_tags:
            avg_map[ltag] = m.average_rows_across_seeds({str(s): rows_by_arm_seed[(ltag, str(s))] for s in seed_list})
        seed_modes.append(("mean_across_seeds", avg_map))

    for mode_idx, (seed_lbl, dmap) in enumerate(seed_modes):
        for c_idx, (arm_a, arm_b) in enumerate(comparisons):
            ra = dmap.get(arm_a)
            rb = dmap.get(arm_b)
            if not ra or not rb:
                continue
            for sp_idx, sp in enumerate(EVAL_SPLITS):
                sa = _filter_split(ra, sp)
                sb = _filter_split(rb, sp)
                if not sa or not sb:
                    continue
                for m_idx, met in enumerate(m.EVAL_METRICS):
                    b_seed = 42 + mode_idx * 10000 + c_idx * 1000 + sp_idx * 100 + m_idx
                    ci = m.compute_clip_clustered_paired_bootstrap(
                        sa, sb, met, n_bootstrap=int(n_bootstrap), seed=b_seed
                    )
                    paired_rows.append(
                        {
                            "seed": seed_lbl,
                            "arm_a": arm_a,
                            "arm_b": arm_b,
                            "comparison": f"{arm_a} - {arm_b}",
                            "split": sp,
                            "metric": met,
                            "B": int(n_bootstrap),
                            **ci,
                        }
                    )

    paired_cols = [
        "seed",
        "arm_a",
        "arm_b",
        "comparison",
        "split",
        "metric",
        "B",
        "n_clusters",
        "n_triplets",
        "mean_diff",
        "ci_lo",
        "ci_hi",
        "significant_95",
    ]
    m._write_csv_atomic(paired_rows, paired_cols, eval_dir / "paired_bootstrap_ci.csv")

    screening = evaluate_lambda_screening_rule(summary_rows, lambdas=lam_list, seeds=seed_list)

    # Ringkasan overflow FP16 per (lam_tag, seed) dari train_summary.json (fallback checkpoint)
    train_overflow_summary: List[Dict[str, Any]] = []
    for arm_name, seed_lbl, ckpt_p in eval_jobs:
        if arm_name == "pretrained":
            continue
        run_key = f"{arm_name}/seed_{seed_lbl}"
        rinfo = train_summary_runs.get(run_key)
        opt_steps: Optional[int] = None
        ema_upd: Optional[int] = None
        skip_ovf: Optional[int] = None
        src = "unavailable"
        if isinstance(rinfo, dict) and "skipped_overflow_steps" in rinfo:
            opt_steps = int(rinfo.get("optimizer_steps", rinfo.get("total_steps", 0)))
            ema_upd = int(rinfo.get("ema_updates", 0))
            skip_ovf = int(rinfo.get("skipped_overflow_steps", 0))
            src = "train_summary.json"
        elif ckpt_p is not None and ckpt_p.is_file():
            try:
                cblob = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                if isinstance(cblob, dict):
                    opt_steps = int(cblob.get("optimizer_steps", cblob.get("total_steps", 0)))
                    ema_upd = int(cblob.get("ema_updates", 0))
                    skip_ovf = int(cblob.get("skipped_overflow_steps", 0))
                    src = ckpt_p.name
                del cblob
            except Exception:
                pass
        train_overflow_summary.append(
            {
                "lam_tag": arm_name,
                "seed": seed_lbl,
                "optimizer_steps": opt_steps,
                "ema_updates": ema_upd,
                "skipped_overflow_steps": skip_ovf,
                "source": src,
            }
        )

    # Ringkasan konsistensi peringkat antar-epoch (bila --eval-all-epochs aktif)
    epoch_rank_consistency: Dict[str, Any] = {}
    if epoch_eval_rows:
        by_seed_ep: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for er in epoch_eval_rows:
            by_seed_ep.setdefault((str(er["seed"]), int(er["epoch"])), []).append(er)
        for s in seed_list:
            s_lbl = str(s)
            eps = sorted(ep for (sl, ep) in by_seed_ep.keys() if sl == s_lbl)
            ranks_by_ep = {}
            for ep in eps:
                ordered = sorted(by_seed_ep[(s_lbl, ep)], key=lambda x: x["whole_lpips_mean"])
                ranks_by_ep[f"ep{ep}"] = [x["lam_tag"] for x in ordered]
            unique_orders = {tuple(v) for v in ranks_by_ep.values()}
            epoch_rank_consistency[f"seed_{s_lbl}"] = {
                "lpips_order_by_epoch": ranks_by_ep,
                "consistent_across_epochs": len(unique_orders) <= 1,
            }

    eval_summary = {
        "script": "08g_train_v3_full",
        "unfreeze_coarse": bool(unfreeze_coarse),
        "lambdas": lam_list,
        "lam_tags": lam_tags,
        "seeds": seed_list,
        "n_train_triplets": len(train_rows),
        "train_manifest_sha256": sha_train,
        "n_val_triplets": len(enriched_val),
        "n_val_unique_clips": len({r["clip_id"] for r in enriched_val}),
        "val_prep_dir": str(prep_dir),
        "pretrained_cache_reused": bool(pretrained_cache_reused),
        "pretrained_cache_source": pretrained_cache_source,
        "screening_rule": screening,
        "train_overflow_summary": train_overflow_summary,
        "epoch_eval_rows": epoch_eval_rows,
        "epoch_rank_consistency": epoch_rank_consistency,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    m._write_json_atomic(eval_summary, eval_dir / "eval_summary.json")
    _write_full_markdown_report(out_dir / report_name, eval_summary, summary_rows)
    return eval_summary


def _write_full_markdown_report(
    report_path: Path,
    eval_summary: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, Any]],
) -> Path:
    m = _lib08f()
    scr = eval_summary["screening_rule"]
    seed_scope = scr["seed_scope"]
    mode_lbl = "Unfrozen Coarse (`block0..4`)" if eval_summary.get("unfreeze_coarse") else "Frozen Coarse (`block2..4`)"
    lines = [
        f"# Laporan Evaluasi Train v3 Penuh ({mode_lbl})",
        "",
        f"- **Dataset Latih:** `{eval_summary['n_train_triplets']}` triplet Full-BG (`SHA256: {eval_summary['train_manifest_sha256'][:12]}...`).",
        f"- **Val v3:** `{eval_summary['n_val_triplets']}` triplet, `{eval_summary['n_val_unique_clips']}` klip unik (`t_pts` dari PTS kontainer, skala tetap `1.0`).",
        f"- **Reuse Cache Pretrained:** `{eval_summary['pretrained_cache_reused']}` (`{eval_summary['pretrained_cache_source']}`).",
        f"- **Status Guard PSNR (`>= {m._fmt(scr['guard_psnr'], 2)} dB`, `pretrained - {scr['psnr_drop_limit']:.2f} dB`):** `{scr['finding']}`",
        f"- **Kandidat Lolos Screening:** `{scr['surviving_lambdas']}` | **Gugur:** `{scr['eliminated_lambdas']}`",
        "",
        f"## 1. Metrik Objektif Utama — Kriteria Seleksi (`ALL`, `{seed_scope}`)",
        "",
        "_Metrik di bawah tidak ikut dioptimasi langsung pada `DISTS`; seleksi hanya memakai `Whole PSNR` (guard) dan `Whole LPIPS`._",
        "",
        "| Model | Whole PSNR ↑ | Δ PSNR | Whole SSIM ↑ | Whole LPIPS ↓ | Δ LPIPS | Char LPIPS ↓ | BG LPIPS ↓ | Lolos Screening | Alasan Eliminasi |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]

    by_key = {(str(r["arm"]), str(r["seed"]), str(r["split"])): r for r in summary_rows}
    pre = by_key.get(("pretrained", "shared", "ALL"))
    if pre is not None:
        lines.append(
            f"| `pretrained` | {m._fmt(pre['whole_psnr_mean'], 2)} | `+0.0000` | {m._fmt(pre['whole_ssim_mean'], 4)} | "
            f"{m._fmt(pre['whole_lpips_mean'], 4)} | `+0.0000` | {m._fmt(pre['char_roi_lpips_mean'], 4)} | "
            f"{m._fmt(pre['bg_roi_lpips_mean'], 4)} | `baseline` | `-` |"
        )
    for c in scr["candidates"]:
        reasons_txt = ", ".join(c["elimination_reasons"]) if c["elimination_reasons"] else "-"
        lines.append(
            f"| `{c['lam_tag']}` (`λ={c['lambda_dists']}`) | {m._fmt(c['whole_psnr'], 2)} | {m._fmt_signed(c['delta_whole_psnr'])} | "
            f"{m._fmt(c['whole_ssim'], 4)} | {m._fmt(c['whole_lpips'], 4)} | {m._fmt_signed(c['delta_whole_lpips'])} | "
            f"{m._fmt(c['char_roi_lpips'], 4)} | {m._fmt(c['bg_roi_lpips'], 4)} | `{c['survives']}` | `{reasons_txt}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Metrik In-Objective (Terpisah — BUKAN Kriteria Seleksi)",
            "",
            "_`Whole DISTS` ikut menjadi bagian dari loss training ketika `λ_dists > 0`, sehingga dilaporkan terpisah dan tidak dipakai untuk eliminasi._",
            "",
            "| Model | Whole DISTS ↓ *(in-objective)* | Δ DISTS vs Pretrained |",
            "|---|---:|---:|",
            f"| `pretrained` | {m._fmt(scr['pretrained_whole_dists_in_objective'], 4)} | `+0.0000` |",
        ]
    )
    for c in scr["candidates"]:
        lines.append(
            f"| `{c['lam_tag']}` (`λ={c['lambda_dists']}`) | "
            f"{m._fmt(c['whole_dists_in_objective'], 4)} | {m._fmt_signed(c['delta_whole_dists_in_objective'])} |"
        )

    ovf_rows = eval_summary.get("train_overflow_summary") or []
    lines.extend(["", "## 3. Diagnostik Stabilitas Training (`skipped_overflow_steps`)", ""])
    if ovf_rows:
        lines.extend(
            [
                "| Kandidat | Seed | Optimizer Steps | EMA Updates | Skipped Overflow Steps | Sumber |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for o in ovf_rows:
            opt_s = o["optimizer_steps"] if o.get("optimizer_steps") is not None else "N/A"
            ema_s = o["ema_updates"] if o.get("ema_updates") is not None else "N/A"
            skp_s = o["skipped_overflow_steps"] if o.get("skipped_overflow_steps") is not None else "N/A"
            lines.append(
                f"| `{o['lam_tag']}` | `{o['seed']}` | `{opt_s}` | `{ema_s}` | `{skp_s}` | `{o.get('source', 'unavailable')}` |"
            )
    else:
        lines.append("_Tidak ada metadata checkpoint training yang ditemukan._")

    ep_rows = eval_summary.get("epoch_eval_rows") or []
    if ep_rows:
        lines.extend(
            [
                "",
                "## 4. Evaluasi Per-Epoch & Konsistensi Peringkat (`--eval-all-epochs`)",
                "",
                "| Kandidat | Seed | Epoch | Whole PSNR ↑ | Whole LPIPS ↓ | Char LPIPS ↓ | Whole DISTS ↓ *(in-objective)* |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for er in ep_rows:
            lines.append(
                f"| `{er['lam_tag']}` | `{er['seed']}` | `{er['epoch']}` | "
                f"{m._fmt(er['whole_psnr_mean'], 2)} | {m._fmt(er['whole_lpips_mean'], 4)} | "
                f"{m._fmt(er['char_roi_lpips_mean'], 4)} | {m._fmt(er['whole_dists_mean_in_objective'], 4)} |"
            )
        cons = eval_summary.get("epoch_rank_consistency") or {}
        if cons:
            lines.append("")
            for sk, info in cons.items():
                lines.append(
                    f"- **{sk}:** konsisten lintas epoch = `{info['consistent_across_epochs']}`, "
                    f"urutan LPIPS = `{info['lpips_order_by_epoch']}`."
                )

    return m._write_text_atomic("\n".join(lines) + "\n", Path(report_path))


# ----------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fine-Tuning Skala Penuh Train v3 (4.697 Triplet Full-BG) & Screening Bobot DISTS (08g)."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
        sp.add_argument("--out-dir", type=Path, default=None)
        sp.add_argument("--lambdas", type=str, default="0.5,0.1,0.0")
        sp.add_argument("--seeds", type=str, default="42")
        sp.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
        sp.add_argument("--target-steps", type=int, default=None)
        sp.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
        sp.add_argument("--unfreeze-coarse", action="store_true", help="Buka block0..1 dengan lr * --coarse-lr-scale")
        sp.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
        sp.add_argument("--resume", action="store_true")
        sp.add_argument("--skip-sha-check", action="store_true")

    sp_tr = sub.add_parser("train", help="Latih kandidat lambda_dists pada Train v3 penuh (4.697 triplet Full-BG)")
    _add_common(sp_tr)
    sp_tr.add_argument("--warmup-steps", type=int, default=None)
    sp_tr.add_argument("--micro-batch-size", type=int, default=DEFAULT_MICRO_BATCH_SIZE)
    sp_tr.add_argument("--lr-flow", type=float, default=DEFAULT_LR_FLOW)
    sp_tr.add_argument("--coarse-lr-scale", type=float, default=DEFAULT_COARSE_LR_SCALE)
    sp_tr.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    sp_tr.add_argument("--lap-weight", type=float, default=DEFAULT_LAP_WEIGHT)
    sp_tr.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    sp_tr.add_argument("--ema-tau", type=float, default=DEFAULT_EMA_TAU)
    sp_tr.add_argument("--workers", type=int, default=0)

    sp_ev = sub.add_parser("eval", help="Evaluasi Val v3 (890 triplet) + aturan eliminasi screening terkunci")
    _add_common(sp_ev)
    sp_ev.add_argument("--val-prep-dir", type=Path, default=None)
    sp_ev.add_argument("--pretrained-cache-dir", type=Path, default=None)
    sp_ev.add_argument("--eval-all-epochs", action="store_true", help="Evaluasi juga checkpoint EMA per-epoch")
    sp_ev.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_B)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir is not None else (Path(args.data_root) / DEFAULT_OUT_DIR_REL)
    lams = parse_lambdas(args.lambdas)
    seeds = parse_seeds(args.seeds)

    if args.cmd == "train":
        run_train(
            data_root=args.data_root,
            out_dir=out_dir,
            lambdas=lams,
            seeds=seeds,
            epochs=args.epochs,
            target_steps=args.target_steps,
            warmup_steps_override=args.warmup_steps,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            lr_flow=args.lr_flow,
            weight_decay=args.weight_decay,
            lap_weight=args.lap_weight,
            ema_decay=args.ema_decay,
            ema_tau=args.ema_tau,
            unfreeze_coarse=args.unfreeze_coarse,
            coarse_lr_scale=args.coarse_lr_scale,
            workers=args.workers,
            device_arg=args.device,
            resume=args.resume,
            skip_sha_check=args.skip_sha_check,
        )
        return 0

    if args.cmd == "eval":
        run_eval(
            data_root=args.data_root,
            out_dir=out_dir,
            lambdas=lams,
            seeds=seeds,
            epochs=args.epochs,
            target_steps=args.target_steps,
            batch_size=args.batch_size,
            n_bootstrap=args.n_bootstrap,
            unfreeze_coarse=args.unfreeze_coarse,
            eval_all_epochs=args.eval_all_epochs,
            val_prep_dir=args.val_prep_dir,
            pretrained_cache_dir=args.pretrained_cache_dir,
            device_arg=args.device,
            resume=args.resume,
            skip_sha_check=args.skip_sha_check,
        )
        return 0

    raise ValueError(f"Subcommand tidak dikenal: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
