"""Paket 26A (WF #26 Rev 2 — Pra-Uji #1): Wrapper multi-skala read-only IFNet_HDv3, runner 5 cabang + D_onesided, & generator manifest retry48 terkunci.

Aturan wajib:
- 0 edit pada berkas produksi/beku eksisting (import read-only dari precheck_v3 & diag_rife_anime_anatomy).
- Lazy import penuh untuk `torch` (`torch_on_import = False`).
- 0 statement `assert` di kode produksi.
- Wrapper read-only RIFE memakai `torch.no_grad()` (bukan `@torch.inference_mode()`).
- CPU-only aman pada `dry_run_mock=True` (0 unduhan, 0 GPU).
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.precheck_v3.data_and_models import (
    DAMAGED_LPIPS_THRESH,
    DEFAULT_DATA_ROOT,
    DEV_CAL_SERIES,
    DEV_HOLD_SERIES,
    FLOW_MISS_D0_CODES,
    FORBIDDEN_EVAL_SERIES,
    RAFT_TEACHER_HW,
    _extract_row_series,
    _mock_estimate_flow_2hw,
    _motion_bucket_from_px,
    _serialize_csv_canonical,
    _sha256_bytes,
    _synthesize_mock_triplet,
    _warp_image_numpy_bilinear,
    _write_text_atomic,
    assert_sterile_dev_rows,
    build_precheck_models,
)

# --------------------------------------------------------------------------- Konstanta Publik Wajib

PLAN_DIGEST_LOCKED: str = "81b0e155e423c74b6545b9b580edfdaf636a510738299f9721a934bb0190054f"

DEFAULT_TRAIN_MANIFEST_REL: Path = Path("05_PATCHES_576_V3_CLEAN/train_v3_clean_manifest.csv")
DEFAULT_PILOT300_MANIFEST_REL: Path = Path("05_PATCHES_V3_NOBG/pilot300_manifest_final.csv")
EXPECTED_PILOT300_COUNT: int = 300

RETRY48_TARGET_N: int = 48
RETRY48_GOOD_CONTROLS_PER_SERIES: int = 2
RETRY48_DIAG_CASES_PER_SERIES: int = 14

SCALE_S10: Tuple[int, ...] = (16, 8, 4, 2, 1)
PAD_S10: int = 128

SCALE_S05: Tuple[int, ...] = (32, 16, 8, 4, 2)
PAD_S05: int = 256

SCALE_C4A: Tuple[int, ...] = (32, 16, 8, 4, 2, 1)
BLOCK_IDX_C4A: Tuple[int, ...] = (0, 1, 2, 3, 4, 4)
PAD_C4A: int = 256

SCALE_C4B: Tuple[int, ...] = (32, 8, 4, 2, 1)
BLOCK_IDX_C4B: Tuple[int, ...] = (0, 1, 2, 3, 4)
PAD_C4B: int = 256

BRANCH_B_NAMES: Tuple[str, ...] = ("s05", "C4a", "C4b")
C4_VARIANT_NAMES: Tuple[str, ...] = ("C4a", "C4b")
ONE_SIDED_D0_CODE: int = 2


# --------------------------------------------------------------------------- 1. Wrapper Multi-Skala Read-Only atas IFNet_HDv3


class MultiScaleIFNetWrapper:
    """Wrapper read-only atas `IFNet_HDv3` (0 parameter baru, `torch.no_grad()`, mendukung jadwal fleksibel s10/s05/C4a/C4b)."""

    def __init__(
        self,
        flownet: Any,
        *,
        scale_list: Sequence[int],
        block_indices: Sequence[int],
        pad_factor: int,
    ) -> None:
        scales = tuple(int(s) for s in scale_list)
        bidxs = tuple(int(b) for b in block_indices)
        pf = int(pad_factor)

        if len(scales) < 5 or len(scales) != len(bidxs):
            raise ValueError(
                f"scale_list (len={len(scales)}) dan block_indices (len={len(bidxs)}) wajib sama panjang dan >= 5."
            )
        if any(s <= 0 for s in scales):
            raise ValueError(f"Semua elemen scale_list wajib > 0: {scales!r}")
        if any(b not in (0, 1, 2, 3, 4) for b in bidxs):
            raise ValueError(f"Semua elemen block_indices wajib di (0,1,2,3,4): {bidxs!r}")
        if bidxs[0] != 0:
            raise ValueError(f"block_indices[0] wajib 0, diterima {bidxs[0]}")
        min_div = 4 * max(scales)
        if pf <= 0 or (pf % min_div) != 0:
            raise ValueError(f"pad_factor ({pf}) wajib > 0 dan habis dibagi 4*max(scale_list)={min_div}.")

        self.flownet = flownet
        if hasattr(self.flownet, "eval"):
            self.flownet.eval()
        self.scale_list = scales
        self.block_indices = bidxs
        self.pad_factor = pf

    def forward_detailed(
        self,
        img0: Any,
        img1: Any,
        timestep: Any = 0.5,
    ) -> Dict[str, Any]:
        import torch
        from scripts.diag_rife_anime_anatomy import _pad_to_factor_tensor, _warp_with_mode

        with torch.no_grad():
            a_pad, orig_h, orig_w = _pad_to_factor_tensor(img0, self.pad_factor, mode="replicate")
            c_pad, _, _ = _pad_to_factor_tensor(img1, self.pad_factor, mode="replicate")
            b, _, ph, pw = a_pad.shape

            if torch.is_tensor(timestep):
                if timestep.ndim == 4 and timestep.shape[-2:] == (orig_h, orig_w):
                    t_pad, _, _ = _pad_to_factor_tensor(
                        timestep.to(device=a_pad.device, dtype=a_pad.dtype), self.pad_factor, mode="replicate"
                    )
                elif timestep.ndim == 4 and timestep.shape[-2:] == (ph, pw):
                    t_pad = timestep.to(device=a_pad.device, dtype=a_pad.dtype)
                else:
                    t_pad = timestep.to(device=a_pad.device, dtype=a_pad.dtype).view(b, 1, 1, 1).expand(b, 1, ph, pw)
            else:
                t_pad = torch.full((b, 1, ph, pw), float(timestep), device=a_pad.device, dtype=a_pad.dtype)
            t_pad = t_pad.clamp(0.0, 1.0)

            f0 = self.flownet.encode(a_pad[:, :3])
            f1 = self.flownet.encode(c_pad[:, :3])
            blocks = (
                self.flownet.block0,
                self.flownet.block1,
                self.flownet.block2,
                self.flownet.block3,
                self.flownet.block4,
            )

            warped_img0 = a_pad
            warped_img1 = c_pad
            flow = None
            mask = None
            feat = None

            for step_idx, (blk_idx, sc) in enumerate(zip(self.block_indices, self.scale_list)):
                if step_idx == 0:
                    inp = torch.cat((a_pad[:, :3], c_pad[:, :3], f0, f1, t_pad), dim=1)
                    flow_d, mask, feat = blocks[blk_idx](inp, None, scale=sc)
                    flow = flow_d
                else:
                    wf0 = _warp_with_mode(f0, flow[:, :2], sample_mode="bilinear")
                    wf1 = _warp_with_mode(f1, flow[:, 2:4], sample_mode="bilinear")
                    inp = torch.cat((warped_img0[:, :3], warped_img1[:, :3], wf0, wf1, t_pad, mask, feat), dim=1)
                    flow_d, mask, feat = blocks[blk_idx](inp, flow, scale=sc)
                    flow = flow + flow_d

                warped_img0 = _warp_with_mode(a_pad, flow[:, :2], sample_mode="bilinear")
                warped_img1 = _warp_with_mode(c_pad, flow[:, 2:4], sample_mode="bilinear")

            mask_prob = torch.sigmoid(mask)
            pred = (warped_img0 * mask_prob + warped_img1 * (1.0 - mask_prob)).clamp(0.0, 1.0)
            return {
                "pred": pred[:, :, :orig_h, :orig_w].float(),
                "w0": warped_img0[:, :, :orig_h, :orig_w].clamp(0.0, 1.0).float(),
                "w1": warped_img1[:, :, :orig_h, :orig_w].clamp(0.0, 1.0).float(),
                "mask": mask_prob[:, :, :orig_h, :orig_w].float(),
                "flow": flow[:, :, :orig_h, :orig_w].float(),
            }


# --------------------------------------------------------------------------- 2. Kontrol Horizontal-Flip & Oracle D_onesided


def run_hflip_rife_s10(
    rife_s10_fn: Callable[..., Dict[str, np.ndarray]],
    img_a: np.ndarray,
    img_c: np.ndarray,
    timestep: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Jalankan RIFE `s10` pada input terbalik horizontal lalu balik kembali ke koordinat asli (untuk kontrol setara `C5`)."""
    a = np.asarray(img_a, dtype=np.float32)
    c = np.asarray(img_c, dtype=np.float32)
    img_a_f = np.ascontiguousarray(a[:, ::-1, :], dtype=np.float32)
    img_c_f = np.ascontiguousarray(c[:, ::-1, :], dtype=np.float32)

    out = rife_s10_fn(img_a_f, img_c_f, float(timestep))
    pred_u = np.ascontiguousarray(np.asarray(out["pred"], dtype=np.float32)[:, ::-1, :], dtype=np.float32)
    w0_u = np.ascontiguousarray(np.asarray(out["w0"], dtype=np.float32)[:, ::-1, :], dtype=np.float32)
    w1_u = np.ascontiguousarray(np.asarray(out["w1"], dtype=np.float32)[:, ::-1, :], dtype=np.float32)
    mask_raw = np.asarray(out["mask"], dtype=np.float32)
    if mask_raw.ndim == 2:
        mask_u = np.ascontiguousarray(mask_raw[:, ::-1], dtype=np.float32)
    elif mask_raw.ndim == 3:
        mask_u = np.ascontiguousarray(mask_raw[:, ::-1, :], dtype=np.float32)
    else:
        raise ValueError(f"Dimensi mask tidak didukung pada run_hflip_rife_s10: {mask_raw.shape}")

    return {
        "pred": pred_u,
        "w0": w0_u,
        "w1": w1_u,
        "mask": mask_u,
    }


def compute_d_onesided_oracle(
    img_a: np.ndarray,
    img_c: np.ndarray,
    base_s10: np.ndarray,
    flow_ba: np.ndarray,
    flow_bc: np.ndarray,
    d0_cat_map: np.ndarray,
    valid_a: np.ndarray,
    valid_c: np.ndarray,
) -> Dict[str, Any]:
    """Oracle diagnostik plafon oklusi satu sisi (`D_onesided`): suntik flow guru hanya pada sisi valid di `one_sided_valid_source`."""
    cat = np.asarray(d0_cat_map)
    va = np.asarray(valid_a, dtype=bool)
    vc = np.asarray(valid_c, dtype=bool)
    base = np.asarray(base_s10, dtype=np.float32)
    h, w, _ = base.shape
    if cat.shape != (h, w) or va.shape != (h, w) or vc.shape != (h, w):
        raise ValueError(
            f"Shape d0/valid tidak cocok dengan base_s10 ({h}, {w}): "
            f"d0={cat.shape}, valid_a={va.shape}, valid_c={vc.shape}"
        )

    one_sided_mask = (cat == int(ONE_SIDED_D0_CODE)).astype(bool)
    only_a_mask = (one_sided_mask & va & (~vc)).astype(bool)
    only_c_mask = (one_sided_mask & vc & (~va)).astype(bool)

    w0_teacher = _warp_image_numpy_bilinear(img_a, flow_ba)
    w1_teacher = _warp_image_numpy_bilinear(img_c, flow_bc)

    pred = base.copy()
    if np.any(only_a_mask):
        pred[only_a_mask] = w0_teacher[only_a_mask]
    if np.any(only_c_mask):
        pred[only_c_mask] = w1_teacher[only_c_mask]

    return {
        "pred": np.clip(pred, 0.0, 1.0).astype(np.float32),
        "one_sided_mask": one_sided_mask,
        "only_a_mask": only_a_mask,
        "only_c_mask": only_c_mask,
        "n_one_sided_px": int(one_sided_mask.sum()),
        "n_only_a_px": int(only_a_mask.sum()),
        "n_only_c_px": int(only_c_mask.sum()),
    }


# --------------------------------------------------------------------------- 3. Builder Model v4 (0 Duplikasi VRAM + Mock CPU)


def _make_mock_multiscale_runner(variant_name: str, attenuate: float, mask_bias: float) -> Callable[..., Dict[str, np.ndarray]]:
    def _run(img_a: np.ndarray, img_c: np.ndarray, timestep: float = 0.5) -> Dict[str, np.ndarray]:
        a = np.asarray(img_a, dtype=np.float32)
        c = np.asarray(img_c, dtype=np.float32)
        tf = float(timestep)
        est_ac = _mock_estimate_flow_2hw(a, c)
        est_ca = _mock_estimate_flow_2hw(c, a)
        flow_t0 = (-tf * est_ac * float(attenuate)).astype(np.float32)
        flow_t1 = (-(1.0 - tf) * est_ca * float(attenuate)).astype(np.float32)
        flow = np.concatenate([flow_t0, flow_t1], axis=0).astype(np.float32)

        w0 = _warp_image_numpy_bilinear(a, flow[:2])
        w1 = _warp_image_numpy_bilinear(c, flow[2:4])
        err_diff = np.mean(np.abs(w0 - w1), axis=-1).astype(np.float32)
        mask = np.clip(0.5 + float(mask_bias) + 0.12 * (0.5 - err_diff), 0.05, 0.95).astype(np.float32)
        pred = np.clip(w0 * mask[:, :, None] + w1 * (1.0 - mask[:, :, None]), 0.0, 1.0).astype(np.float32)
        return {
            "pred": pred,
            "w0": w0,
            "w1": w1,
            "mask": mask,
            "flow": flow,
        }

    _run.__name__ = f"mock_rife_{variant_name}"
    return _run


def _make_real_multiscale_runner(
    flownet: Any,
    device: Any,
    *,
    scale_list: Sequence[int],
    block_indices: Sequence[int],
    pad_factor: int,
) -> Callable[..., Dict[str, np.ndarray]]:
    import torch

    wrapper = MultiScaleIFNetWrapper(
        flownet,
        scale_list=scale_list,
        block_indices=block_indices,
        pad_factor=pad_factor,
    )

    def _run(img_a: np.ndarray, img_c: np.ndarray, timestep: float = 0.5) -> Dict[str, np.ndarray]:
        with torch.no_grad():
            ta = torch.from_numpy(np.asarray(img_a, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
            tc = torch.from_numpy(np.asarray(img_c, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
            out = wrapper.forward_detailed(ta, tc, timestep=float(timestep))
            res = {
                "pred": out["pred"][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32),
                "w0": out["w0"][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32),
                "w1": out["w1"][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32),
                "mask": out["mask"][0, 0].detach().cpu().numpy().astype(np.float32),
                "flow": out["flow"][0].detach().cpu().numpy().astype(np.float32),
            }
            del ta, tc, out
            if getattr(device, "type", "") == "cuda":
                torch.cuda.empty_cache()
            return res

    return _run


def build_precheck_v4_models(
    data_root: Path = DEFAULT_DATA_ROOT,
    device: str = "cpu",
    *,
    dry_run_mock: bool = False,
    raft_hw: Tuple[int, int] = RAFT_TEACHER_HW,
) -> Dict[str, Any]:
    """Bangun bundle model v4 dengan memakai ulang `build_precheck_models` (0 duplikasi VRAM untuk `C4a` & `C4b`)."""
    models = build_precheck_models(
        data_root=data_root,
        device=device,
        dry_run_mock=dry_run_mock,
        raft_hw=raft_hw,
    )
    if dry_run_mock:
        models["rife_c4a_fn"] = _make_mock_multiscale_runner("c4a", attenuate=0.92, mask_bias=0.02)
        models["rife_c4b_fn"] = _make_mock_multiscale_runner("c4b", attenuate=0.84, mask_bias=-0.02)
        return models

    import torch

    refs = models.get("_refs")
    if not refs:
        raise RuntimeError("build_precheck_models tidak mengembalikan _refs flownet untuk membangun C4a/C4b.")
    flownet = refs[0]
    dev = torch.device(str(models.get("device", device)))

    models["rife_c4a_fn"] = _make_real_multiscale_runner(
        flownet,
        dev,
        scale_list=SCALE_C4A,
        block_indices=BLOCK_IDX_C4A,
        pad_factor=PAD_C4A,
    )
    models["rife_c4b_fn"] = _make_real_multiscale_runner(
        flownet,
        dev,
        scale_list=SCALE_C4B,
        block_indices=BLOCK_IDX_C4B,
        pad_factor=PAD_C4B,
    )
    return models


# --------------------------------------------------------------------------- 4. Runner 5 Cabang + D_onesided Per Sampel


def _extract_core_flow_ref(row: Mapping[str, Any]) -> float:
    raw_ab = row.get("core_flow_p50_ab")
    raw_bc = row.get("core_flow_p50_bc")
    if raw_ab is None or raw_bc is None or str(raw_ab).strip() == "" or str(raw_bc).strip() == "":
        return float("nan")
    try:
        ab = float(raw_ab)
        bc = float(raw_bc)
    except (TypeError, ValueError):
        return float("nan")
    if not (math.isfinite(ab) and math.isfinite(bc)):
        return float("nan")
    return float(0.5 * (ab + bc))


def _pack_branch(out_d: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    return {
        "pred": np.asarray(out_d["pred"], dtype=np.float32),
        "w0": np.asarray(out_d["w0"], dtype=np.float32),
        "w1": np.asarray(out_d["w1"], dtype=np.float32),
    }


def compute_frozen_d0_phase1_on_sample(
    sample: Mapping[str, Any],
    models: Mapping[str, Any],
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    dry_run_mock: bool = False,
) -> Dict[str, Any]:
    """Fase 1 (D0 beku untuk `retry48` & dasar `run_multiscale_arms_on_sample`):
    HANYA menjalankan `rife_s10_fn` + 5 pass RAFT + `base_lpips_map` + D0 + `D_onesided`.
    DILARANG memanggil `rife_s05_fn`, `rife_c4a_fn`, `rife_c4b_fn`, atau `run_hflip_rife_s10`.
    """
    assert_sterile_dev_rows([sample], strict_reject_g2=True)

    use_mock = bool(dry_run_mock or models.get("dry_run_mock", False))
    rife_s10_fn = models["rife_s10_fn"]
    raft_flow_fn = models["raft_flow_fn"]
    lpips_spatial_fn = models["lpips_spatial_fn"]
    raft_hw_logged = tuple(int(x) for x in models.get("raft_hw_logged", RAFT_TEACHER_HW))

    if use_mock:
        img_a, gt, img_c, alpha_mask = _synthesize_mock_triplet(sample, size_hw=(64, 64))
        has_alpha = True
        halo_valid_region_mask = np.ones(gt.shape[:2], dtype=bool)
    else:
        from scripts.precheck_v3.data_and_models import _load_real_triplet_and_alpha

        img_a, gt, img_c, alpha_mask, has_alpha, halo_valid_region_mask = _load_real_triplet_and_alpha(
            Path(data_root), sample
        )

    out_s10 = rife_s10_fn(img_a, img_c, 0.5)
    s10_branch = _pack_branch(out_s10)
    base_s10 = s10_branch["pred"]
    base_lpips_map = np.asarray(lpips_spatial_fn(base_s10, gt), dtype=np.float32)
    damaged_mask = (base_lpips_map >= DAMAGED_LPIPS_THRESH).astype(bool)
    clean_mask = (~damaged_mask).astype(bool)

    # Tepat 5 pass RAFT (flow_ac untuk metrik gerak, flow_ba/ab/bc/cb untuk D0 & D_onesided)
    flow_ac = np.asarray(raft_flow_fn(img_a, img_c), dtype=np.float32)
    flow_ba = np.asarray(raft_flow_fn(gt, img_a), dtype=np.float32)
    flow_ab = np.asarray(raft_flow_fn(img_a, gt), dtype=np.float32)
    flow_bc = np.asarray(raft_flow_fn(gt, img_c), dtype=np.float32)
    flow_cb = np.asarray(raft_flow_fn(img_c, gt), dtype=np.float32)

    ac_mag = np.sqrt(np.sum(flow_ac * flow_ac, axis=0)).astype(np.float32)
    motion_mag_px = float(np.percentile(ac_mag, 95)) if ac_mag.size > 0 else 0.0
    motion_bucket = _motion_bucket_from_px(motion_mag_px)

    from scripts.diag_rife_anime_anatomy import (
        compute_grid_b_d0_and_tmap,
        compute_grid_b_photo_errors,
    )

    photo = compute_grid_b_photo_errors(img_a, gt, img_c, flow_ba, flow_bc)
    d0 = compute_grid_b_d0_and_tmap(
        damaged_mask=damaged_mask,
        is_hard_cut_or_held=False,
        flow_ba=flow_ba,
        flow_ab=flow_ab,
        flow_bc=flow_bc,
        flow_cb=flow_cb,
        photo_err_min=photo["photo_err_min"],
        err_ba=photo["err_ba"],
        err_bc=photo["err_bc"],
        in_bounds_a=photo["in_bounds_a"],
        in_bounds_c=photo["in_bounds_c"],
    )
    d0_cat_map = d0["cat_map"].astype(np.uint8)
    valid_a = np.asarray(d0["valid_a"], dtype=bool)
    valid_c = np.asarray(d0["valid_c"], dtype=bool)
    flow_miss_mask = np.isin(d0_cat_map, FLOW_MISS_D0_CODES).astype(bool)

    d_onesided_full = compute_d_onesided_oracle(
        img_a=img_a,
        img_c=img_c,
        base_s10=base_s10,
        flow_ba=flow_ba,
        flow_bc=flow_bc,
        d0_cat_map=d0_cat_map,
        valid_a=valid_a,
        valid_c=valid_c,
    )

    series = _extract_row_series(sample)
    dev_split = str(sample.get("dev_split", "cal32" if series in DEV_CAL_SERIES else "hold24"))

    return {
        "triplet_id": str(sample.get("triplet_id", "")),
        "clip_id": str(sample.get("clip_id", "")),
        "series": series,
        "dev_split": dev_split,
        "core_flow_ref": _extract_core_flow_ref(sample),
        "raft_hw_logged": raft_hw_logged,
        "img_a": img_a,
        "gt": gt,
        "img_c": img_c,
        "alpha_mask": alpha_mask.astype(bool),
        "has_alpha": bool(has_alpha),
        "halo_valid_region_mask": halo_valid_region_mask.astype(bool),
        "s10": s10_branch,
        "base_s10": base_s10,
        "base_lpips_map": base_lpips_map,
        "damaged_mask": damaged_mask,
        "flow_miss_mask": flow_miss_mask,
        "clean_mask": clean_mask,
        "d0_cat_map": d0_cat_map,
        "motion_mag_px": float(motion_mag_px),
        "motion_bucket": motion_bucket,
        "d_onesided": {
            "pred": d_onesided_full["pred"],
            "n_one_sided_px": int(d_onesided_full["n_one_sided_px"]),
            "n_only_a_px": int(d_onesided_full["n_only_a_px"]),
            "n_only_c_px": int(d_onesided_full["n_only_c_px"]),
        },
    }


def save_frozen_d0_artifact(
    phase1_out: Mapping[str, Any],
    out_npz_path: Path,
) -> Dict[str, Any]:
    """Tulis atomik artefak D0/baseline beku `.npz` uncompressed + hitung SHA-256."""
    dest_p = Path(out_npz_path)
    dest_p.parent.mkdir(parents=True, exist_ok=True)

    s10_d = phase1_out["s10"]
    d_one = phase1_out["d_onesided"]
    cf_ref = float(phase1_out.get("core_flow_ref", float("nan")))
    meta = {
        "triplet_id": str(phase1_out["triplet_id"]),
        "clip_id": str(phase1_out["clip_id"]),
        "series": str(phase1_out["series"]),
        "dev_split": str(phase1_out["dev_split"]),
        "core_flow_ref": cf_ref if math.isfinite(cf_ref) else None,
        "raft_hw_logged": [int(x) for x in phase1_out.get("raft_hw_logged", RAFT_TEACHER_HW)],
        "motion_mag_px": float(phase1_out["motion_mag_px"]),
        "motion_bucket": str(phase1_out["motion_bucket"]),
        "n_one_sided_px": int(d_one["n_one_sided_px"]),
        "n_only_a_px": int(d_one["n_only_a_px"]),
        "n_only_c_px": int(d_one["n_only_c_px"]),
    }
    meta_json_str = json.dumps(meta, ensure_ascii=False, sort_keys=True)

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=str(dest_p.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(
                fh,
                base_s10=np.asarray(phase1_out["base_s10"], dtype=np.float32),
                w0_s10=np.asarray(s10_d["w0"], dtype=np.float32),
                w1_s10=np.asarray(s10_d["w1"], dtype=np.float32),
                base_lpips_map=np.asarray(phase1_out["base_lpips_map"], dtype=np.float32),
                damaged_mask=np.asarray(phase1_out["damaged_mask"], dtype=bool),
                flow_miss_mask=np.asarray(phase1_out["flow_miss_mask"], dtype=bool),
                clean_mask=np.asarray(phase1_out["clean_mask"], dtype=bool),
                d0_cat_map=np.asarray(phase1_out["d0_cat_map"], dtype=np.uint8),
                d_onesided_pred=np.asarray(d_one["pred"], dtype=np.float32),
                meta_json=np.asarray(meta_json_str),
            )
        os.replace(str(tmp_p), str(dest_p))
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise

    artifact_sha256 = _sha256_bytes(dest_p.read_bytes())
    return {
        "artifact_path": str(dest_p),
        "artifact_sha256": artifact_sha256,
        "triplet_id": meta["triplet_id"],
        "clip_id": meta["clip_id"],
    }


def load_frozen_d0_artifact(
    npz_path: Path,
    expected_sha256: str,
    expected_triplet_id: str,
    expected_clip_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Muat artefak D0 beku `.npz` dengan verifikasi ketat SHA-256, `triplet_id`, & `clip_id` (fail-closed)."""
    p = Path(npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"Artefak D0 beku tidak ditemukan: {p}")

    actual_sha = _sha256_bytes(p.read_bytes())
    exp_sha = str(expected_sha256).strip().lower()
    if not exp_sha or actual_sha.lower() != exp_sha:
        raise ValueError(
            f"SHA-256 artefak D0 beku tidak cocok untuk {p}: expected={exp_sha!r}, actual={actual_sha!r}"
        )

    with np.load(str(p), allow_pickle=False) as data:
        required_keys = (
            "base_s10",
            "w0_s10",
            "w1_s10",
            "base_lpips_map",
            "damaged_mask",
            "flow_miss_mask",
            "clean_mask",
            "d0_cat_map",
            "d_onesided_pred",
            "meta_json",
        )
        missing = [k for k in required_keys if k not in data.files]
        if missing:
            raise ValueError(f"Artefak D0 beku {p} kehilangan key wajib: {missing}")

        meta = json.loads(str(data["meta_json"].item()))
        tid = str(meta.get("triplet_id", ""))
        cid = str(meta.get("clip_id", ""))
        if tid != str(expected_triplet_id):
            raise ValueError(
                f"triplet_id artefak D0 beku tidak cocok untuk {p}: expected={expected_triplet_id!r}, actual={tid!r}"
            )
        if expected_clip_id is not None and cid != str(expected_clip_id):
            raise ValueError(
                f"clip_id artefak D0 beku tidak cocok untuk {p}: expected={expected_clip_id!r}, actual={cid!r}"
            )

        base_s10 = np.asarray(data["base_s10"], dtype=np.float32)
        w0_s10 = np.asarray(data["w0_s10"], dtype=np.float32)
        w1_s10 = np.asarray(data["w1_s10"], dtype=np.float32)
        base_lpips_map = np.asarray(data["base_lpips_map"], dtype=np.float32)
        damaged_mask = np.asarray(data["damaged_mask"], dtype=bool)
        flow_miss_mask = np.asarray(data["flow_miss_mask"], dtype=bool)
        clean_mask = np.asarray(data["clean_mask"], dtype=bool)
        d0_cat_map = np.asarray(data["d0_cat_map"], dtype=np.uint8)
        d_onesided_pred = np.asarray(data["d_onesided_pred"], dtype=np.float32)

    raw_cf = meta.get("core_flow_ref")
    cf_val = float("nan") if raw_cf is None else float(raw_cf)
    hw_raw = meta.get("raft_hw_logged", list(RAFT_TEACHER_HW))
    raft_hw_logged = (int(hw_raw[0]), int(hw_raw[1]))

    return {
        "triplet_id": tid,
        "clip_id": cid,
        "series": str(meta.get("series", "")),
        "dev_split": str(meta.get("dev_split", "")),
        "core_flow_ref": cf_val,
        "raft_hw_logged": raft_hw_logged,
        "motion_mag_px": float(meta.get("motion_mag_px", 0.0)),
        "motion_bucket": str(meta.get("motion_bucket", "small_<20px")),
        "s10": {"pred": base_s10, "w0": w0_s10, "w1": w1_s10},
        "base_s10": base_s10,
        "w0_s10": w0_s10,
        "w1_s10": w1_s10,
        "base_lpips_map": base_lpips_map,
        "damaged_mask": damaged_mask,
        "flow_miss_mask": flow_miss_mask,
        "clean_mask": clean_mask,
        "d0_cat_map": d0_cat_map,
        "d_onesided": {
            "pred": d_onesided_pred,
            "n_one_sided_px": int(meta.get("n_one_sided_px", 0)),
            "n_only_a_px": int(meta.get("n_only_a_px", 0)),
            "n_only_c_px": int(meta.get("n_only_c_px", 0)),
        },
        "artifact_sha256": actual_sha,
    }


def run_multiscale_arms_from_frozen_d0(
    sample: Mapping[str, Any],
    models: Mapping[str, Any],
    frozen_d0: Mapping[str, Any],
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    dry_run_mock: bool = False,
) -> Dict[str, Any]:
    """Fase 2 (`retry48`): jalankan HANYA 4 pass cabang tambahan (`s05`, `C4a`, `C4b`, `s10_hflip`) memakai D0 beku.
    DILARANG memanggil `raft_flow_fn` atau menghitung ulang D0 / `s10`.
    """
    assert_sterile_dev_rows([sample], strict_reject_g2=True)

    sample_tid = str(sample.get("triplet_id", ""))
    sample_cid = str(sample.get("clip_id", ""))
    frozen_tid = str(frozen_d0.get("triplet_id", ""))
    frozen_cid = str(frozen_d0.get("clip_id", ""))
    if sample_tid != frozen_tid:
        raise ValueError(f"triplet_id sampel ({sample_tid!r}) != frozen_d0 ({frozen_tid!r})")
    if sample_cid != frozen_cid:
        raise ValueError(f"clip_id sampel ({sample_cid!r}) != frozen_d0 ({frozen_cid!r})")

    use_mock = bool(dry_run_mock or models.get("dry_run_mock", False))
    rife_s10_fn = models["rife_s10_fn"]
    rife_s05_fn = models["rife_s05_fn"]
    rife_c4a_fn = models["rife_c4a_fn"]
    rife_c4b_fn = models["rife_c4b_fn"]

    if use_mock:
        img_a, gt, img_c, alpha_mask = _synthesize_mock_triplet(sample, size_hw=(64, 64))
        has_alpha = True
        halo_valid_region_mask = np.ones(gt.shape[:2], dtype=bool)
    else:
        from scripts.precheck_v3.data_and_models import _load_real_triplet_and_alpha

        img_a, gt, img_c, alpha_mask, has_alpha, halo_valid_region_mask = _load_real_triplet_and_alpha(
            Path(data_root), sample
        )

    # Tepat 4 pass cabang tambahan (0 RAFT, 0 recompute s10/D0)
    out_s05 = rife_s05_fn(img_a, img_c, 0.5)
    out_c4a = rife_c4a_fn(img_a, img_c, 0.5)
    out_c4b = rife_c4b_fn(img_a, img_c, 0.5)
    out_flip = run_hflip_rife_s10(rife_s10_fn, img_a, img_c, 0.5)

    base_s10 = np.asarray(frozen_d0["base_s10"], dtype=np.float32)
    if "s10" in frozen_d0 and isinstance(frozen_d0["s10"], Mapping):
        s10_branch = _pack_branch(frozen_d0["s10"])
    else:
        s10_branch = {
            "pred": base_s10,
            "w0": np.asarray(frozen_d0["w0_s10"], dtype=np.float32),
            "w1": np.asarray(frozen_d0["w1_s10"], dtype=np.float32),
        }

    d_one = frozen_d0["d_onesided"]
    series = _extract_row_series(sample)
    dev_split = str(sample.get("dev_split", frozen_d0.get("dev_split", "retry48")))

    return {
        "triplet_id": sample_tid,
        "clip_id": sample_cid,
        "series": series,
        "dev_split": dev_split,
        "core_flow_ref": float(frozen_d0.get("core_flow_ref", _extract_core_flow_ref(sample))),
        "raft_hw_logged": tuple(int(x) for x in frozen_d0.get("raft_hw_logged", models.get("raft_hw_logged", RAFT_TEACHER_HW))),
        "img_a": img_a,
        "gt": gt,
        "img_c": img_c,
        "alpha_mask": alpha_mask.astype(bool),
        "has_alpha": bool(has_alpha),
        "halo_valid_region_mask": halo_valid_region_mask.astype(bool),
        "base_s10": base_s10,
        "base_lpips_map": np.asarray(frozen_d0["base_lpips_map"], dtype=np.float32),
        "damaged_mask": np.asarray(frozen_d0["damaged_mask"], dtype=bool),
        "flow_miss_mask": np.asarray(frozen_d0["flow_miss_mask"], dtype=bool),
        "clean_mask": np.asarray(frozen_d0["clean_mask"], dtype=bool),
        "d0_cat_map": np.asarray(frozen_d0["d0_cat_map"], dtype=np.uint8),
        "motion_mag_px": float(frozen_d0["motion_mag_px"]),
        "motion_bucket": str(frozen_d0["motion_bucket"]),
        "branches": {
            "s10": s10_branch,
            "s05": _pack_branch(out_s05),
            "C4a": _pack_branch(out_c4a),
            "C4b": _pack_branch(out_c4b),
            "s10_hflip": _pack_branch(out_flip),
        },
        "d_onesided": {
            "pred": np.asarray(d_one["pred"], dtype=np.float32),
            "n_one_sided_px": int(d_one["n_one_sided_px"]),
            "n_only_a_px": int(d_one["n_only_a_px"]),
            "n_only_c_px": int(d_one["n_only_c_px"]),
        },
    }


def run_multiscale_arms_on_sample(
    sample: Mapping[str, Any],
    models: Mapping[str, Any],
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    dry_run_mock: bool = False,
) -> Dict[str, Any]:
    """Jalankan tepat 5 pass RIFE (`s10`, `s05`, `C4a`, `C4b`, `s10_hflip`) + 5 pass RAFT + `D_onesided` pada 1 sampel."""
    phase1 = compute_frozen_d0_phase1_on_sample(
        sample=sample,
        models=models,
        data_root=data_root,
        dry_run_mock=dry_run_mock,
    )
    img_a = phase1["img_a"]
    img_c = phase1["img_c"]

    out_s05 = models["rife_s05_fn"](img_a, img_c, 0.5)
    out_c4a = models["rife_c4a_fn"](img_a, img_c, 0.5)
    out_c4b = models["rife_c4b_fn"](img_a, img_c, 0.5)
    out_flip = run_hflip_rife_s10(models["rife_s10_fn"], img_a, img_c, 0.5)

    return {
        "triplet_id": phase1["triplet_id"],
        "clip_id": phase1["clip_id"],
        "series": phase1["series"],
        "dev_split": phase1["dev_split"],
        "core_flow_ref": phase1["core_flow_ref"],
        "raft_hw_logged": phase1["raft_hw_logged"],
        "img_a": img_a,
        "gt": phase1["gt"],
        "img_c": img_c,
        "alpha_mask": phase1["alpha_mask"],
        "has_alpha": phase1["has_alpha"],
        "halo_valid_region_mask": phase1["halo_valid_region_mask"],
        "base_s10": phase1["base_s10"],
        "base_lpips_map": phase1["base_lpips_map"],
        "damaged_mask": phase1["damaged_mask"],
        "flow_miss_mask": phase1["flow_miss_mask"],
        "clean_mask": phase1["clean_mask"],
        "d0_cat_map": phase1["d0_cat_map"],
        "motion_mag_px": phase1["motion_mag_px"],
        "motion_bucket": phase1["motion_bucket"],
        "branches": {
            "s10": phase1["s10"],
            "s05": _pack_branch(out_s05),
            "C4a": _pack_branch(out_c4a),
            "C4b": _pack_branch(out_c4b),
            "s10_hflip": _pack_branch(out_flip),
        },
        "d_onesided": phase1["d_onesided"],
    }


# --------------------------------------------------------------------------- 5. Generator Manifest Terkunci retry48 (48 clip_id unik, anti-bocor)


def _read_csv_utf8_sig(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Berkas CSV tidak ditemukan: {p}")
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = [str(f).lstrip("\ufeff") for f in (reader.fieldnames or [])]
        rows: List[Dict[str, str]] = []
        for raw in reader:
            cleaned = {str(k).lstrip("\ufeff"): ("" if v is None else str(v)) for k, v in raw.items() if k is not None}
            rows.append(cleaned)
    return fieldnames, rows


def _compute_row_cf(row: Mapping[str, Any]) -> float:
    try:
        ab = float(row.get("core_flow_p50_ab") or 0.0)
        bc = float(row.get("core_flow_p50_bc") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if math.isfinite(ab) and math.isfinite(bc):
        return float(0.5 * (ab + bc))
    return 0.0


def build_and_lock_retry48_manifest(
    data_root: Path,
    hold24_rows: Sequence[Mapping[str, Any]],
    out_csv_path: Path,
    *,
    cal32_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    train_manifest_path: Optional[Path] = None,
    pilot300_manifest_path: Optional[Path] = None,
    seed: int = 42,
    expected_pilot300_count: int = EXPECTED_PILOT300_COUNT,
) -> Dict[str, Any]:
    """Bangun dan kunci manifest `retry48` (48 `clip_id` unik, 0 irisan `hold24`/`cal32`/G2/`Val`/`Test`) secara atomik."""
    root_p = Path(data_root)
    train_p = Path(train_manifest_path) if train_manifest_path is not None else (root_p / DEFAULT_TRAIN_MANIFEST_REL)
    pilot_p = Path(pilot300_manifest_path) if pilot300_manifest_path is not None else (root_p / DEFAULT_PILOT300_MANIFEST_REL)

    # Validasi ketat pilot300_manifest_final.csv (fail-closed bila hilang/kosong/bukan expected_pilot300_count)
    _, pilot_rows = _read_csv_utf8_sig(pilot_p)
    pilot_tids = {str(r.get("triplet_id", "")).strip() for r in pilot_rows if str(r.get("triplet_id", "")).strip()}
    if not pilot_tids or len(pilot_tids) != int(expected_pilot300_count):
        raise ValueError(
            f"Jumlah triplet_id unik di {pilot_p} wajib tepat {int(expected_pilot300_count)}, "
            f"ditemukan {len(pilot_tids)}."
        )

    # Baca manifest train dengan utf-8-sig (mengatasi UTF-8 BOM)
    fieldnames, train_rows = _read_csv_utf8_sig(train_p)
    if not train_rows:
        raise ValueError(f"Manifest train kosong: {train_p}")

    # Tolak keras bila ada baris Val/Test di manifest sumber (G2 di train_v3_clean_manifest disaring karena hanya DEV_HOLD_SERIES yang diambil)
    val_test_only = FORBIDDEN_EVAL_SERIES - frozenset({"FATE_GROUP", "GOD_OF_HIGH_SCHOOL", "VIVY"})
    for idx, r in enumerate(train_rows):
        sg_raw = _extract_row_series(r)
        if sg_raw in val_test_only:
            raise ValueError(f"Kebocoran seri Val/Test pada manifest train baris {idx}: {sg_raw!r}")

    hold24_cids = {str(r.get("clip_id", "")).strip() for r in hold24_rows if str(r.get("clip_id", "")).strip()}
    hold24_tids = {str(r.get("triplet_id", "")).strip() for r in hold24_rows if str(r.get("triplet_id", "")).strip()}
    cal32_cids = {str(r.get("clip_id", "")).strip() for r in (cal32_rows or ()) if str(r.get("clip_id", "")).strip()}
    excluded_cids = hold24_cids | cal32_cids

    dev_hold_set = set(DEV_HOLD_SERIES)
    filtered_rows: List[Dict[str, str]] = []
    for r in train_rows:
        sg = _extract_row_series(r)
        if sg not in dev_hold_set:
            continue
        cid = str(r.get("clip_id", "")).strip()
        tid = str(r.get("triplet_id", "")).strip()
        if not cid or not tid:
            continue
        if cid in excluded_cids or tid in hold24_tids:
            continue
        filtered_rows.append(dict(r))

    # Sterilitas penuh atas kandidat terfilter (menolak G2/Val/Test/traversal/showcase)
    assert_sterile_dev_rows(filtered_rows, strict_reject_g2=True)

    # Kelompokkan per seri dengan metrik gerak & has_pilot_alpha identik select_train_diagnosis_manifest
    rng = random.Random(int(seed))
    by_series: Dict[str, List[Dict[str, Any]]] = {sg: [] for sg in sorted(DEV_HOLD_SERIES)}
    for r in filtered_rows:
        sg = _extract_row_series(r)
        item: Dict[str, Any] = dict(r)
        item["_cf"] = _compute_row_cf(r)
        item["has_pilot_alpha"] = str(str(r["triplet_id"]).strip() in pilot_tids)
        by_series[sg].append(item)

    series_names = sorted(DEV_HOLD_SERIES)
    selected: List[Dict[str, Any]] = []
    seen_tids = set()
    seen_cids = set()

    # 1. Pilih RETRY48_GOOD_CONTROLS_PER_SERIES (2) good_control per seri (6 total), round-robin + seen_cids
    n_good_total = RETRY48_GOOD_CONTROLS_PER_SERIES * len(series_names)
    low_pools = {
        sg: sorted(by_series[sg], key=lambda x: (x["_cf"], x["triplet_id"]))
        for sg in series_names
    }
    good_counts = {sg: 0 for sg in series_names}
    s_idx = 0
    while len(selected) < n_good_total:
        progressed = False
        for _ in range(len(series_names)):
            sg = series_names[s_idx % len(series_names)]
            s_idx += 1
            if good_counts[sg] >= RETRY48_GOOD_CONTROLS_PER_SERIES:
                continue
            pool = low_pools[sg]
            while pool and (pool[0]["triplet_id"] in seen_tids or pool[0]["clip_id"] in seen_cids):
                pool.pop(0)
            if pool:
                pick = pool.pop(0)
                pick["diag_role"] = "good_control"
                pick["dev_split"] = "retry48"
                selected.append(pick)
                seen_tids.add(pick["triplet_id"])
                seen_cids.add(pick["clip_id"])
                good_counts[sg] += 1
                progressed = True
                break
        if not progressed:
            break

    # 2. Pilih RETRY48_DIAG_CASES_PER_SERIES (14) diagnosis_case per seri (42 total), round-robin + seen_cids
    main_pools: Dict[str, List[Dict[str, Any]]] = {}
    for sg in series_names:
        rem = [x for x in by_series[sg] if x["triplet_id"] not in seen_tids and x["clip_id"] not in seen_cids]
        rng.shuffle(rem)
        rem.sort(key=lambda x: (x["has_pilot_alpha"] == "True", x["_cf"]), reverse=True)
        main_pools[sg] = rem

    diag_counts = {sg: 0 for sg in series_names}
    s_idx = 0
    while len(selected) < RETRY48_TARGET_N:
        progressed = False
        for _ in range(len(series_names)):
            sg = series_names[s_idx % len(series_names)]
            s_idx += 1
            if diag_counts[sg] >= RETRY48_DIAG_CASES_PER_SERIES:
                continue
            pool = main_pools[sg]
            while pool and (pool[0]["triplet_id"] in seen_tids or pool[0]["clip_id"] in seen_cids):
                pool.pop(0)
            if pool:
                pick = pool.pop(0)
                pick["diag_role"] = "diagnosis_case"
                pick["dev_split"] = "retry48"
                selected.append(pick)
                seen_tids.add(pick["triplet_id"])
                seen_cids.add(pick["clip_id"])
                diag_counts[sg] += 1
                progressed = True
                break
        if not progressed:
            break

    # Hitung ringkasan gerak sebelum membuang _cf
    retry_by_series_cfs: Dict[str, List[float]] = {sg: [] for sg in series_names}
    retry_diag_cfs: List[float] = []
    for item in selected:
        sg = _extract_row_series(item)
        cf_v = float(item["_cf"])
        retry_by_series_cfs[sg].append(cf_v)
        if item.get("diag_role") == "diagnosis_case":
            retry_diag_cfs.append(cf_v)
        item.pop("_cf", None)

    hold_by_series_cfs: Dict[str, List[float]] = {sg: [] for sg in series_names}
    hold_diag_cfs: List[float] = []
    for r in hold24_rows:
        sg = _extract_row_series(r)
        if sg in hold_by_series_cfs:
            cf_v = _compute_row_cf(r)
            hold_by_series_cfs[sg].append(cf_v)
            if str(r.get("diag_role", "diagnosis_case")) == "diagnosis_case":
                hold_diag_cfs.append(cf_v)

    # Validasi pasca-seleksi keras (fail-closed)
    sel_cids = {str(r["clip_id"]).strip() for r in selected}
    sel_tids = {str(r["triplet_id"]).strip() for r in selected}
    if len(selected) != RETRY48_TARGET_N:
        raise ValueError(f"Jumlah baris retry48 wajib tepat {RETRY48_TARGET_N}, ditemukan {len(selected)}.")
    if len(sel_cids) != RETRY48_TARGET_N:
        raise ValueError(f"Jumlah clip_id unik retry48 wajib tepat {RETRY48_TARGET_N}, ditemukan {len(sel_cids)}.")
    if len(sel_tids) != RETRY48_TARGET_N:
        raise ValueError(f"Jumlah triplet_id unik retry48 wajib tepat {RETRY48_TARGET_N}, ditemukan {len(sel_tids)}.")
    if sel_cids & hold24_cids:
        raise ValueError(f"Kebocoran clip_id hold24 di retry48: {sorted(sel_cids & hold24_cids)[:5]}")
    if sel_cids & cal32_cids:
        raise ValueError(f"Kebocoran clip_id cal32 di retry48: {sorted(sel_cids & cal32_cids)[:5]}")

    per_series_counts: Dict[str, Dict[str, int]] = {}
    for sg in series_names:
        sg_rows = [r for r in selected if _extract_row_series(r) == sg]
        n_gc = sum(1 for r in sg_rows if r["diag_role"] == "good_control")
        n_dc = sum(1 for r in sg_rows if r["diag_role"] == "diagnosis_case")
        if len(sg_rows) != (RETRY48_GOOD_CONTROLS_PER_SERIES + RETRY48_DIAG_CASES_PER_SERIES) or (
            n_gc != RETRY48_GOOD_CONTROLS_PER_SERIES or n_dc != RETRY48_DIAG_CASES_PER_SERIES
        ):
            raise ValueError(
                f"Komposisi seri {sg!r} tidak sesuai (wajib 2 good_control + 14 diagnosis_case): "
                f"good_control={n_gc}, diagnosis_case={n_dc}"
            )
        per_series_counts[sg] = {
            "total": len(sg_rows),
            "good_control": n_gc,
            "diagnosis_case": n_dc,
        }

    assert_sterile_dev_rows(selected, strict_reject_g2=True)

    # Tulis CSV atomik dan hitung SHA-256
    out_fieldnames = list(fieldnames)
    for extra_col in ("has_pilot_alpha", "diag_role", "dev_split"):
        if extra_col not in out_fieldnames:
            out_fieldnames.append(extra_col)
    csv_text = _serialize_csv_canonical(selected, out_fieldnames)
    manifest_sha256 = _sha256_bytes(csv_text.encode("utf-8"))
    out_p = _write_text_atomic(csv_text, Path(out_csv_path))

    def _med(vals: Sequence[float]) -> float:
        return float(np.median(np.asarray(vals, dtype=np.float64))) if vals else float("nan")

    n_with_pilot_alpha = sum(1 for r in selected if r.get("has_pilot_alpha") == "True")
    return {
        "manifest_path": str(out_p),
        "manifest_sha256": manifest_sha256,
        "n_rows": len(selected),
        "n_unique_clips": len(sel_cids),
        "pilot_alpha_count": len(pilot_tids),
        "n_with_pilot_alpha": int(n_with_pilot_alpha),
        "per_series_counts": per_series_counts,
        "core_flow_summary": {
            "retry48_by_series_median": {sg: _med(retry_by_series_cfs[sg]) for sg in series_names},
            "hold24_by_series_median": {sg: _med(hold_by_series_cfs[sg]) for sg in series_names},
            "retry48_diag_median": _med(retry_diag_cfs),
            "hold24_diag_median": _med(hold_diag_cfs),
        },
        "rows": selected,
    }


__all__ = [
    "PLAN_DIGEST_LOCKED",
    "DEFAULT_TRAIN_MANIFEST_REL",
    "DEFAULT_PILOT300_MANIFEST_REL",
    "EXPECTED_PILOT300_COUNT",
    "RETRY48_TARGET_N",
    "RETRY48_GOOD_CONTROLS_PER_SERIES",
    "RETRY48_DIAG_CASES_PER_SERIES",
    "SCALE_S10",
    "PAD_S10",
    "SCALE_S05",
    "PAD_S05",
    "SCALE_C4A",
    "BLOCK_IDX_C4A",
    "PAD_C4A",
    "SCALE_C4B",
    "BLOCK_IDX_C4B",
    "PAD_C4B",
    "BRANCH_B_NAMES",
    "C4_VARIANT_NAMES",
    "ONE_SIDED_D0_CODE",
    "MultiScaleIFNetWrapper",
    "run_hflip_rife_s10",
    "compute_d_onesided_oracle",
    "build_precheck_v4_models",
    "compute_frozen_d0_phase1_on_sample",
    "save_frozen_d0_artifact",
    "load_frozen_d0_artifact",
    "run_multiscale_arms_from_frozen_d0",
    "run_multiscale_arms_on_sample",
    "build_and_lock_retry48_manifest",
]
