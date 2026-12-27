"""WF #37 Paket B (#520): Separate RIFE v4.26 wrapper (s=1, pad128) with post-block0 pre-warp injection,
frozen backbone (encode + block0..4), L0/L2/L3/L4 arms, 2x2 L2 composites, pull-back diagnostics,
diagnostic L3 RGB clamp (dilate 16px, internal feather 4px), and zero-selector parity gate.

Lazy-torch module (importing this module does not import torch or lpips) and zero AST asserts.
Backbone model/IFNet_HDv3.py is never modified.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from scripts.anime_v3.wf37_flow import (
    WF37_DEFAULT_TIMESTEP,
    WF37_RIFE_PAD_FACTOR,
    WF37FlowConfig,
    _check_4d,
    _check_finite_tensor,
    _validate_timestep,
    compute_rife_pad,
    crop_from_rife_pad,
    prepare_wf37_raft_init,
)

WF37_SCALE_LIST: Tuple[int, ...] = (16, 8, 4, 2, 1)
WF37_PAD_FACTOR: int = WF37_RIFE_PAD_FACTOR
WF37_PARITY_MAX_ABS_TOL: float = 1e-6
WF37_CLAMP_DILATE_PX: float = 16.0
WF37_CLAMP_FEATHER_PX: float = 4.0
WF37_ALLOWED_ARMS: Tuple[str, ...] = ("L0", "L2", "L3", "L4")
WF37_COMPOSITE_KEYS: Tuple[str, ...] = (
    "flow_init_mask_init",
    "flow_init_mask_final",
    "flow_final_mask_init",
    "flow_final_mask_final",
)


@dataclass(frozen=True)
class WF37RifeConfig:
    """Locked configuration for WF #37 Paket B RIFE v4.26 wrapper."""

    scale_list: Tuple[int, ...] = WF37_SCALE_LIST
    pad_factor: int = WF37_PAD_FACTOR
    timestep: float = WF37_DEFAULT_TIMESTEP
    parity_max_abs_tol: float = WF37_PARITY_MAX_ABS_TOL
    clamp_dilate_px: float = WF37_CLAMP_DILATE_PX
    clamp_feather_px: float = WF37_CLAMP_FEATHER_PX

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["scale_list"] = list(self.scale_list)
        return d


def _validate_scale_list(scale_list: Sequence[int]) -> Tuple[int, int, int, int, int]:
    if len(scale_list) != 5:
        raise ValueError(f"scale_list wajib memiliki tepat 5 elemen, diterima: {list(scale_list)!r}")
    out = []
    for s in scale_list:
        if isinstance(s, bool) or not isinstance(s, int) or s <= 0:
            raise ValueError(f"Semua elemen scale_list wajib int positif non-bool, diterima: {list(scale_list)!r}")
        out.append(int(s))
    return (out[0], out[1], out[2], out[3], out[4])


def _validate_arms(arms: Sequence[str]) -> Tuple[str, ...]:
    if not arms:
        raise ValueError("Daftar arms tidak boleh kosong.")
    seen = []
    for a in arms:
        if not isinstance(a, str) or a not in WF37_ALLOWED_ARMS:
            raise ValueError(
                f"Arm tidak diizinkan (tanpa lengan naif/pasca-block1): {a!r}. "
                f"Hanya diizinkan: {WF37_ALLOWED_ARMS!r}."
            )
        if a not in seen:
            seen.append(a)
    return tuple(seen)


def _canonicalize_device(dev: Any) -> Any:
    import torch

    d = dev if isinstance(dev, torch.device) else torch.device(dev)
    if d.type == "cuda" and d.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return d


def _sync_warplayer_device(target_device: Any) -> None:
    """Sync model.warplayer.device and clear grid cache when canonical device changes."""
    from model import warplayer

    target_canon = _canonicalize_device(target_device)
    current_dev = getattr(warplayer, "device", None)
    current_canon = _canonicalize_device(current_dev) if current_dev is not None else None
    if current_canon != target_canon:
        warplayer.device = target_canon
        warplayer.backwarp_tenGrid.clear()


def configure_wf37_deterministic_fp32() -> Dict[str, Any]:
    """Enforce identical FP32 deterministic settings for L0 and L3 (TF32 off, deterministic=True, benchmark=False)."""
    import torch

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False

    return {
        "dtype": "float32",
        "cudnn_deterministic": bool(getattr(torch.backends.cudnn, "deterministic", False)),
        "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
        "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
        "cuda_matmul_allow_tf32": bool(
            getattr(getattr(torch.backends, "cuda", None), "matmul", None) is not None
            and getattr(torch.backends.cuda.matmul, "allow_tf32", False)
        ),
    }


def load_frozen_rife_v426(
    ckpt_path: Union[str, Path],
    *,
    device: str = "cpu",
) -> Tuple[Any, str]:
    """Load frozen RIFE v4.26 IFNet backbone in strict FP32 eval mode without modifying model/IFNet_HDv3.py."""
    import torch
    from model.IFNet_AnimeV3 import load_backbone_weights_strict
    from model.IFNet_HDv3 import IFNet

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint RIFE v4.26 tidak ditemukan: {p}")

    backbone = IFNet()
    ckpt_sha = load_backbone_weights_strict(backbone, p)
    dev = _canonicalize_device(device)
    backbone = backbone.to(device=dev, dtype=torch.float32).eval()
    for param in backbone.parameters():
        param.requires_grad_(False)
    _sync_warplayer_device(dev)
    return backbone, ckpt_sha


def pad_rife_pair(
    img0_native: Any,
    img1_native: Any,
    *,
    pad_factor: int = WF37_PAD_FACTOR,
) -> Dict[str, Any]:
    """Validate and replicate-pad native [B, 3, H, W] FP32 frames to RIFE pad128 multiple."""
    import torch.nn.functional as F

    b0, _, h0, w0 = _check_4d(img0_native, "img0_native", expected_ch=3)
    b1, _, h1, w1 = _check_4d(img1_native, "img1_native", expected_ch=3)
    if (b0, h0, w0) != (b1, h1, w1):
        raise ValueError(f"Mismatch shape img0_native={tuple(img0_native.shape)} vs img1_native={tuple(img1_native.shape)}")

    pad = compute_rife_pad(h0, w0, pad_factor=pad_factor)
    a = img0_native.float()
    c = img1_native.float()
    if pad[1] > 0 or pad[3] > 0:
        a_pad = F.pad(a, pad, mode="replicate")
        c_pad = F.pad(c, pad, mode="replicate")
    else:
        a_pad = a
        c_pad = c

    return {
        "img0_pad": a_pad,
        "img1_pad": c_pad,
        "pad": pad,
        "orig_hw": (h0, w0),
        "padded_hw": (int(a_pad.shape[2]), int(a_pad.shape[3])),
    }


def run_block0_stage(
    backbone: Any,
    img0_pad: Any,
    img1_pad: Any,
    *,
    t: float = WF37_DEFAULT_TIMESTEP,
    scale_list: Sequence[int] = WF37_SCALE_LIST,
) -> Dict[str, Any]:
    """Run frozen RIFE encode + block0 on padded [B, 3, PH, PW] inputs (pre-warp)."""
    import torch

    tf = _validate_timestep(t)
    scales = _validate_scale_list(scale_list)
    b0, _, ph0, pw0 = _check_4d(img0_pad, "img0_pad", expected_ch=3)
    b1, _, ph1, pw1 = _check_4d(img1_pad, "img1_pad", expected_ch=3)
    if (b0, ph0, pw0) != (b1, ph1, pw1):
        raise ValueError(f"Mismatch shape img0_pad={tuple(img0_pad.shape)} vs img1_pad={tuple(img1_pad.shape)}")

    a = img0_pad.float()
    c = img1_pad.float()
    _sync_warplayer_device(a.device)

    with torch.no_grad():
        timestep_map = (a[:, :1].clone() * 0 + 1) * tf
        f0 = backbone.encode(a)
        f1 = backbone.encode(c)
        flow_b0, mask_b0, feat_b0 = backbone.block0(
            torch.cat((a, c, f0, f1, timestep_map), 1),
            None,
            scale=scales[0],
        )

    bf0, _, hf0, wf0 = _check_4d(f0, "f0", expected_ch=4)
    bf1, _, hf1, wf1 = _check_4d(f1, "f1", expected_ch=4)
    if (bf0, hf0, wf0) != (b0, ph0, pw0) or (bf1, hf1, wf1) != (b0, ph0, pw0):
        raise ValueError(
            f"Mismatch shape f0={tuple(f0.shape)}/f1={tuple(f1.shape)} vs img0_pad={(b0, 3, ph0, pw0)}"
        )
    _check_4d(flow_b0, "flow_b0", expected_ch=4)
    _check_4d(mask_b0, "mask_b0", expected_ch=1)
    _check_4d(feat_b0, "feat_b0", expected_ch=8)
    return {
        "f0": f0,
        "f1": f1,
        "timestep_map": timestep_map,
        "flow_b0": flow_b0,
        "mask_b0": mask_b0,
        "feat_b0": feat_b0,
    }


def run_blocks1_to_4_from_init(
    backbone: Any,
    img0_pad: Any,
    img1_pad: Any,
    f0: Any,
    f1: Any,
    timestep_map: Any,
    flow_init_pad: Any,
    mask_init_pad: Any,
    feat_b0_pad: Any,
    *,
    scale_list: Sequence[int] = WF37_SCALE_LIST,
) -> Dict[str, Any]:
    """Run frozen RIFE block1..4 starting from injected (flow_init_pad, mask_init_pad) and original feat_b0_pad.

    Injection happens strictly AFTER block0 and BEFORE the first image warp.
    """
    import torch
    from model.warplayer import warp

    scales = _validate_scale_list(scale_list)
    b, _, ph, pw = _check_4d(img0_pad, "img0_pad", expected_ch=3)
    for arr, nm, ch in (
        (img1_pad, "img1_pad", 3),
        (f0, "f0", 4),
        (f1, "f1", 4),
        (flow_init_pad, "flow_init_pad", 4),
        (mask_init_pad, "mask_init_pad", 1),
        (feat_b0_pad, "feat_b0_pad", 8),
        (timestep_map, "timestep_map", 1),
    ):
        ba, _, ha, wa = _check_4d(arr, nm, expected_ch=ch)
        if (ba, ha, wa) != (b, ph, pw):
            raise ValueError(f"Mismatch shape {nm}={tuple(arr.shape)} vs img0_pad={(b, 3, ph, pw)}")

    a = img0_pad.float()
    c = img1_pad.float()
    flow = flow_init_pad.float()
    mask = mask_init_pad.float()
    feat = feat_b0_pad.float()
    _sync_warplayer_device(a.device)

    blocks = (backbone.block1, backbone.block2, backbone.block3, backbone.block4)
    flow_list = [flow]
    mask_list = [mask]

    with torch.no_grad():
        warped_img0 = warp(a, flow[:, :2])
        warped_img1 = warp(c, flow[:, 2:4])
        for idx, blk in enumerate(blocks, start=1):
            wf0 = warp(f0, flow[:, :2])
            wf1 = warp(f1, flow[:, 2:4])
            fd, m0, feat = blk(
                torch.cat((warped_img0, warped_img1, wf0, wf1, timestep_map, mask, feat), 1),
                flow,
                scale=scales[idx],
            )
            mask = m0
            flow = flow + fd
            mask_list.append(mask)
            flow_list.append(flow)
            warped_img0 = warp(a, flow[:, :2])
            warped_img1 = warp(c, flow[:, 2:4])

        mask_prob = torch.sigmoid(mask)
        merged_pad = warped_img0 * mask_prob + warped_img1 * (1.0 - mask_prob)

    for idx, fl_item in enumerate(flow_list):
        _check_finite_tensor(fl_item, f"flow_list_pad[{idx}]")
    for idx, mk_item in enumerate(mask_list):
        _check_finite_tensor(mk_item, f"mask_list_pad[{idx}]")
    _check_finite_tensor(flow, "flow_final_pad")
    _check_finite_tensor(mask, "mask_final_pad")
    _check_finite_tensor(merged_pad, "merged_pad")
    return {
        "merged_pad": merged_pad,
        "rgb_pad": merged_pad.clamp(0.0, 1.0),
        "flow_final_pad": flow,
        "mask_final_pad": mask,
        "mask_prob_pad": mask_prob,
        "warped_img0_pad": warped_img0,
        "warped_img1_pad": warped_img1,
        "flow_list_pad": flow_list,
        "mask_list_pad": mask_list,
    }


def synthesize_from_flow_and_mask(
    img0_pad: Any,
    img1_pad: Any,
    flow_pad: Any,
    mask_logit_pad: Any,
    orig_hw: Tuple[int, int],
) -> Dict[str, Any]:
    """Direct warp + sigmoid mask synthesis without block1..4 refinement (used for L4 and 2x2 composites)."""
    import torch
    from model.warplayer import warp

    b, _, ph, pw = _check_4d(img0_pad, "img0_pad", expected_ch=3)
    for arr, nm, ch in (
        (img1_pad, "img1_pad", 3),
        (flow_pad, "flow_pad", 4),
        (mask_logit_pad, "mask_logit_pad", 1),
    ):
        ba, _, ha, wa = _check_4d(arr, nm, expected_ch=ch)
        if (ba, ha, wa) != (b, ph, pw):
            raise ValueError(f"Mismatch shape {nm}={tuple(arr.shape)} vs img0_pad={(b, 3, ph, pw)}")

    a = img0_pad.float()
    c = img1_pad.float()
    fl = flow_pad.float()
    ml = mask_logit_pad.float()
    _sync_warplayer_device(a.device)

    with torch.no_grad():
        w0 = warp(a, fl[:, :2])
        w1 = warp(c, fl[:, 2:4])
        mp = torch.sigmoid(ml)
        merged_pad = w0 * mp + w1 * (1.0 - mp)

    _check_finite_tensor(merged_pad, "merged_pad")
    merged_native = crop_from_rife_pad(merged_pad, orig_hw)
    return {
        "merged_native": merged_native,
        "rgb_native": merged_native.clamp(0.0, 1.0),
        "mask_prob_native": crop_from_rife_pad(mp, orig_hw),
    }


def compute_l2_2x2_composites(
    img0_pad: Any,
    img1_pad: Any,
    flow_init_l2_pad: Any,
    mask_init_l2_pad: Any,
    flow_final_l2_pad: Any,
    mask_final_l2_pad: Any,
    orig_hw: Tuple[int, int],
) -> Dict[str, Any]:
    """Compute 2x2 diagnostic composites for L2: {flow_init, flow_final} x {mask_init, mask_final}."""
    import torch
    from model.warplayer import warp

    b, _, ph, pw = _check_4d(img0_pad, "img0_pad", expected_ch=3)
    for arr, nm, ch in (
        (img1_pad, "img1_pad", 3),
        (flow_init_l2_pad, "flow_init_l2_pad", 4),
        (mask_init_l2_pad, "mask_init_l2_pad", 1),
        (flow_final_l2_pad, "flow_final_l2_pad", 4),
        (mask_final_l2_pad, "mask_final_l2_pad", 1),
    ):
        ba, _, ha, wa = _check_4d(arr, nm, expected_ch=ch)
        if (ba, ha, wa) != (b, ph, pw):
            raise ValueError(f"Mismatch shape {nm}={tuple(arr.shape)} vs img0_pad={(b, 3, ph, pw)}")

    a = img0_pad.float()
    c = img1_pad.float()
    fi = flow_init_l2_pad.float()
    mi = mask_init_l2_pad.float()
    ff = flow_final_l2_pad.float()
    mf = mask_final_l2_pad.float()
    _sync_warplayer_device(a.device)

    with torch.no_grad():
        w0_i = warp(a, fi[:, :2])
        w1_i = warp(c, fi[:, 2:4])
        w0_f = warp(a, ff[:, :2])
        w1_f = warp(c, ff[:, 2:4])
        pi = torch.sigmoid(mi)
        pf = torch.sigmoid(mf)

        c_ii = crop_from_rife_pad(w0_i * pi + w1_i * (1.0 - pi), orig_hw).clamp(0.0, 1.0)
        c_if = crop_from_rife_pad(w0_i * pf + w1_i * (1.0 - pf), orig_hw).clamp(0.0, 1.0)
        c_fi = crop_from_rife_pad(w0_f * pi + w1_f * (1.0 - pi), orig_hw).clamp(0.0, 1.0)
        c_ff = crop_from_rife_pad(w0_f * pf + w1_f * (1.0 - pf), orig_hw).clamp(0.0, 1.0)

    for nm, tens in (
        ("flow_init_mask_init", c_ii),
        ("flow_init_mask_final", c_if),
        ("flow_final_mask_init", c_fi),
        ("flow_final_mask_final", c_ff),
    ):
        _check_finite_tensor(tens, nm)

    return {
        "flow_init_mask_init": c_ii,
        "flow_init_mask_final": c_if,
        "flow_final_mask_init": c_fi,
        "flow_final_mask_final": c_ff,
    }


def compute_pullback_diagnostics(
    flow_init_native: Any,
    flow_final_native: Any,
    flow_l0_final_native: Any,
    region_mask_native: Any,
) -> Dict[str, Any]:
    """Compute flow pull-back diagnostics over `region_mask_native` [B, 1, H, W] bool.

    Measures:
    - shift_from_init: ||F_final - F_init||
    - dist_final_to_l0: ||F_final - F_L0|| vs dist_init_to_l0: ||F_init - F_L0||
    - pulled_toward_l0_frac: fraction of region pixels where ||F_final - F_L0|| < ||F_init - F_L0||
    - pullback_proj_mean: mean signed projection of (F_final - F_init) along (F_L0 - F_init) / ||F_L0 - F_init||^2
      over pixels with ||F_L0 - F_init|| >= 1e-3 (NA if empty).
    """
    import torch

    b, _, h, w = _check_4d(flow_init_native, "flow_init_native", expected_ch=4)
    for arr, nm, ch in (
        (flow_final_native, "flow_final_native", 4),
        (flow_l0_final_native, "flow_l0_final_native", 4),
        (region_mask_native, "region_mask_native", 1),
    ):
        ba, _, ha, wa = _check_4d(arr, nm, expected_ch=ch)
        if (ba, ha, wa) != (b, h, w):
            raise ValueError(f"Mismatch shape {nm}={tuple(arr.shape)} vs flow_init_native={(b, 4, h, w)}")

    fi = flow_init_native.float()
    ff = flow_final_native.float()
    fl0 = flow_l0_final_native.float()
    mask = region_mask_native.bool()
    denom = int(mask.sum().item())

    if denom == 0:
        return {
            "denom": 0,
            "shift_l2_mean_px": None,
            "shift_max_dir_mean_px": None,
            "dist_init_to_l0_mean_px": None,
            "dist_final_to_l0_mean_px": None,
            "delta_dist_to_l0_mean_px": None,
            "pulled_toward_l0_frac": None,
            "pullback_proj_denom": 0,
            "pullback_proj_mean": None,
        }

    diff_fi_ff = ff - fi
    shift_l2 = torch.linalg.norm(diff_fi_ff, dim=1, keepdim=True)
    shift_t0 = torch.linalg.norm(diff_fi_ff[:, 0:2], dim=1, keepdim=True)
    shift_t1 = torch.linalg.norm(diff_fi_ff[:, 2:4], dim=1, keepdim=True)
    shift_max_dir = torch.maximum(shift_t0, shift_t1)

    vec_to_l0 = fl0 - fi
    dist_init_l0 = torch.linalg.norm(vec_to_l0, dim=1, keepdim=True)
    dist_final_l0 = torch.linalg.norm(ff - fl0, dim=1, keepdim=True)
    delta_dist = dist_init_l0 - dist_final_l0
    pulled = dist_final_l0 < dist_init_l0

    proj_mask = mask & (dist_init_l0 >= 1e-3)
    proj_denom = int(proj_mask.sum().item())
    if proj_denom > 0:
        dot = (diff_fi_ff * vec_to_l0).sum(dim=1, keepdim=True)
        denom_sq = (vec_to_l0 * vec_to_l0).sum(dim=1, keepdim=True).clamp(min=1e-12)
        proj = dot / denom_sq
        pullback_proj_mean: Optional[float] = float(proj[proj_mask].mean().item())
    else:
        pullback_proj_mean = None

    return {
        "denom": denom,
        "shift_l2_mean_px": float(shift_l2[mask].mean().item()),
        "shift_max_dir_mean_px": float(shift_max_dir[mask].mean().item()),
        "dist_init_to_l0_mean_px": float(dist_init_l0[mask].mean().item()),
        "dist_final_to_l0_mean_px": float(dist_final_l0[mask].mean().item()),
        "delta_dist_to_l0_mean_px": float(delta_dist[mask].mean().item()),
        "pulled_toward_l0_frac": float(pulled[mask].float().mean().item()),
        "pullback_proj_denom": proj_denom,
        "pullback_proj_mean": pullback_proj_mean,
    }


def compute_selector_distance_px(selector_native: Any) -> Any:
    """Compute exact native-resolution Euclidean distance [B, 1, H, W] (float32) from active selector pixels.

    Pixels inside the active selector have distance 0.0.
    If a batch item has no active selector pixels, its entire distance map is +inf.
    """
    import numpy as np
    import torch
    from scipy.ndimage import distance_transform_edt

    b, _, h, w = _check_4d(selector_native, "selector_native", expected_ch=1)
    sel_np = selector_native.detach().bool().cpu().numpy()
    dist_np = np.empty((b, 1, h, w), dtype=np.float32)
    for bi in range(b):
        m = sel_np[bi, 0]
        if not bool(m.any()):
            dist_np[bi, 0].fill(np.inf)
        else:
            dist_np[bi, 0] = distance_transform_edt(~m).astype(np.float32)
    return torch.from_numpy(dist_np).to(device=selector_native.device, dtype=torch.float32)


def apply_l3_diagnostic_clamp(
    rgb_l3_native: Any,
    rgb_l0_native: Any,
    selector_native: Any,
    *,
    dilate_px: float = WF37_CLAMP_DILATE_PX,
    feather_px: float = WF37_CLAMP_FEATHER_PX,
) -> Dict[str, Any]:
    """Diagnostic-only RGB clamp for L3 after block4: returns to exact L0 outside `dilate_px` (16px)
    with linear internal feather `feather_px` (4px, i.e. 12-16px from active selector boundary).

    Never used to pass L3 screening gates; strictly diagnostic.
    """
    import torch

    if isinstance(dilate_px, bool) or not math.isfinite(float(dilate_px)) or float(dilate_px) <= 0.0:
        raise ValueError(f"dilate_px wajib finite > 0, diterima: {dilate_px!r}")
    if isinstance(feather_px, bool) or not math.isfinite(float(feather_px)) or float(feather_px) < 0.0:
        raise ValueError(f"feather_px wajib finite >= 0, diterima: {feather_px!r}")
    d_max = float(dilate_px)
    f_w = float(feather_px)
    if f_w > d_max:
        raise ValueError(f"feather_px ({f_w}) tidak boleh melebihi dilate_px ({d_max}).")

    b, _, h, w = _check_4d(rgb_l3_native, "rgb_l3_native", expected_ch=3)
    b0, _, h0, w0 = _check_4d(rgb_l0_native, "rgb_l0_native", expected_ch=3)
    bs, _, hs, ws = _check_4d(selector_native, "selector_native", expected_ch=1)
    if (b, h, w) != (b0, h0, w0) or (b, h, w) != (bs, hs, ws):
        raise ValueError("Mismatch shape antara rgb_l3_native, rgb_l0_native, dan selector_native.")

    l3 = rgb_l3_native.float()
    l0 = rgb_l0_native.float()
    dist_px = compute_selector_distance_px(selector_native)
    inner_px = d_max - f_w

    outside_mask = dist_px >= d_max
    if f_w > 0.0:
        finite_dist = torch.where(outside_mask, torch.full_like(dist_px, d_max), dist_px)
        alpha = ((d_max - finite_dist) / f_w).clamp(0.0, 1.0)
        alpha = torch.where(outside_mask, torch.zeros_like(alpha), alpha)
        feather_band_mask = (dist_px > inner_px) & (dist_px < d_max)
    else:
        alpha = (~outside_mask).float()
        feather_band_mask = torch.zeros_like(outside_mask)

    blended = alpha * l3 + (1.0 - alpha) * l0
    rgb_clamp = torch.where(outside_mask, l0, blended)
    _check_finite_tensor(rgb_clamp, "rgb_l3_clamp")

    return {
        "rgb_clamp": rgb_clamp,
        "weight_map": alpha,
        "dist_px": dist_px,
        "outside_mask": outside_mask,
        "feather_band_mask": feather_band_mask,
        "dilate_px": d_max,
        "feather_px": f_w,
        "inner_px": inner_px,
    }


def verify_zero_selector_parity(
    backbone: Any,
    img0_native: Any,
    img1_native: Any,
    *,
    t: float = WF37_DEFAULT_TIMESTEP,
    scale_list: Sequence[int] = WF37_SCALE_LIST,
    pad_factor: int = WF37_PAD_FACTOR,
    tol: float = WF37_PARITY_MAX_ABS_TOL,
    raise_on_fail: bool = True,
) -> Dict[str, Any]:
    """Verify zero-selector wrapper parity against direct RIFE L0 forward WITHOUT any bypass.

    Uses a non-zero dummy RAFT flow/mask gated through `torch.where(zero_selector, ...)` and executes
    the full post-block0 -> block1..4 wrapper path, comparing directly against `backbone(...)`.
    """
    import torch

    if isinstance(tol, bool) or not math.isfinite(float(tol)) or float(tol) < 0.0:
        raise ValueError(f"tol wajib finite >= 0, diterima: {tol!r}")
    tf = _validate_timestep(t)
    scales = _validate_scale_list(scale_list)

    padded = pad_rife_pair(img0_native, img1_native, pad_factor=pad_factor)
    a_pad = padded["img0_pad"]
    c_pad = padded["img1_pad"]
    orig_hw = padded["orig_hw"]
    padded_hw = padded["padded_hw"]
    _sync_warplayer_device(a_pad.device)

    def _all_finite_tensors(obj: Any) -> bool:
        if torch.is_tensor(obj):
            return bool(torch.isfinite(obj).all().item())
        if isinstance(obj, (list, tuple)) and len(obj) > 0:
            return all(torch.is_tensor(item) and bool(torch.isfinite(item).all().item()) for item in obj)
        return False

    def _return_nonfinite(detail: str) -> Dict[str, Any]:
        res = {
            "passed": False,
            "status": "TECHNICAL_INVALID",
            "reason": "nonfinite_output",
            "detail": detail,
            "max_abs": None,
            "mean_abs": None,
            "tol": float(tol),
            "device": str(a_pad.device),
            "orig_hw": list(orig_hw),
            "padded_hw": list(padded_hw),
        }
        if raise_on_fail:
            raise RuntimeError(f"Paritas wrapper selektor nol GAGAL (TECHNICAL_INVALID): {detail}: {res}")
        return res

    with torch.no_grad():
        ref_flow_list, ref_mask, ref_merged = backbone(
            torch.cat((a_pad, c_pad), dim=1),
            timestep=tf,
            scale_list=list(scales),
        )
        if not _all_finite_tensors(ref_flow_list):
            return _return_nonfinite("ref_flow_list non-finite atau hilang")
        if not _all_finite_tensors(ref_mask):
            return _return_nonfinite("ref_mask non-finite atau hilang")
        if (not isinstance(ref_merged, (list, tuple))) or len(ref_merged) < 5 or not _all_finite_tensors(ref_merged[4]):
            return _return_nonfinite("ref_merged[4] non-finite atau hilang")
        ref_native = crop_from_rife_pad(ref_merged[4], orig_hw)

        # Wrapper path with explicit zero selector and non-zero dummy candidate (no bypass!)
        try:
            b0_out = run_block0_stage(backbone, a_pad, c_pad, t=tf, scale_list=scales)
            zero_sel = torch.zeros_like(b0_out["mask_b0"], dtype=torch.bool)
            dummy_flow = torch.full_like(b0_out["flow_b0"], 12.5)
            dummy_mask = torch.full_like(b0_out["mask_b0"], 3.0)
            flow_inj = torch.where(zero_sel, dummy_flow, b0_out["flow_b0"])
            mask_inj = torch.where(zero_sel, dummy_mask, b0_out["mask_b0"])
            wrap_out = run_blocks1_to_4_from_init(
                backbone,
                a_pad,
                c_pad,
                b0_out["f0"],
                b0_out["f1"],
                b0_out["timestep_map"],
                flow_inj,
                mask_inj,
                b0_out["feat_b0"],
                scale_list=scales,
            )
            wrap_native = crop_from_rife_pad(wrap_out["merged_pad"], orig_hw)
        except ValueError as exc:
            if "non-finite" in str(exc).lower():
                return _return_nonfinite(f"wrapper_nonfinite: {exc}")
            raise

    ref_finite = bool(torch.isfinite(ref_native).all().item())
    wrap_finite = (
        bool(torch.isfinite(wrap_native).all().item())
        and _all_finite_tensors(wrap_out["flow_list_pad"])
        and _all_finite_tensors(wrap_out["mask_list_pad"])
    )
    if not (ref_finite and wrap_finite):
        return _return_nonfinite("ref_native atau wrap_native non-finite")

    diff = (ref_native - wrap_native).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    if not (math.isfinite(max_abs) and math.isfinite(mean_abs)):
        return _return_nonfinite("diff max_abs/mean_abs non-finite")
    passed = max_abs <= float(tol)
    result = {
        "passed": passed,
        "status": "VALID" if passed else "TECHNICAL_INVALID",
        "reason": "ok" if passed else "max_abs_exceeded",
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "tol": float(tol),
        "device": str(a_pad.device),
        "orig_hw": list(orig_hw),
        "padded_hw": list(padded_hw),
    }
    if raise_on_fail and not passed:
        raise RuntimeError(
            f"Paritas wrapper selektor nol GAGAL (TECHNICAL_INVALID): max_abs={max_abs:.3e} > tol={float(tol):.3e}"
        )
    return result


def run_wf37_pair(
    backbone: Any,
    img0_native: Any,
    img1_native: Any,
    *,
    raft_model: Optional[Any] = None,
    f_01_native: Optional[Any] = None,
    f_10_native: Optional[Any] = None,
    arms: Sequence[str] = WF37_ALLOWED_ARMS,
    t: float = WF37_DEFAULT_TIMESTEP,
    flow_config: Optional[WF37FlowConfig] = None,
    scale_list: Sequence[int] = WF37_SCALE_LIST,
    pad_factor: int = WF37_PAD_FACTOR,
    include_l3_clamp: bool = True,
    include_l2_composites: bool = True,
    include_pullback: bool = True,
    clamp_dilate_px: float = WF37_CLAMP_DILATE_PX,
    clamp_feather_px: float = WF37_CLAMP_FEATHER_PX,
) -> Dict[str, Any]:
    """End-to-end WF #37 Paket B entrypoint for Xeren (#521).

    Executes encode + block0 once per pair, invokes Paket A `prepare_wf37_raft_init()` once if any
    of L2/L3/L4 is requested, and produces native-resolution RGB/flow/mask outputs for the requested
    arms plus optional 2x2 L2 composites, pull-back diagnostics, and diagnostic L3 RGB clamp.
    """
    req_arms = _validate_arms(arms)
    tf = _validate_timestep(t)
    scales = _validate_scale_list(scale_list)
    cfg = flow_config if flow_config is not None else WF37FlowConfig(rife_pad_factor=int(pad_factor))
    if int(cfg.rife_pad_factor) != int(pad_factor):
        raise ValueError(
            f"Mismatch pad_factor ({pad_factor}) vs flow_config.rife_pad_factor ({cfg.rife_pad_factor})."
        )

    padded = pad_rife_pair(img0_native, img1_native, pad_factor=pad_factor)
    a_pad = padded["img0_pad"]
    c_pad = padded["img1_pad"]
    orig_hw = padded["orig_hw"]
    padded_hw = padded["padded_hw"]

    b0_out = run_block0_stage(backbone, a_pad, c_pad, t=tf, scale_list=scales)
    needs_raft = any(a in req_arms for a in ("L2", "L3", "L4"))
    raft_init: Optional[Dict[str, Any]] = None
    if needs_raft:
        raft_init = prepare_wf37_raft_init(
            img0_native,
            img1_native,
            b0_out["flow_b0"],
            b0_out["mask_b0"],
            f_01_native=f_01_native,
            f_10_native=f_10_native,
            raft_model=raft_model,
            t=tf,
            config=cfg,
        )

    arm_outputs: Dict[str, Dict[str, Any]] = {}
    raw_pad_outputs: Dict[str, Dict[str, Any]] = {}

    if "L0" in req_arms:
        out_l0 = run_blocks1_to_4_from_init(
            backbone,
            a_pad,
            c_pad,
            b0_out["f0"],
            b0_out["f1"],
            b0_out["timestep_map"],
            b0_out["flow_b0"],
            b0_out["mask_b0"],
            b0_out["feat_b0"],
            scale_list=scales,
        )
        raw_pad_outputs["L0"] = out_l0
        arm_outputs["L0"] = {
            "rgb": crop_from_rife_pad(out_l0["rgb_pad"], orig_hw),
            "merged_raw": crop_from_rife_pad(out_l0["merged_pad"], orig_hw),
            "flow_final": crop_from_rife_pad(out_l0["flow_final_pad"], orig_hw),
            "mask_final": crop_from_rife_pad(out_l0["mask_final_pad"], orig_hw),
        }

    if "L2" in req_arms and raft_init is not None:
        out_l2 = run_blocks1_to_4_from_init(
            backbone,
            a_pad,
            c_pad,
            b0_out["f0"],
            b0_out["f1"],
            b0_out["timestep_map"],
            raft_init["flow_l2_padded"],
            raft_init["mask_l2_padded"],
            b0_out["feat_b0"],
            scale_list=scales,
        )
        raw_pad_outputs["L2"] = out_l2
        arm_outputs["L2"] = {
            "rgb": crop_from_rife_pad(out_l2["rgb_pad"], orig_hw),
            "merged_raw": crop_from_rife_pad(out_l2["merged_pad"], orig_hw),
            "flow_final": crop_from_rife_pad(out_l2["flow_final_pad"], orig_hw),
            "mask_final": crop_from_rife_pad(out_l2["mask_final_pad"], orig_hw),
        }

    if "L3" in req_arms and raft_init is not None:
        out_l3 = run_blocks1_to_4_from_init(
            backbone,
            a_pad,
            c_pad,
            b0_out["f0"],
            b0_out["f1"],
            b0_out["timestep_map"],
            raft_init["flow_l3_padded"],
            raft_init["mask_l3_padded"],
            b0_out["feat_b0"],
            scale_list=scales,
        )
        raw_pad_outputs["L3"] = out_l3
        arm_outputs["L3"] = {
            "rgb": crop_from_rife_pad(out_l3["rgb_pad"], orig_hw),
            "merged_raw": crop_from_rife_pad(out_l3["merged_pad"], orig_hw),
            "flow_final": crop_from_rife_pad(out_l3["flow_final_pad"], orig_hw),
            "mask_final": crop_from_rife_pad(out_l3["mask_final_pad"], orig_hw),
        }

    if "L4" in req_arms and raft_init is not None:
        out_l4 = synthesize_from_flow_and_mask(
            a_pad,
            c_pad,
            raft_init["flow_l2_padded"],
            raft_init["mask_l2_padded"],
            orig_hw,
        )
        arm_outputs["L4"] = {
            "rgb": out_l4["rgb_native"],
            "merged_raw": out_l4["merged_native"],
            "flow_final": crop_from_rife_pad(raft_init["flow_l2_padded"], orig_hw),
            "mask_final": crop_from_rife_pad(raft_init["mask_l2_padded"], orig_hw),
        }

    l2_composites: Optional[Dict[str, Any]] = None
    if include_l2_composites and "L2" in raw_pad_outputs and raft_init is not None:
        l2_composites = compute_l2_2x2_composites(
            a_pad,
            c_pad,
            raft_init["flow_l2_padded"],
            raft_init["mask_l2_padded"],
            raw_pad_outputs["L2"]["flow_final_pad"],
            raw_pad_outputs["L2"]["mask_final_pad"],
            orig_hw,
        )

    l3_clamp: Optional[Dict[str, Any]] = None
    if include_l3_clamp and "L3" in arm_outputs and "L0" in arm_outputs and raft_init is not None:
        l3_clamp = apply_l3_diagnostic_clamp(
            arm_outputs["L3"]["rgb"],
            arm_outputs["L0"]["rgb"],
            raft_init["selector_native"],
            dilate_px=clamp_dilate_px,
            feather_px=clamp_feather_px,
        )

    pullback: Dict[str, Any] = {}
    if include_pullback and "L0" in arm_outputs and raft_init is not None:
        flow_l0_nat = arm_outputs["L0"]["flow_final"]
        if "L2" in arm_outputs:
            pullback["L2"] = compute_pullback_diagnostics(
                crop_from_rife_pad(raft_init["flow_l2_padded"], orig_hw),
                arm_outputs["L2"]["flow_final"],
                flow_l0_nat,
                raft_init["valid_native"],
            )
        if "L3" in arm_outputs:
            pullback["L3"] = compute_pullback_diagnostics(
                crop_from_rife_pad(raft_init["flow_l3_padded"], orig_hw),
                arm_outputs["L3"]["flow_final"],
                flow_l0_nat,
                raft_init["selector_native"],
            )

    return {
        "arms": arm_outputs,
        "flow_b0_native": crop_from_rife_pad(b0_out["flow_b0"], orig_hw),
        "mask_b0_native": crop_from_rife_pad(b0_out["mask_b0"], orig_hw),
        "raft_init": raft_init,
        "l2_composites": l2_composites,
        "l3_clamp": l3_clamp,
        "pullback": pullback,
        "orig_hw": orig_hw,
        "padded_hw": padded_hw,
        "pad": padded["pad"],
    }
