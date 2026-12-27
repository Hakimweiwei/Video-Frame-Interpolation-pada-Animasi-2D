"""WF #37 Paket A (#519): RAFT-AnimeRun bidirectional flow estimation, two-denominator flow reversal,
per-source FB/occlusion/conflict resolution, per-axis rescaling, and discrete 1/8-grid selector.

Lazy-torch module (importing this module does not import torch or lpips) and zero AST asserts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

WF37_RAFT_FLOW_HW: Tuple[int, int] = (576, 1024)
WF37_RAFT_ITERS: int = 20
WF37_DEFAULT_TIMESTEP: float = 0.5
WF37_RIFE_PAD_FACTOR: int = 128

# Discrete occlusion/visibility state codes at midpoint grid
STATE_HOLE_OR_INVALID: int = 0
STATE_BOTH_CONSISTENT: int = 1
STATE_ONLY_A: int = 2
STATE_ONLY_C: int = 3


@dataclass(frozen=True)
class WF37FlowConfig:
    """Locked validity and selector parameters for WF #37 Paket A.

    Rationale for each locked parameter:
    - raft_flow_hw=(576, 1024): native RAFT-AnimeRun 16:9 evaluation grid (exact 1.875x per axis for 1080p).
    - raft_iters=20: standard RAFT refinement iterations matching Gate 0 / Stage C.
    - fb_rel_thresh=0.02, fb_abs_thresh=1.5: per-source forward-backward consistency tolerance
      `fb_err <= 0.02 * (|fwd| + |warped_bwd|) + 1.5` px (matches Gate 0 / raft_splat_unet.py).
    - splat_den_eps=1e-3: minimum accumulated bilinear splat weight at midpoint pixel to count as landed,
      rejecting sub-pixel grazing tails while preserving genuine coverage.
    - splat_temp_photo=10.0, splat_temp_fb=0.15: softmax splatting importance weights
      `z = -10.0 * photo_err - 0.15 * clamp(fb_err, max=25.0)` so lower-error foreground dominates collisions.
    - conflict_rel_thresh=0.15, conflict_abs_thresh=2.0: maximum allowed disagreement between A->t and C->t
      projected midpoint flows when both sides land (`err <= 0.15 * (|F_t0| + |F_t1|) + 2.0` px).
    - logit_only_a=+3.0, logit_only_c=-3.0, logit_both=0.0: RIFE mask logit initialization
      (`sigmoid(+3) ~= 0.953` for A/img0, `sigmoid(-3) ~= 0.047` for C/img1, `sigmoid(0) = 0.5` for both).
    - selector_grid_stride=8: coarse 1/8 grid quantization to avoid single-pixel selector chatter.
    - selector_cell_min_frac=0.25: at least 25% of an 8x8 cell must have valid diff >= diff_thresh_px to activate.
    - selector_closing_kernel=3: 3x3 morphological closing on the 1/8 grid to fill interior pinholes without
      expanding outer boundaries (followed by strict per-pixel re-validation at native resolution).
    - diff_thresh_px=6.0: minimum max per-direction norm difference `max(||F_t0_raft - F_t0_b0||, ||F_t1_raft - F_t1_b0||)`
      in native pixels required to inject RAFT flow instead of keeping RIFE block0.
    """

    raft_flow_hw: Tuple[int, int] = WF37_RAFT_FLOW_HW
    raft_iters: int = WF37_RAFT_ITERS
    fb_rel_thresh: float = 0.02
    fb_abs_thresh: float = 1.5
    splat_den_eps: float = 1e-3
    splat_temp_photo: float = 10.0
    splat_temp_fb: float = 0.15
    splat_fb_clamp: float = 25.0
    conflict_rel_thresh: float = 0.15
    conflict_abs_thresh: float = 2.0
    fb_mid_min_frac: float = 0.5
    logit_only_a: float = 3.0
    logit_only_c: float = -3.0
    logit_both: float = 0.0
    selector_grid_stride: int = 8
    selector_cell_min_frac: float = 0.25
    selector_closing_kernel: int = 3
    diff_thresh_px: float = 6.0
    rife_pad_factor: int = WF37_RIFE_PAD_FACTOR

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["raft_flow_hw"] = list(self.raft_flow_hw)
        return d


def _validate_config(cfg: WF37FlowConfig) -> None:
    if len(cfg.raft_flow_hw) != 2 or int(cfg.raft_flow_hw[0]) <= 0 or int(cfg.raft_flow_hw[1]) <= 0:
        raise ValueError(f"raft_flow_hw harus pasangan integer positif, diterima: {cfg.raft_flow_hw!r}")
    if int(cfg.raft_iters) <= 0:
        raise ValueError(f"raft_iters harus > 0, diterima: {cfg.raft_iters!r}")
    if cfg.fb_rel_thresh < 0.0 or cfg.fb_abs_thresh < 0.0:
        raise ValueError("fb_rel_thresh dan fb_abs_thresh harus >= 0.")
    if cfg.splat_den_eps <= 0.0:
        raise ValueError(f"splat_den_eps harus > 0, diterima: {cfg.splat_den_eps!r}")
    if cfg.conflict_rel_thresh < 0.0 or cfg.conflict_abs_thresh < 0.0:
        raise ValueError("conflict_rel_thresh dan conflict_abs_thresh harus >= 0.")
    if not (0.0 < cfg.fb_mid_min_frac <= 1.0):
        raise ValueError(f"fb_mid_min_frac harus di (0, 1], diterima: {cfg.fb_mid_min_frac!r}")
    if int(cfg.selector_grid_stride) <= 0:
        raise ValueError(f"selector_grid_stride harus > 0, diterima: {cfg.selector_grid_stride!r}")
    if not (0.0 < cfg.selector_cell_min_frac <= 1.0):
        raise ValueError(f"selector_cell_min_frac harus di (0, 1], diterima: {cfg.selector_cell_min_frac!r}")
    if int(cfg.selector_closing_kernel) < 0 or (
        int(cfg.selector_closing_kernel) > 0 and int(cfg.selector_closing_kernel) % 2 == 0
    ):
        raise ValueError(f"selector_closing_kernel harus 0 atau ganjil positif, diterima: {cfg.selector_closing_kernel!r}")
    if cfg.diff_thresh_px < 0.0:
        raise ValueError(f"diff_thresh_px harus >= 0, diterima: {cfg.diff_thresh_px!r}")
    if int(cfg.rife_pad_factor) <= 0:
        raise ValueError(f"rife_pad_factor harus > 0, diterima: {cfg.rife_pad_factor!r}")


def _check_finite_tensor(t: Any, name: str) -> None:
    import torch

    if not torch.is_tensor(t):
        raise TypeError(f"{name} wajib berupa torch.Tensor, diterima: {type(t).__name__}")
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} mengandung nilai non-finite (NaN/Inf); ditolak fail-closed.")


def _check_4d(t: Any, name: str, expected_ch: Optional[int] = None) -> Tuple[int, int, int, int]:
    _check_finite_tensor(t, name)
    if t.ndim != 4:
        raise ValueError(f"{name} wajib 4D [B, C, H, W], diterima shape={tuple(t.shape)}")
    b, c, h, w = (int(t.shape[0]), int(t.shape[1]), int(t.shape[2]), int(t.shape[3]))
    if b <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"{name} memiliki dimensi tidak valid: {tuple(t.shape)}")
    if expected_ch is not None and c != expected_ch:
        raise ValueError(f"{name} wajib memiliki {expected_ch} kanal, diterima {c}")
    return b, c, h, w


def _validate_timestep(t: float) -> float:
    if isinstance(t, bool) or not math.isfinite(float(t)):
        raise ValueError(f"timestep t tidak valid: {t!r}")
    tf = float(t)
    if not (0.0 < tf < 1.0):
        raise ValueError(f"timestep t wajib di (0, 1), diterima: {tf}")
    return tf


def compute_rife_pad(h: int, w: int, pad_factor: int = WF37_RIFE_PAD_FACTOR) -> Tuple[int, int, int, int]:
    """Return F.pad tuple (left, right, top, bottom) matching RIFE_HDv3 pad128 convention."""
    hi, wi, pf = int(h), int(w), int(pad_factor)
    if hi <= 0 or wi <= 0 or pf <= 0:
        raise ValueError(f"Dimensi/pad_factor wajib positif: h={h}, w={w}, pad_factor={pad_factor}")
    ph = ((hi - 1) // pf + 1) * pf
    pw = ((wi - 1) // pf + 1) * pf
    return (0, pw - wi, 0, ph - hi)


def crop_from_rife_pad(tensor: Any, orig_hw: Tuple[int, int]) -> Any:
    """Crop padded [B, C, PH, PW] tensor back to native [B, C, H, W]."""
    _, _, ph, pw = _check_4d(tensor, "tensor")
    oh, ow = int(orig_hw[0]), int(orig_hw[1])
    if oh <= 0 or ow <= 0 or oh > ph or ow > pw:
        raise ValueError(f"orig_hw={orig_hw} tidak kompatibel dengan tensor shape={tuple(tensor.shape)}")
    return tensor[:, :, :oh, :ow]


def warp_device_safe(x: Any, flow: Any) -> Any:
    """Device-safe backward warp mathematically identical to model/warplayer.py (align_corners=True, border)."""
    import torch
    import torch.nn.functional as F

    b, _, h, w = _check_4d(x, "x")
    bf, _, hf, wf = _check_4d(flow, "flow", expected_ch=2)
    if (b, h, w) != (bf, hf, wf):
        raise ValueError(f"Mismatch shape x={tuple(x.shape)} vs flow={tuple(flow.shape)}")
    dev = x.device
    dtype = x.dtype
    if w > 1:
        xs = torch.linspace(-1.0, 1.0, w, device=dev, dtype=dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        fx = flow[:, 0:1].to(device=dev, dtype=dtype) / ((float(w) - 1.0) / 2.0)
    else:
        xs = torch.zeros((b, 1, h, w), device=dev, dtype=dtype)
        fx = torch.zeros((b, 1, h, w), device=dev, dtype=dtype)
    if h > 1:
        ys = torch.linspace(-1.0, 1.0, h, device=dev, dtype=dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        fy = flow[:, 1:2].to(device=dev, dtype=dtype) / ((float(h) - 1.0) / 2.0)
    else:
        ys = torch.zeros((b, 1, h, w), device=dev, dtype=dtype)
        fy = torch.zeros((b, 1, h, w), device=dev, dtype=dtype)
    grid = torch.cat([xs + fx, ys + fy], dim=1).permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def rescale_flow_per_axis(flow: Any, target_hw: Tuple[int, int]) -> Any:
    """Bilinearly resize 2-channel flow [B, 2, FH, FW] to target_hw and scale dx/dy independently per axis."""
    import torch
    import torch.nn.functional as F

    _, _, fh, fw = _check_4d(flow, "flow", expected_ch=2)
    th, tw = int(target_hw[0]), int(target_hw[1])
    if th <= 0 or tw <= 0:
        raise ValueError(f"target_hw wajib positif, diterima: {target_hw!r}")
    f32 = flow.float()
    if (fh, fw) == (th, tw):
        return f32
    resized = F.interpolate(f32, size=(th, tw), mode="bilinear", align_corners=False)
    scale_x = float(tw) / float(fw)
    scale_y = float(th) / float(fh)
    return torch.stack([resized[:, 0] * scale_x, resized[:, 1] * scale_y], dim=1)


def load_raft_animerun_fp32(
    ckpt_path: Union[str, Path],
    *,
    device: str = "cpu",
) -> Any:
    """Load frozen RAFT-AnimeRun in strict FP32 eval mode (runtime helper, lazy torch)."""
    import torch
    from scripts.vfi_v2.raft_splat_unet import load_raft_animerun

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint RAFT-AnimeRun tidak ditemukan: {p}")
    model = load_raft_animerun(p)
    model = model.to(device=torch.device(device), dtype=torch.float32).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def estimate_raft_bidir_flow(
    raft_model: Any,
    img0: Any,
    img1: Any,
    *,
    flow_hw: Optional[Sequence[int]] = None,
    iters: int = WF37_RAFT_ITERS,
) -> Tuple[Any, Any]:
    """Run RAFT-AnimeRun once per pair in FP32 at flow_hw (default 576x1024, no RIFE padding),
    then rescale per axis back to native (H, W).
    """
    import torch
    import torch.nn.functional as F

    b0, _, h, w = _check_4d(img0, "img0", expected_ch=3)
    b1, _, h1, w1 = _check_4d(img1, "img1", expected_ch=3)
    if (b0, h, w) != (b1, h1, w1):
        raise ValueError(f"Mismatch shape img0={tuple(img0.shape)} vs img1={tuple(img1.shape)}")
    if int(iters) <= 0:
        raise ValueError(f"iters wajib > 0, diterima: {iters!r}")

    eff_hw = (int(flow_hw[0]), int(flow_hw[1])) if flow_hw is not None else WF37_RAFT_FLOW_HW
    fh, fw = eff_hw
    if fh <= 0 or fw <= 0:
        raise ValueError(f"flow_hw wajib positif, diterima: {eff_hw!r}")

    a = img0.float()
    c = img1.float()
    if (fh, fw) != (h, w):
        a_in = F.interpolate(a, size=(fh, fw), mode="bilinear", align_corners=False, antialias=True)
        c_in = F.interpolate(c, size=(fh, fw), mode="bilinear", align_corners=False, antialias=True)
    else:
        a_in, c_in = a, c

    with torch.no_grad():
        raw_01 = raft_model(a_in * 2.0 - 1.0, c_in * 2.0 - 1.0, num_flow_updates=int(iters))
        raw_10 = raft_model(c_in * 2.0 - 1.0, a_in * 2.0 - 1.0, num_flow_updates=int(iters))
        f_01_lo = (raw_01[-1] if isinstance(raw_01, (list, tuple)) else raw_01).float()
        f_10_lo = (raw_10[-1] if isinstance(raw_10, (list, tuple)) else raw_10).float()

    _check_4d(f_01_lo, "f_01_lo", expected_ch=2)
    _check_4d(f_10_lo, "f_10_lo", expected_ch=2)
    f_01 = rescale_flow_per_axis(f_01_lo, (h, w))
    f_10 = rescale_flow_per_axis(f_10_lo, (h, w))
    _check_finite_tensor(f_01, "f_01")
    _check_finite_tensor(f_10, "f_10")
    return f_01, f_10


def compute_fb_validity(
    fwd: Any,
    bwd: Any,
    *,
    fb_rel_thresh: float = 0.02,
    fb_abs_thresh: float = 1.5,
    oob_penalty: float = 25.0,
) -> Dict[str, Any]:
    """Per-source forward-backward consistency and target bounds check.

    Returns dict with:
    - fb_err: [B, 1, H, W] float32 Euclidean FB error (penalized by oob_penalty when out of bounds)
    - in_bounds: [B, 1, H, W] bool (whether x + fwd lies within [0, W-1] x [0, H-1])
    - valid: [B, 1, H, W] bool (in_bounds & fb_err <= fb_rel_thresh * (|fwd| + |warped_bwd|) + fb_abs_thresh)
    """
    import torch

    b, _, h, w = _check_4d(fwd, "fwd", expected_ch=2)
    bb, _, hb, wb = _check_4d(bwd, "bwd", expected_ch=2)
    if (b, h, w) != (bb, hb, wb):
        raise ValueError(f"Mismatch shape fwd={tuple(fwd.shape)} vs bwd={tuple(bwd.shape)}")

    fwd_f = fwd.float()
    bwd_f = bwd.float()
    dev = fwd_f.device
    yy = torch.arange(h, device=dev, dtype=torch.float32).view(1, 1, h, 1).expand(b, 1, h, w)
    xx = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, 1, w).expand(b, 1, h, w)
    tx = xx + fwd_f[:, 0:1]
    ty = yy + fwd_f[:, 1:2]
    in_bounds = (tx >= 0.0) & (tx <= float(w - 1)) & (ty >= 0.0) & (ty <= float(h - 1))

    warped_bwd = warp_device_safe(bwd_f, fwd_f)
    fb_err_raw = torch.linalg.norm(fwd_f + warped_bwd, dim=1, keepdim=True)
    mag = torch.linalg.norm(fwd_f, dim=1, keepdim=True) + torch.linalg.norm(warped_bwd, dim=1, keepdim=True)
    tol = float(fb_rel_thresh) * mag + float(fb_abs_thresh)
    valid = in_bounds & (fb_err_raw <= tol)
    fb_err = torch.where(in_bounds, fb_err_raw, fb_err_raw + float(oob_penalty))
    return {"fb_err": fb_err, "in_bounds": in_bounds, "valid": valid}


def _forward_splat_values(
    values: Any,
    disp: Any,
    weights: Any,
) -> Tuple[Any, Any, Any]:
    """Bilinear forward splatting of `values` [B, C, H, W] displaced by `disp` [B, 2, H, W]
    weighted by non-negative `weights` [B, 1, H, W].
    Returns (num [B, C, H, W], den [B, 1, H, W], cov [B, 1, H, W]) where `cov` is unweighted geometric coverage.
    """
    import torch

    b, c, h, w = values.shape
    hw = h * w
    dev = values.device
    yy = torch.arange(h, device=dev, dtype=torch.float32).view(1, 1, h, 1).expand(b, 1, h, w)
    xx = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, 1, w).expand(b, 1, h, w)
    tx = xx + disp[:, 0:1].float()
    ty = yy + disp[:, 1:2].float()

    x0f = torch.floor(tx)
    y0f = torch.floor(ty)
    fx = (tx - x0f).reshape(b, 1, hw)
    fy = (ty - y0f).reshape(b, 1, hw)
    x0 = x0f.long().reshape(b, 1, hw)
    y0 = y0f.long().reshape(b, 1, hw)

    vf = values.float().reshape(b, c, hw)
    wf = weights.float().reshape(b, 1, hw)
    num = torch.zeros((b, c, hw), device=dev, dtype=torch.float32)
    den = torch.zeros((b, 1, hw), device=dev, dtype=torch.float32)
    cov = torch.zeros((b, 1, hw), device=dev, dtype=torch.float32)

    corners = (
        (x0, y0, (1.0 - fx) * (1.0 - fy)),
        (x0 + 1, y0, fx * (1.0 - fy)),
        (x0, y0 + 1, (1.0 - fx) * fy),
        (x0 + 1, y0 + 1, fx * fy),
    )
    for cx, cy, cw in corners:
        inside = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
        ec = torch.where(inside, cw, torch.zeros_like(cw))
        ew = wf * ec
        idx = cy.clamp(0, h - 1) * w + cx.clamp(0, w - 1)
        cov.scatter_add_(2, idx, ec)
        den.scatter_add_(2, idx, ew)
        num.scatter_add_(2, idx.expand(b, c, hw), vf * ew)

    return num.reshape(b, c, h, w), den.reshape(b, 1, h, w), cov.reshape(b, 1, h, w)


def reverse_bidir_flow_two_den(
    img0: Any,
    img1: Any,
    f_01: Any,
    f_10: Any,
    flow_b0: Any,
    mask_b0: Any,
    *,
    t: float = WF37_DEFAULT_TIMESTEP,
    config: Optional[WF37FlowConfig] = None,
) -> Dict[str, Any]:
    """Two-denominator flow reversal to midpoint grid `t` with per-source FB, bounds, conflict, and visibility.

    At midpoint `t`:
    - From A (img0): splat displacement `+t * f_01`, producing `F_t->0^(0) = -t * f_01`,
      pair projection `F_t->1^(0) = +(1-t) * f_01`, and denominator `den_0`.
    - From C (img1): splat displacement `+(1-t) * f_10`, producing `F_t->1^(1) = -(1-t) * f_10`,
      pair projection `F_t->0^(1) = +t * f_10`, and denominator `den_1`.
    - 4-state resolution:
      1. BOTH_CONSISTENT (`land_0 & land_1 & fb_mid_0 & fb_mid_1 & ~conflict`):
         use `(F_t->0^(0), F_t->1^(1))`, `mask_logit = logit_both (0.0)`.
      2. ONLY_A (`land_0 & ~land_1`):
         use `(F_t->0^(0), F_t->1^(0))` (pair projection), `mask_logit = logit_only_a (+3.0)`.
      3. ONLY_C (`land_1 & ~land_0`):
         use `(F_t->0^(1), F_t->1^(1))` (pair projection), `mask_logit = logit_only_c (-3.0)`.
      4. HOLE_OR_INVALID (bilateral hole, bilateral conflict, or bilateral FB-invalid):
         preserve `flow_b0` and `mask_b0`.
    """
    import torch

    cfg = config if config is not None else WF37FlowConfig()
    _validate_config(cfg)
    tf = _validate_timestep(t)
    one_m_t = 1.0 - tf

    b, _, h, w = _check_4d(img0, "img0", expected_ch=3)
    for arr, nm, ch in (
        (img1, "img1", 3),
        (f_01, "f_01", 2),
        (f_10, "f_10", 2),
        (flow_b0, "flow_b0", 4),
        (mask_b0, "mask_b0", 1),
    ):
        ba, _, ha, wa = _check_4d(arr, nm, expected_ch=ch)
        if (ba, ha, wa) != (b, h, w):
            raise ValueError(f"Mismatch shape {nm}={tuple(arr.shape)} vs img0={(b, 3, h, w)}")

    a = img0.float()
    c = img1.float()
    f01 = f_01.float()
    f10 = f_10.float()
    fb0 = flow_b0.float()
    mb0 = mask_b0.float()

    fb_0 = compute_fb_validity(f01, f10, fb_rel_thresh=cfg.fb_rel_thresh, fb_abs_thresh=cfg.fb_abs_thresh)
    fb_1 = compute_fb_validity(f10, f01, fb_rel_thresh=cfg.fb_rel_thresh, fb_abs_thresh=cfg.fb_abs_thresh)

    w_c2a = warp_device_safe(c, f01).clamp(0.0, 1.0)
    w_a2c = warp_device_safe(a, f10).clamp(0.0, 1.0)
    photo_0 = torch.abs(a - w_c2a).mean(dim=1, keepdim=True)
    photo_1 = torch.abs(c - w_a2c).mean(dim=1, keepdim=True)

    z0 = -float(cfg.splat_temp_photo) * photo_0 - float(cfg.splat_temp_fb) * fb_0["fb_err"].clamp(max=cfg.splat_fb_clamp)
    z1 = -float(cfg.splat_temp_photo) * photo_1 - float(cfg.splat_temp_fb) * fb_1["fb_err"].clamp(max=cfg.splat_fb_clamp)
    z0_shift = z0 - z0.amax(dim=(2, 3), keepdim=True)
    z1_shift = z1 - z1.amax(dim=(2, 3), keepdim=True)
    w0 = torch.exp(z0_shift.clamp(min=-20.0, max=0.0))
    w1 = torch.exp(z1_shift.clamp(min=-20.0, max=0.0))

    # Pack [f_src (2ch), fb_valid (1ch)] to splat cleanly in one pass per source
    pack_0 = torch.cat([f01, fb_0["valid"].float()], dim=1)
    pack_1 = torch.cat([f10, fb_1["valid"].float()], dim=1)
    num_0, den_0, cov_0 = _forward_splat_values(pack_0, f01 * tf, w0)
    num_1, den_1, cov_1 = _forward_splat_values(pack_1, f10 * one_m_t, w1)

    safe_den_0 = den_0.clamp(min=1e-12)
    safe_den_1 = den_1.clamp(min=1e-12)
    splat_f01 = num_0[:, 0:2] / safe_den_0
    fb_mid_0 = num_0[:, 2:3] / safe_den_0
    splat_f10 = num_1[:, 0:2] / safe_den_1
    fb_mid_1 = num_1[:, 2:3] / safe_den_1

    # Reversed midpoint flows and pair projections
    ft0_from_0 = -tf * splat_f01
    ft1_from_0 = one_m_t * splat_f01
    ft1_from_1 = -one_m_t * splat_f10
    ft0_from_1 = tf * splat_f10

    land_0 = cov_0 > float(cfg.splat_den_eps)
    land_1 = cov_1 > float(cfg.splat_den_eps)

    # Conflict check when both sides land
    err_t0 = torch.linalg.norm(ft0_from_0 - ft0_from_1, dim=1, keepdim=True)
    err_t1 = torch.linalg.norm(ft1_from_1 - ft1_from_0, dim=1, keepdim=True)
    conflict_err = torch.maximum(err_t0, err_t1)
    combined_mag = torch.linalg.norm(ft0_from_0, dim=1, keepdim=True) + torch.linalg.norm(ft1_from_1, dim=1, keepdim=True)
    conflict_tol = float(cfg.conflict_rel_thresh) * combined_mag + float(cfg.conflict_abs_thresh)
    is_conflict = land_0 & land_1 & (conflict_err > conflict_tol)

    both_fb_ok = (fb_mid_0 >= float(cfg.fb_mid_min_frac)) & (fb_mid_1 >= float(cfg.fb_mid_min_frac))
    both_consistent = land_0 & land_1 & both_fb_ok & (~is_conflict)
    only_a = land_0 & (~land_1)
    only_c = land_1 & (~land_0)
    valid_mask = both_consistent | only_a | only_c

    flow_both = torch.cat([ft0_from_0, ft1_from_1], dim=1)
    flow_only_a = torch.cat([ft0_from_0, ft1_from_0], dim=1)
    flow_only_c = torch.cat([ft0_from_1, ft1_from_1], dim=1)

    flow_init = fb0.clone()
    flow_init = torch.where(only_c, flow_only_c, flow_init)
    flow_init = torch.where(only_a, flow_only_a, flow_init)
    flow_init = torch.where(both_consistent, flow_both, flow_init)

    mask_init = mb0.clone()
    mask_init = torch.where(only_c, torch.full_like(mb0, float(cfg.logit_only_c)), mask_init)
    mask_init = torch.where(only_a, torch.full_like(mb0, float(cfg.logit_only_a)), mask_init)
    mask_init = torch.where(both_consistent, torch.full_like(mb0, float(cfg.logit_both)), mask_init)

    state_map = torch.full((b, 1, h, w), STATE_HOLE_OR_INVALID, device=a.device, dtype=torch.int64)
    state_map = torch.where(only_c, torch.full_like(state_map, STATE_ONLY_C), state_map)
    state_map = torch.where(only_a, torch.full_like(state_map, STATE_ONLY_A), state_map)
    state_map = torch.where(both_consistent, torch.full_like(state_map, STATE_BOTH_CONSISTENT), state_map)

    return {
        "flow_init": flow_init,
        "mask_init": mask_init,
        "valid_mask": valid_mask,
        "state_map": state_map,
        "den_0": cov_0,
        "den_1": cov_1,
        "weight_den_0": den_0,
        "weight_den_1": den_1,
        "conflict_mask": is_conflict,
        "conflict_err": conflict_err,
        "fb_valid_0": fb_0["valid"],
        "fb_valid_1": fb_1["valid"],
        "fb_err_0": fb_0["fb_err"],
        "fb_err_1": fb_1["fb_err"],
    }


def build_discrete_selector(
    flow_raft_rev: Any,
    flow_b0_native: Any,
    valid_mask: Any,
    *,
    config: Optional[WF37FlowConfig] = None,
) -> Dict[str, Any]:
    """Build discrete 1/8-grid selector with native per-pixel re-validation:
    active iff inside coarse 1/8 region AND valid_mask AND max per-direction norm diff vs block0 >= diff_thresh_px.
    """
    import torch
    import torch.nn.functional as F

    cfg = config if config is not None else WF37FlowConfig()
    _validate_config(cfg)

    b, _, h, w = _check_4d(flow_raft_rev, "flow_raft_rev", expected_ch=4)
    b0, _, h0, w0 = _check_4d(flow_b0_native, "flow_b0_native", expected_ch=4)
    bv, _, hv, wv = _check_4d(valid_mask, "valid_mask", expected_ch=1)
    if (b, h, w) != (b0, h0, w0) or (b, h, w) != (bv, hv, wv):
        raise ValueError("Mismatch shape antara flow_raft_rev, flow_b0_native, dan valid_mask.")

    fr = flow_raft_rev.float()
    fb = flow_b0_native.float()
    vm = valid_mask.bool()

    diff_t0 = torch.linalg.norm(fr[:, 0:2] - fb[:, 0:2], dim=1, keepdim=True)
    diff_t1 = torch.linalg.norm(fr[:, 2:4] - fb[:, 2:4], dim=1, keepdim=True)
    max_dir_diff = torch.maximum(diff_t0, diff_t1)
    raw_cand = vm & (max_dir_diff >= float(cfg.diff_thresh_px))

    stride = int(cfg.selector_grid_stride)
    pad_h = (stride - (h % stride)) % stride
    pad_w = (stride - (w % stride)) % stride
    cand_f = raw_cand.float()
    if pad_h > 0 or pad_w > 0:
        cand_f = F.pad(cand_f, (0, pad_w, 0, pad_h), mode="constant", value=0.0)

    coarse_frac = F.avg_pool2d(cand_f, kernel_size=stride, stride=stride)
    coarse_bin = (coarse_frac >= float(cfg.selector_cell_min_frac)).float()

    ck = int(cfg.selector_closing_kernel)
    if ck >= 3:
        cpad = ck // 2
        dilated = F.max_pool2d(coarse_bin, kernel_size=ck, stride=1, padding=cpad)
        closed = 1.0 - F.max_pool2d(1.0 - dilated, kernel_size=ck, stride=1, padding=cpad)
        coarse_bin = closed

    coarse_up = F.interpolate(coarse_bin, size=(h + pad_h, w + pad_w), mode="nearest")[:, :, :h, :w] > 0.5
    # Strict native per-pixel re-validation
    selector = coarse_up & vm & (max_dir_diff >= float(cfg.diff_thresh_px))

    return {
        "selector": selector,
        "coarse_grid": coarse_bin > 0.5,
        "max_dir_diff": max_dir_diff,
        "raw_cand": raw_cand,
    }


def pad_flow_mask_selector_for_rife(
    flow_native: Any,
    mask_native: Any,
    selector_native: Any,
    valid_native: Optional[Any] = None,
    *,
    pad_factor: int = WF37_RIFE_PAD_FACTOR,
) -> Dict[str, Any]:
    """Separately pad native flow/mask/selector to RIFE multiple (pad128), enforcing selector=0 & valid=0 in padding."""
    import torch.nn.functional as F

    b, _, h, w = _check_4d(flow_native, "flow_native", expected_ch=4)
    bm, _, hm, wm = _check_4d(mask_native, "mask_native", expected_ch=1)
    bs, _, hs, ws = _check_4d(selector_native, "selector_native", expected_ch=1)
    if (b, h, w) != (bm, hm, wm) or (b, h, w) != (bs, hs, ws):
        raise ValueError("Mismatch shape antara flow_native, mask_native, dan selector_native.")

    pad = compute_rife_pad(h, w, pad_factor=pad_factor)
    flow_pad = F.pad(flow_native.float(), pad, mode="replicate")
    mask_pad = F.pad(mask_native.float(), pad, mode="replicate")
    sel_pad = F.pad(selector_native.float(), pad, mode="constant", value=0.0) > 0.5
    out: Dict[str, Any] = {
        "flow_padded": flow_pad,
        "mask_padded": mask_pad,
        "selector_padded": sel_pad,
        "pad": pad,
        "orig_hw": (h, w),
        "padded_hw": (int(flow_pad.shape[2]), int(flow_pad.shape[3])),
    }
    if valid_native is not None:
        bv, _, hv, wv = _check_4d(valid_native, "valid_native", expected_ch=1)
        if (b, h, w) != (bv, hv, wv):
            raise ValueError("Mismatch shape valid_native vs flow_native.")
        out["valid_padded"] = F.pad(valid_native.float(), pad, mode="constant", value=0.0) > 0.5
    return out


def prepare_wf37_raft_init(
    img0_native: Any,
    img1_native: Any,
    flow_b0_padded: Any,
    mask_b0_padded: Any,
    *,
    f_01_native: Optional[Any] = None,
    f_10_native: Optional[Any] = None,
    raft_model: Optional[Any] = None,
    t: float = WF37_DEFAULT_TIMESTEP,
    config: Optional[WF37FlowConfig] = None,
) -> Dict[str, Any]:
    """End-to-end Paket A entrypoint for Zenna (#520) / Xeren (#521).

    Produces RIFE-ready padded initial flow/mask for both L2/L4 (all valid) and L3 (selective),
    guaranteeing selector=0 and exact block0 preservation in all padded pixels.
    """
    import torch

    cfg = config if config is not None else WF37FlowConfig()
    _validate_config(cfg)
    tf = _validate_timestep(t)

    b, _, h, w = _check_4d(img0_native, "img0_native", expected_ch=3)
    b1, _, h1, w1 = _check_4d(img1_native, "img1_native", expected_ch=3)
    if (b, h, w) != (b1, h1, w1):
        raise ValueError(f"Mismatch shape img0_native={tuple(img0_native.shape)} vs img1_native={tuple(img1_native.shape)}")

    pad = compute_rife_pad(h, w, pad_factor=cfg.rife_pad_factor)
    exp_ph = h + pad[3]
    exp_pw = w + pad[1]
    bf, _, pfh, pfw = _check_4d(flow_b0_padded, "flow_b0_padded", expected_ch=4)
    bm, _, pmh, pmw = _check_4d(mask_b0_padded, "mask_b0_padded", expected_ch=1)
    if (bf, pfh, pfw) != (b, exp_ph, exp_pw) or (bm, pmh, pmw) != (b, exp_ph, exp_pw):
        raise ValueError(
            f"flow_b0_padded/mask_b0_padded wajib berukuran {(b, exp_ph, exp_pw)}, "
            f"diterima flow={tuple(flow_b0_padded.shape)}, mask={tuple(mask_b0_padded.shape)}"
        )

    if f_01_native is None or f_10_native is None:
        if raft_model is None:
            raise ValueError("Wajib menyertakan (f_01_native, f_10_native) atau raft_model.")
        f_01_native, f_10_native = estimate_raft_bidir_flow(
            raft_model,
            img0_native,
            img1_native,
            flow_hw=cfg.raft_flow_hw,
            iters=cfg.raft_iters,
        )

    flow_b0_nat = crop_from_rife_pad(flow_b0_padded, (h, w)).float()
    mask_b0_nat = crop_from_rife_pad(mask_b0_padded, (h, w)).float()

    rev = reverse_bidir_flow_two_den(
        img0_native,
        img1_native,
        f_01_native,
        f_10_native,
        flow_b0_nat,
        mask_b0_nat,
        t=tf,
        config=cfg,
    )
    sel = build_discrete_selector(rev["flow_init"], flow_b0_nat, rev["valid_mask"], config=cfg)
    padded = pad_flow_mask_selector_for_rife(
        rev["flow_init"],
        rev["mask_init"],
        sel["selector"],
        rev["valid_mask"],
        pad_factor=cfg.rife_pad_factor,
    )

    fb0_p = flow_b0_padded.float()
    mb0_p = mask_b0_padded.float()
    valid_p = padded["valid_padded"]
    sel_p = padded["selector_padded"]

    flow_l2_padded = torch.where(valid_p, padded["flow_padded"], fb0_p)
    mask_l2_padded = torch.where(valid_p, padded["mask_padded"], mb0_p)
    flow_l3_padded = torch.where(sel_p, padded["flow_padded"], fb0_p)
    mask_l3_padded = torch.where(sel_p, padded["mask_padded"], mb0_p)

    state_map = rev["state_map"]
    total_px = max(1, int(state_map.numel()))
    stats = {
        "fb_valid_0_frac": float(rev["fb_valid_0"].float().mean().item()),
        "fb_valid_1_frac": float(rev["fb_valid_1"].float().mean().item()),
        "valid_raft_frac": float(rev["valid_mask"].float().mean().item()),
        "selector_active_frac": float(sel["selector"].float().mean().item()),
        "state_fracs": {
            "both_consistent": float((state_map == STATE_BOTH_CONSISTENT).sum().item()) / total_px,
            "only_a": float((state_map == STATE_ONLY_A).sum().item()) / total_px,
            "only_c": float((state_map == STATE_ONLY_C).sum().item()) / total_px,
            "hole_or_invalid": float((state_map == STATE_HOLE_OR_INVALID).sum().item()) / total_px,
        },
        "conflict_frac": float(rev["conflict_mask"].float().mean().item()),
    }

    return {
        "f_01_native": f_01_native,
        "f_10_native": f_10_native,
        "flow_rev_native": rev["flow_init"],
        "mask_rev_native": rev["mask_init"],
        "valid_native": rev["valid_mask"],
        "selector_native": sel["selector"],
        "coarse_grid": sel["coarse_grid"],
        "max_dir_diff_native": sel["max_dir_diff"],
        "state_map_native": state_map,
        "den_0_native": rev["den_0"],
        "den_1_native": rev["den_1"],
        "conflict_mask_native": rev["conflict_mask"],
        "fb_valid_0_native": rev["fb_valid_0"],
        "fb_valid_1_native": rev["fb_valid_1"],
        "flow_l2_padded": flow_l2_padded,
        "mask_l2_padded": mask_l2_padded,
        "flow_l3_padded": flow_l3_padded,
        "mask_l3_padded": mask_l3_padded,
        "valid_padded": valid_p,
        "selector_padded": sel_p,
        "pad": pad,
        "orig_hw": (h, w),
        "padded_hw": (exp_ph, exp_pw),
        "stats": stats,
        "config": cfg.to_dict(),
    }
