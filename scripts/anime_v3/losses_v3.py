"""
scripts/anime_v3/losses_v3.py — Paket WF #30 (`30C` / #395):
Loss inti 0-LPIPS (`Charbonnier + Laplacian + multi-scale Sobel + DISTS 0.1 + clean-anchor`),
supervisi flow guru RAFT offline (`teacher_flow_t0/t1`, `valid_ba/bc`), BCE visibilitas
(`vis_target/vis_valid`), normalisasi total piksel valid per batch efektif sebelum loop microbatch
(denom `0 -> 0.0`), diagnostik rasio norma/cosine gradien, & helper augmentasi konsisten
(`hflip` balik `u`, `vflip` balik `v`, `time_reverse` tukar `BA<->BC` & `v0<->v1`).

Invarian wajib:
  - `torch_on_import == False` (lazy import penuh).
  - `0` statement `assert` produksi.
  - `0` LPIPS pada fungsi loss.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

WF30_PLAN_DIGEST_PREFIX: str = "23768f6b"

DEFAULT_W_CHARB: float = 1.0
DEFAULT_W_LAP: float = 0.5
DEFAULT_W_SOBEL: float = 0.1
DEFAULT_W_DISTS: float = 0.1
DEFAULT_W_CLEAN_ANCHOR: float = 0.5
DEFAULT_W_CLEAN_FLOW_ANCHOR: float = 0.0
DEFAULT_W_TEACHER_FLOW: float = 0.05
DEFAULT_W_VIS_BCE: float = 0.1
DEFAULT_W_GATE_DMG: float = 2.0
DEFAULT_W_GATE_CLEAN: float = 1.0
DEFAULT_W_GATE_CLEAN_LINE: float = 5.0
DEFAULT_W_GATE_DICE: float = 0.25
DEFAULT_W_GATE_TV: float = 0.02
DEFAULT_W_GATE_HINGE: float = 0.0
DEFAULT_GATE_HINGE_TAU: float = 0.08
DEFAULT_GATE_MIN_REGION_PX: int = 16
VALID_GATE_LOSS_MODES: Tuple[str, ...] = ("pixel_weighted", "region_balanced")
DEFAULT_W_DELTA_CLEAN_LINE_MULT: float = 2.0

DEFAULT_CHARB_EPS: float = 1e-3
DEFAULT_SOBEL_SCALES: Tuple[int, ...] = (1, 2, 4)
DEFAULT_LAP_LEVELS: int = 4
DEFAULT_VIS_HEAD_WEIGHTS: Dict[str, float] = {
    "vis2": 0.25,
    "vis3": 0.50,
    "vis4": 1.00,
}
VALID_DISTS_BACKENDS: Tuple[str, ...] = ("vfi_v2", "piq")


# --------------------------------------------------------------------------- 1. Normalisasi Piksel Valid per Batch Efektif


def _resolve_clean_target_hw(
    effective_batch: Mapping[str, Any],
    clean_target_hw: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Tentukan resolusi spasial `(H, W)` full-res target untuk `clean_mask`."""
    if clean_target_hw is not None:
        if len(clean_target_hw) != 2:
            raise ValueError(f"clean_target_hw wajib pasangan (H, W), diterima: {clean_target_hw!r}")
        th, tw = int(clean_target_hw[0]), int(clean_target_hw[1])
        if th <= 0 or tw <= 0:
            raise ValueError(f"clean_target_hw wajib > 0, diterima: {(th, tw)}")
        return (th, tw)

    for key in ("gt", "base_s10", "img0", "img1"):
        val = effective_batch.get(key)
        if val is not None and hasattr(val, "shape") and len(val.shape) >= 2:
            return (int(val.shape[-2]), int(val.shape[-1]))

    cm = effective_batch.get("clean_mask")
    if cm is not None and hasattr(cm, "shape") and len(cm.shape) >= 2:
        return (int(cm.shape[-2]), int(cm.shape[-1]))
    return None


def _count_valid_pixels(
    mask: Any,
    *,
    target_channels: int = 1,
    target_hw: Optional[Tuple[int, int]] = None,
) -> float:
    """Hitung jumlah elemen valid (`> 0.5`) pada mask tensor/ndarray (opsional resize `nearest` ke `target_hw`)."""
    if mask is None:
        return 0.0
    if isinstance(mask, np.ndarray):
        arr = np.asarray(mask, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Mask mengandung NaN/Inf pada compute_effective_batch_valid_denoms.")
        if target_hw is not None and arr.ndim >= 2:
            th, tw = int(target_hw[0]), int(target_hw[1])
            if (int(arr.shape[-2]), int(arr.shape[-1])) != (th, tw):
                h, w = int(arr.shape[-2]), int(arr.shape[-1])
                idx_h = (np.arange(th, dtype=np.int64) * h) // th
                idx_w = (np.arange(tw, dtype=np.int64) * w) // tw
                arr = arr[..., idx_h[:, None], idx_w[None, :]]
        cnt = float(np.sum(arr > 0.5))
        if target_channels > 1 and arr.ndim >= 3 and arr.shape[-3] == 1:
            cnt *= float(target_channels)
        return cnt

    import torch
    import torch.nn.functional as F

    t = mask.detach().float()
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError("Mask tensor mengandung NaN/Inf pada compute_effective_batch_valid_denoms.")
    if target_hw is not None and t.ndim >= 2:
        th, tw = int(target_hw[0]), int(target_hw[1])
        if (int(t.shape[-2]), int(t.shape[-1])) != (th, tw):
            orig_ndim = t.ndim
            if orig_ndim == 2:
                t4 = t.unsqueeze(0).unsqueeze(0)
            elif orig_ndim == 3:
                t4 = t.unsqueeze(0)
            elif orig_ndim == 4:
                t4 = t
            else:
                raise ValueError(f"Mask tensor ndim tidak didukung untuk resize: {orig_ndim}")
            t = F.interpolate(t4, size=(th, tw), mode="nearest")
            if orig_ndim == 2:
                t = t.squeeze(0).squeeze(0)
            elif orig_ndim == 3:
                t = t.squeeze(0)
    cnt = float((t > 0.5).sum().item())
    if target_channels > 1 and t.ndim >= 3 and t.shape[-3] == 1:
        cnt *= float(target_channels)
    return cnt


def compute_effective_batch_valid_denoms(
    effective_batch: Mapping[str, Any],
    *,
    clean_target_hw: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Hitung total piksel valid per loss untuk 1 batch efektif SEBELUM dipecah ke loop microbatch.

    `clean_mask` selalu dihitung pada resolusi target full-res (`gt`/`base_s10`/`img0`/`clean_target_hw`,
    interpolasi `nearest`) dan resolusi tersebut disimpan pada kunci `clean_mask_hw` untuk pemeriksaan fail-closed.
    """
    resolved_clean_hw = _resolve_clean_target_hw(effective_batch, clean_target_hw=clean_target_hw)
    out: Dict[str, Any] = {
        "valid_ba": _count_valid_pixels(effective_batch.get("valid_ba"), target_channels=1),
        "valid_bc": _count_valid_pixels(effective_batch.get("valid_bc"), target_channels=1),
        "vis_valid": _count_valid_pixels(effective_batch.get("vis_valid"), target_channels=2),
        "clean_mask": _count_valid_pixels(
            effective_batch.get("clean_mask"),
            target_channels=1,
            target_hw=resolved_clean_hw,
        ),
    }
    if resolved_clean_hw is not None:
        out["clean_mask_hw"] = resolved_clean_hw
    return out


# --------------------------------------------------------------------------- 2. Helper Augmentasi Konsisten (hflip / vflip / time_reverse)


def _flip_spatial(x: Any, axis: int) -> Any:
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(np.flip(x, axis=axis))
    import torch

    return torch.flip(x, dims=[axis]).contiguous()


def _negate_flow_channel(flow: Any, ch_idx: int) -> Any:
    """Balik tanda kanal flow `ch_idx` (`0` = u/horizontal, `1` = v/vertical) pada `(2, H, W)` atau `(B, 2, H, W)`."""
    if isinstance(flow, np.ndarray):
        out = np.array(flow, copy=True)
        if out.ndim == 3 and out.shape[0] == 2:
            out[ch_idx] = -out[ch_idx]
        elif out.ndim == 4 and out.shape[1] == 2:
            out[:, ch_idx] = -out[:, ch_idx]
        else:
            raise ValueError(f"Flow wajib shape (2,H,W) atau (B,2,H,W), diterima: {out.shape}")
        return out

    out = flow.clone()
    if out.ndim == 3 and out.shape[0] == 2:
        out[ch_idx] = -out[ch_idx]
    elif out.ndim == 4 and out.shape[1] == 2:
        out[:, ch_idx] = -out[:, ch_idx]
    else:
        raise ValueError(f"Flow wajib shape (2,H,W) atau (B,2,H,W), diterima: {tuple(out.shape)}")
    return out


def _swap_two_channels(arr: Any) -> Any:
    """Tukar kanal 0 <-> 1 pada tensor/ndarray 2-kanal `(2,H,W)` atau `(B,2,H,W)`."""
    if isinstance(arr, np.ndarray):
        if arr.ndim == 3 and arr.shape[0] == 2:
            return np.ascontiguousarray(arr[[1, 0], :, :])
        if arr.ndim == 4 and arr.shape[1] == 2:
            return np.ascontiguousarray(arr[:, [1, 0], :, :])
        return np.array(arr, copy=True)

    import torch

    if arr.ndim == 3 and arr.shape[0] == 2:
        return torch.stack([arr[1], arr[0]], dim=0).contiguous()
    if arr.ndim == 4 and arr.shape[1] == 2:
        return torch.stack([arr[:, 1], arr[:, 0]], dim=1).contiguous()
    return arr.clone()


def apply_anime_v3_augmentation(
    sample: Mapping[str, Any],
    *,
    hflip: bool = False,
    vflip: bool = False,
    time_reverse: bool = False,
) -> Dict[str, Any]:
    """Terapkan augmentasi spasial/temporal yang konsisten secara geometris & kausal:
    - `hflip=True`: flip horizontal (`-1`) & negasi komponen `u` (`ch 0`) pada `teacher_flow_t0`/`t1`.
    - `vflip=True`: flip vertikal (`-2`) & negasi komponen `v` (`ch 1`) pada `teacher_flow_t0`/`t1`.
    - `time_reverse=True`: tukar `img0 <-> img1`, `teacher_flow_t0 <-> teacher_flow_t1`,
      `valid_ba <-> valid_bc`, kanal `(v0 <-> v1)` pada `vis_target` (dan `vis_valid` bila 2-ch),
      serta `timestep -> 1.0 - timestep` bila ada.
    - Fail-closed `ValueError` bila `hflip`/`vflip`/`time_reverse` aktif saat `base_flow_t0` atau
      `base_flow_t1` ada (RIFE tidak ekuivarian terhadap flip/pembalikan waktu).
    """
    has_base_flow = (sample.get("base_flow_t0") is not None) or (sample.get("base_flow_t1") is not None)
    if has_base_flow and (bool(hflip) or bool(vflip) or bool(time_reverse)):
        raise ValueError(
            "apply_anime_v3_augmentation menolak hflip/vflip/time_reverse aktif saat base_flow_t0/base_flow_t1 ada "
            "(fail-closed: RIFE tidak ekuivarian terhadap augmentasi geometris/temporal)."
        )
    out: Dict[str, Any] = dict(sample)
    spatial_keys = (
        "img0",
        "img1",
        "gt",
        "base_s10",
        "teacher_flow_t0",
        "teacher_flow_t1",
        "valid_ba",
        "valid_bc",
        "vis_target",
        "vis_valid",
        "clean_mask",
    )
    flow_keys = ("teacher_flow_t0", "teacher_flow_t1")

    if hflip:
        for k in spatial_keys:
            if k in out and out[k] is not None:
                out[k] = _flip_spatial(out[k], axis=-1)
        for fk in flow_keys:
            if fk in out and out[fk] is not None:
                out[fk] = _negate_flow_channel(out[fk], ch_idx=0)

    if vflip:
        for k in spatial_keys:
            if k in out and out[k] is not None:
                out[k] = _flip_spatial(out[k], axis=-2)
        for fk in flow_keys:
            if fk in out and out[fk] is not None:
                out[fk] = _negate_flow_channel(out[fk], ch_idx=1)

    if time_reverse:
        if "img0" in out and "img1" in out:
            out["img0"], out["img1"] = out["img1"], out["img0"]
        if "teacher_flow_t0" in out or "teacher_flow_t1" in out:
            f0 = out.get("teacher_flow_t0")
            f1 = out.get("teacher_flow_t1")
            out["teacher_flow_t0"] = f1
            out["teacher_flow_t1"] = f0
        if "valid_ba" in out or "valid_bc" in out:
            va = out.get("valid_ba")
            vc = out.get("valid_bc")
            out["valid_ba"] = vc
            out["valid_bc"] = va
        if "vis_target" in out and out["vis_target"] is not None:
            out["vis_target"] = _swap_two_channels(out["vis_target"])
        if "vis_valid" in out and out["vis_valid"] is not None:
            out["vis_valid"] = _swap_two_channels(out["vis_valid"])
        if "timestep" in out and out["timestep"] is not None:
            out["timestep"] = 1.0 - out["timestep"]

    return out


# --------------------------------------------------------------------------- 3. Komponen Loss (Lazy Torch, 0 LPIPS)


def _check_finite_tensor(t: Any, name: str) -> None:
    import torch

    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"Tensor {name!r} mengandung NaN/Inf pada losses_v3 (fail-closed).")


def charbonnier_loss(pred: Any, target: Any, *, eps: float = DEFAULT_CHARB_EPS) -> Any:
    """Charbonnier loss FP32: mean(sqrt((pred - target)^2 + eps^2))."""
    import torch

    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        diff = pred.float() - target.float()
        return torch.sqrt(diff * diff + float(eps) * float(eps)).mean()


def _gaussian_kernel_2d(channels: int, device: Any, dtype: Any) -> Any:
    import torch

    k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=dtype) / 16.0
    k2d = torch.outer(k1d, k1d).view(1, 1, 5, 5).repeat(channels, 1, 1, 1)
    return k2d


def laplacian_pyramid_loss(pred: Any, target: Any, *, levels: int = DEFAULT_LAP_LEVELS) -> Any:
    """Multi-level Laplacian pyramid L1 loss (FP32, aman di dalam autocast)."""
    import torch
    import torch.nn.functional as F

    if int(levels) < 1:
        raise ValueError(f"levels Laplacian wajib >= 1, diterima: {levels}")
    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float()
        t = target.float()
        c = p.shape[1]
        kernel = _gaussian_kernel_2d(c, p.device, torch.float32)

        def _conv_gauss(img: torch.Tensor) -> torch.Tensor:
            return F.conv2d(F.pad(img, (2, 2, 2, 2), mode="reflect"), kernel, groups=c)

        total = p.new_zeros(())
        for lv in range(int(levels)):
            if p.shape[-2] < 4 or p.shape[-1] < 4:
                total = total + (2.0**lv) * torch.abs(p - t).mean()
                break
            p_filt = _conv_gauss(p)
            t_filt = _conv_gauss(t)
            p_down = p_filt[:, :, ::2, ::2]
            t_down = t_filt[:, :, ::2, ::2]
            p_up = F.interpolate(p_down, size=p.shape[-2:], mode="bilinear", align_corners=False)
            t_up = F.interpolate(t_down, size=t.shape[-2:], mode="bilinear", align_corners=False)
            p_lap = p - p_up
            t_lap = t - t_up
            total = total + (2.0**lv) * torch.abs(p_lap - t_lap).mean()
            p, t = p_down, t_down
        return total / float(int(levels))


def multi_scale_sobel_edge_loss(
    pred: Any,
    target: Any,
    *,
    scales: Sequence[int] = DEFAULT_SOBEL_SCALES,
    eps: float = 1e-6,
) -> Any:
    """Multi-scale Sobel edge L1 loss pada `(gx, gy)` & magnitudo gradien (FP32)."""
    import torch
    import torch.nn.functional as F

    if not scales:
        raise ValueError("scales Sobel tidak boleh kosong.")
    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float()
        t = target.float()
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=p.device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        ky = kx.transpose(-1, -2).contiguous()

        def _to_gray(rgb: torch.Tensor) -> torch.Tensor:
            return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

        gp = _to_gray(p)
        gt = _to_gray(t)
        losses: List[torch.Tensor] = []
        for s in scales:
            si = int(s)
            if si <= 0:
                raise ValueError(f"Skala Sobel wajib > 0, diterima: {s}")
            if si == 1:
                ps, ts = gp, gt
            else:
                if gp.shape[-2] < si * 2 or gp.shape[-1] < si * 2:
                    continue
                ps = F.avg_pool2d(gp, kernel_size=si, stride=si)
                ts = F.avg_pool2d(gt, kernel_size=si, stride=si)
            ps_pad = F.pad(ps, (1, 1, 1, 1), mode="replicate")
            ts_pad = F.pad(ts, (1, 1, 1, 1), mode="replicate")
            px, py = F.conv2d(ps_pad, kx), F.conv2d(ps_pad, ky)
            tx, ty = F.conv2d(ts_pad, kx), F.conv2d(ts_pad, ky)
            pmag = torch.sqrt(px * px + py * py + float(eps))
            tmag = torch.sqrt(tx * tx + ty * ty + float(eps))
            losses.append(0.5 * (torch.abs(px - tx).mean() + torch.abs(py - ty).mean()) + torch.abs(pmag - tmag).mean())

        if not losses:
            return p.sum() * 0.0
        return sum(losses) / float(len(losses))


def build_dists_loss_fn(
    device: str = "cpu",
    *,
    dry_run_mock: bool = False,
    backend: str = "vfi_v2",
) -> Callable[[Any, Any], Any]:
    """Bangun fungsi DISTS diferensiabel FP32 (0 LPIPS) secara fail-closed tanpa fallback diam-diam.

    Parameter `backend` eksplisit: `"vfi_v2"` (default, `DISTSMetric` dengan `require_grad=True`) atau `"piq"`.
    Saat `dry_run_mock=True`, gunakan proksi struktural deterministik tanpa unduhan.
    Atribut `.dists_backend` dan `.dists_metadata` ditempelkan pada callable untuk logging/checkpoint.
    """
    import torch
    import torch.nn.functional as F

    if dry_run_mock:
        def _mock_dists(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast(device_type=pred.device.type, enabled=False):
                p = pred.float().clamp(0.0, 1.0)
                t = target.float().clamp(0.0, 1.0)
                # Proksi DISTS deterministik (struktur + tekstur multi-skala, 0 unduhan, diferensiabel)
                l1_full = torch.abs(p - t).mean()
                p2 = F.avg_pool2d(p, 2, 2) if min(p.shape[-2:]) >= 4 else p
                t2 = F.avg_pool2d(t, 2, 2) if min(t.shape[-2:]) >= 4 else t
                l1_half = torch.abs(p2 - t2).mean()
                return 0.5 * (l1_full + l1_half)

        _mock_dists.dists_backend = "dry_run_mock"  # type: ignore[attr-defined]
        _mock_dists.dists_metadata = {  # type: ignore[attr-defined]
            "backend": "dry_run_mock",
            "dry_run_mock": True,
            "require_grad": True,
            "device": str(device),
        }
        return _mock_dists

    backend_norm = str(backend).strip().lower()
    if backend_norm not in VALID_DISTS_BACKENDS:
        raise ValueError(
            f"Backend DISTS tidak dikenali: {backend!r}. Pilihan valid: {VALID_DISTS_BACKENDS}"
        )

    dev = torch.device(str(device))
    if backend_norm == "vfi_v2":
        from scripts.vfi_v2.metrics_and_stats_1080p import DISTSMetric

        dists_mod = DISTSMetric(pretrained=True, use_bf16_backbone=False).to(dev).eval()
        for param in dists_mod.parameters():
            param.requires_grad = False

        def _dists_v2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast(device_type=pred.device.type, enabled=False):
                val = dists_mod(
                    pred.float().clamp(0.0, 1.0),
                    target.float().clamp(0.0, 1.0),
                    require_grad=True,
                )
                return val.mean()

        _dists_v2.dists_backend = "vfi_v2"  # type: ignore[attr-defined]
        _dists_v2.dists_metadata = {  # type: ignore[attr-defined]
            "backend": "vfi_v2",
            "impl": "scripts.vfi_v2.metrics_and_stats_1080p.DISTSMetric",
            "weight_mode": str(getattr(dists_mod, "WEIGHT_MODE", "unknown")),
            "dry_run_mock": False,
            "require_grad": True,
            "use_bf16_backbone": False,
            "device": str(dev),
        }
        return _dists_v2

    import piq

    dists_piq = piq.DISTS(reduction="mean").to(dev).eval()
    for param in dists_piq.parameters():
        param.requires_grad = False

    def _dists_piq(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            return dists_piq(pred.float().clamp(0.0, 1.0), target.float().clamp(0.0, 1.0))

    _dists_piq.dists_backend = "piq"  # type: ignore[attr-defined]
    _dists_piq.dists_metadata = {  # type: ignore[attr-defined]
        "backend": "piq",
        "impl": "piq.DISTS",
        "dry_run_mock": False,
        "require_grad": True,
        "device": str(dev),
    }
    return _dists_piq


def _resize_flow_to(flow_2: Any, target_hw: Tuple[int, int]) -> Any:
    """Resize flow 2-ch `(B, 2, H, W)` ke `target_hw` dengan penskalaan komponen `(u, v)` eksak."""
    import torch
    import torch.nn.functional as F

    _, _, h, w = flow_2.shape
    th, tw = int(target_hw[0]), int(target_hw[1])
    if (h, w) == (th, tw):
        return flow_2
    resized = F.interpolate(flow_2, size=(th, tw), mode="bilinear", align_corners=False)
    scale_x = float(tw) / float(w)
    scale_y = float(th) / float(h)
    return torch.cat([resized[:, 0:1] * scale_x, resized[:, 1:2] * scale_y], dim=1)


def _masked_normalized_sum(
    per_elem_loss: Any,
    mask: Any,
    *,
    denom_override: Optional[float],
    graph_anchor: Any,
) -> Any:
    """Hitung `sum(per_elem_loss * mask) / denom`; jika `denom <= 0` kembalikan `0.0 * graph_anchor.sum()`."""
    import torch

    m = (mask.float() > 0.5).to(dtype=torch.float32)
    if m.shape[1] == 1 and per_elem_loss.shape[1] > 1:
        m = m.expand_as(per_elem_loss)
    if denom_override is not None:
        denom = float(denom_override)
    else:
        denom = float(m.sum().item())
    if not math.isfinite(denom) or denom <= 0.0:
        return graph_anchor.float().sum() * 0.0
    return (per_elem_loss.float() * m).sum() / denom


def _compute_gt_sobel_grad_mask(
    gt_f: Any,
    target_hw: Tuple[int, int],
    tau: float,
) -> Any:
    """Hitung mask biner `(gmag > tau)` dari Sobel luminans `gt_f` pada resolusi `target_hw` (skala `/4.0` pada `[0,1]`)."""
    import torch
    import torch.nn.functional as F

    th, tw = int(target_hw[0]), int(target_hw[1])
    g = gt_f.detach().float().clamp(0.0, 1.0)
    gray = 0.299 * g[:, 0:1] + 0.587 * g[:, 1:2] + 0.114 * g[:, 2:3]
    if (int(gray.shape[-2]), int(gray.shape[-1])) != (th, tw):
        if th <= int(gray.shape[-2]) and tw <= int(gray.shape[-1]):
            gray = F.interpolate(gray, size=(th, tw), mode="area")
        else:
            gray = F.interpolate(gray, size=(th, tw), mode="bilinear", align_corners=False)

    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2).contiguous()
    gray_pad = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(gray_pad, kx) / 4.0
    gy = F.conv2d(gray_pad, ky) / 4.0
    gmag = torch.sqrt(gx * gx + gy * gy)
    return (gmag > float(tau)).to(dtype=torch.float32)


def compute_anime_v3_losses(
    aux: Mapping[str, Any],
    batch: Mapping[str, Any],
    *,
    dists_fn: Optional[Callable[[Any, Any], Any]] = None,
    effective_denoms: Optional[Mapping[str, Any]] = None,
    microbatch_weight: float = 1.0,
    w_charb: float = DEFAULT_W_CHARB,
    w_lap: float = DEFAULT_W_LAP,
    w_sobel: float = DEFAULT_W_SOBEL,
    w_dists: float = DEFAULT_W_DISTS,
    w_clean_anchor: float = DEFAULT_W_CLEAN_ANCHOR,
    w_clean_flow_anchor: float = DEFAULT_W_CLEAN_FLOW_ANCHOR,
    w_teacher_flow: float = DEFAULT_W_TEACHER_FLOW,
    w_vis_bce: float = DEFAULT_W_VIS_BCE,
    vis_head_weights: Optional[Mapping[str, float]] = None,
    charb_eps: float = DEFAULT_CHARB_EPS,
    teacher_exclude_clean: bool = False,
    teacher_grad_tau: float = 0.0,
    augment_enabled: bool = False,
    teacher_use_twin_flow: bool = False,
) -> Dict[str, Any]:
    """Hitung seluruh komponen loss WF #30/#32 (`0` LPIPS) dengan normalisasi piksel valid batch efektif.

    - `aux`: keluaran `IFNetAnimeV3(..., return_aux=True)[3]` (`pred`, `flow_list`, `vis_logits`).
    - `batch`: dict berisi `gt` wajib, plus opsional `base_s10`, `clean_mask`,
      `base_flow_t0`, `base_flow_t1`, `teacher_flow_t0`, `teacher_flow_t1`,
      `valid_ba`, `valid_bc`, `vis_target`, `vis_valid`.
    - `effective_denoms`: hasil `compute_effective_batch_valid_denoms(effective_batch)` sebelum loop microbatch.
    - `microbatch_weight`: rasio `len(microbatch) / effective_batch_size` untuk loss unmasked (default `1.0`).
    - `w_clean_flow_anchor`: bobot jangkar flow area bersih WF #32 (default `0.0` = bit-identik WF #31).
      Jika `> 0.0`, fail-closed bila `augment_enabled=True`, atau `base_flow_t0`/`base_flow_t1`/`clean_mask`/`flow_list[-1]`
      hilang/non-finite/shape tak cocok.
    - `augment_enabled`: flag status augmentasi trainer; fail-closed bersama `w_clean_flow_anchor > 0.0`.
    - `teacher_exclude_clean`: jika `True` & `clean_mask` ada, nolkan pembilang supervisi flow guru pada piksel
      `clean_mask > 0.5` sambil tetap memakai penyebut pre-eksklusi (`denom_ba`/`denom_bc`).
    - `teacher_grad_tau`: ambang magnitudo Sobel luminans half-res dari `gt` (skala `/4.0` pada `[0,1]`);
      wajib finite `>= 0.0`. Jika `> 0.0`, hanya piksel dengan `gmag > teacher_grad_tau` masuk pembilang flow guru
      (penyebut tetap pre-eksklusi).
    """
    import torch
    import torch.nn.functional as F

    if not math.isfinite(float(microbatch_weight)) or float(microbatch_weight) <= 0.0:
        raise ValueError(f"microbatch_weight wajib finite > 0, diterima: {microbatch_weight!r}")
    if isinstance(teacher_grad_tau, bool):
        raise ValueError(f"teacher_grad_tau wajib float finite >= 0.0, bukan bool: {teacher_grad_tau!r}")
    tau_val = float(teacher_grad_tau)
    if not math.isfinite(tau_val) or tau_val < 0.0:
        raise ValueError(f"teacher_grad_tau wajib finite >= 0.0, diterima: {teacher_grad_tau!r}")
    if isinstance(w_clean_flow_anchor, (bool, np.bool_)):
        raise ValueError(f"w_clean_flow_anchor wajib float finite >= 0.0, bukan bool: {w_clean_flow_anchor!r}")
    try:
        w_cfa = float(w_clean_flow_anchor)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"w_clean_flow_anchor wajib float finite >= 0.0, diterima: {w_clean_flow_anchor!r}") from exc
    if not math.isfinite(w_cfa) or w_cfa < 0.0:
        raise ValueError(f"w_clean_flow_anchor wajib finite >= 0.0, diterima: {w_clean_flow_anchor!r}")
    if not isinstance(augment_enabled, (bool, np.bool_)):
        raise ValueError(f"augment_enabled wajib bool, diterima: {augment_enabled!r}")
    if not isinstance(teacher_use_twin_flow, (bool, np.bool_)):
        raise ValueError(f"teacher_use_twin_flow wajib bool, diterima: {teacher_use_twin_flow!r}")
    use_twin_tf = bool(teacher_use_twin_flow)
    aug_enabled = bool(augment_enabled)
    if w_cfa > 0.0 and aug_enabled:
        raise ValueError(
            "w_clean_flow_anchor > 0.0 tidak diizinkan bersama augment_enabled=True (fail-closed)."
        )
    if w_cfa > 0.0:
        if isinstance(charb_eps, (bool, np.bool_)) or not math.isfinite(float(charb_eps)) or float(charb_eps) <= 0.0:
            raise ValueError(f"charb_eps wajib finite > 0.0 saat w_clean_flow_anchor > 0, diterima: {charb_eps!r}")
    exclude_clean = bool(teacher_exclude_clean)

    pred = aux["pred"]
    gt = batch["gt"].to(device=pred.device, dtype=torch.float32)
    _check_finite_tensor(pred, "pred")
    _check_finite_tensor(gt, "gt")

    mb_w = float(microbatch_weight)
    dev_type = pred.device.type

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        pred_f = pred.float()
        gt_f = gt.float()
        zero_g = pred_f.sum() * 0.0

        # 1. Loss rekonstruksi & tepi & DISTS (0 LPIPS) — diskalakan dengan mb_w untuk akumulasi microbatch
        l_charb = charbonnier_loss(pred_f, gt_f, eps=charb_eps) * mb_w
        l_lap = laplacian_pyramid_loss(pred_f, gt_f) * mb_w
        l_sobel = multi_scale_sobel_edge_loss(pred_f, gt_f) * mb_w
        if float(w_dists) > 0.0 and dists_fn is not None:
            l_dists = dists_fn(pred_f, gt_f).float() * mb_w
        else:
            l_dists = zero_g

        # 2. Clean-anchor ||pred - base_s10|| bermask `clean_mask` terpisah
        base_s10 = batch.get("base_s10")
        clean_mask = batch.get("clean_mask")
        if float(w_clean_anchor) > 0.0 and base_s10 is not None and clean_mask is not None:
            base_f = base_s10.to(device=pred.device, dtype=torch.float32)
            cm_f = clean_mask.to(device=pred.device, dtype=torch.float32)
            _check_finite_tensor(base_f, "base_s10")
            _check_finite_tensor(cm_f, "clean_mask")
            if effective_denoms is not None and "clean_mask_hw" in effective_denoms:
                raw_hw = effective_denoms["clean_mask_hw"]
                if not isinstance(raw_hw, (tuple, list)) or len(raw_hw) != 2:
                    raise ValueError(f"clean_mask_hw tidak valid: {raw_hw!r}")
                expected_hw = (int(raw_hw[0]), int(raw_hw[1]))
                pred_hw = (int(pred_f.shape[-2]), int(pred_f.shape[-1]))
                if expected_hw != pred_hw:
                    raise ValueError(
                        f"Resolusi clean_mask_hw ({expected_hw}) tidak cocok dengan pred.shape[-2:] ({pred_hw})."
                    )
            if cm_f.shape[-2:] != pred_f.shape[-2:]:
                cm_f = F.interpolate(cm_f, size=pred_f.shape[-2:], mode="nearest")
            diff_clean = pred_f - base_f
            # Rata-rata lintas 3 kanal RGB per piksel -> shape (B, 1, H, W) agar cocok dengan denom piksel clean_mask
            per_px_clean = torch.sqrt(diff_clean * diff_clean + float(charb_eps) ** 2).mean(dim=1, keepdim=True)
            denom_clean = effective_denoms.get("clean_mask") if effective_denoms is not None else None
            l_clean = _masked_normalized_sum(per_px_clean, cm_f, denom_override=denom_clean, graph_anchor=pred_f)
        else:
            l_clean = zero_g

        # 2b. Clean-flow-anchor Charbonnier-EPE 2-arah FP32 bermask `clean_mask` full-res (WF #32)
        flow_list = aux.get("flow_list")
        if w_cfa > 0.0:
            if not isinstance(flow_list, (list, tuple)) or len(flow_list) == 0 or flow_list[-1] is None:
                raise ValueError("w_clean_flow_anchor > 0.0 mewajibkan aux['flow_list'][-1] tersedia.")
            raw_flow_last = flow_list[-1]
            if not isinstance(raw_flow_last, torch.Tensor):
                raise ValueError(f"flow_list[-1] wajib torch.Tensor, diterima: {type(raw_flow_last).__name__}")
            pred_flow_cfa = raw_flow_last.to(device=pred_f.device, dtype=torch.float32)
            if pred_flow_cfa.ndim != 4 or int(pred_flow_cfa.shape[1]) != 4:
                raise ValueError(
                    f"flow_list[-1] wajib tensor 4D (B, 4, H, W), diterima: {tuple(pred_flow_cfa.shape)}"
                )
            if (
                int(pred_flow_cfa.shape[0]) != int(pred_f.shape[0])
                or (int(pred_flow_cfa.shape[-2]), int(pred_flow_cfa.shape[-1]))
                != (int(pred_f.shape[-2]), int(pred_f.shape[-1]))
            ):
                raise ValueError(
                    f"Shape flow_list[-1] ({tuple(pred_flow_cfa.shape)}) tidak cocok dengan pred ({tuple(pred_f.shape)})."
                )
            _check_finite_tensor(pred_flow_cfa, "flow_list[-1]")

            bf0 = batch.get("base_flow_t0")
            bf1 = batch.get("base_flow_t1")
            if bf0 is None or bf1 is None or clean_mask is None:
                raise ValueError(
                    "w_clean_flow_anchor > 0.0 mewajibkan batch['base_flow_t0'], batch['base_flow_t1'], dan batch['clean_mask']."
                )
            if not isinstance(bf0, torch.Tensor) or not isinstance(bf1, torch.Tensor):
                raise ValueError("base_flow_t0 dan base_flow_t1 wajib torch.Tensor.")
            if not isinstance(clean_mask, torch.Tensor):
                raise ValueError("clean_mask wajib torch.Tensor saat w_clean_flow_anchor > 0.0.")

            bf0_f = bf0.detach().to(device=pred_flow_cfa.device, dtype=torch.float32)
            bf1_f = bf1.detach().to(device=pred_flow_cfa.device, dtype=torch.float32)
            cm_cfa = clean_mask.detach().to(device=pred_flow_cfa.device, dtype=torch.float32)

            exp_dir_shape = (
                int(pred_flow_cfa.shape[0]),
                2,
                int(pred_flow_cfa.shape[-2]),
                int(pred_flow_cfa.shape[-1]),
            )
            if tuple(bf0_f.shape) != exp_dir_shape:
                raise ValueError(
                    f"Shape base_flow_t0 ({tuple(bf0_f.shape)}) tidak cocok dengan flow_list[-1] ({exp_dir_shape})."
                )
            if tuple(bf1_f.shape) != exp_dir_shape:
                raise ValueError(
                    f"Shape base_flow_t1 ({tuple(bf1_f.shape)}) tidak cocok dengan flow_list[-1] ({exp_dir_shape})."
                )
            if cm_cfa.ndim != 4 or int(cm_cfa.shape[0]) != int(pred_flow_cfa.shape[0]) or int(cm_cfa.shape[1]) != 1:
                raise ValueError(
                    f"clean_mask wajib tensor 4D (B, 1, h, w) untuk batch={int(pred_flow_cfa.shape[0])}, diterima: {tuple(cm_cfa.shape)}"
                )

            _check_finite_tensor(bf0_f, "base_flow_t0")
            _check_finite_tensor(bf1_f, "base_flow_t1")
            _check_finite_tensor(cm_cfa, "clean_mask")

            if effective_denoms is not None and "clean_mask_hw" in effective_denoms:
                raw_hw = effective_denoms["clean_mask_hw"]
                if not isinstance(raw_hw, (tuple, list)) or len(raw_hw) != 2:
                    raise ValueError(f"clean_mask_hw tidak valid: {raw_hw!r}")
                expected_hw = (int(raw_hw[0]), int(raw_hw[1]))
                flow_hw = (int(pred_flow_cfa.shape[-2]), int(pred_flow_cfa.shape[-1]))
                if expected_hw != flow_hw:
                    raise ValueError(
                        f"Resolusi clean_mask_hw ({expected_hw}) tidak cocok dengan flow_list[-1].shape[-2:] ({flow_hw})."
                    )

            if cm_cfa.shape[-2:] != pred_flow_cfa.shape[-2:]:
                cm_cfa = F.interpolate(cm_cfa, size=pred_flow_cfa.shape[-2:], mode="nearest")

            denom_cfa: Optional[float] = None
            if effective_denoms is not None and "clean_mask" in effective_denoms:
                raw_denom = effective_denoms["clean_mask"]
                if isinstance(raw_denom, (bool, np.bool_)):
                    raise ValueError(f"effective_denoms['clean_mask'] tidak valid (bool): {raw_denom!r}")
                denom_cfa = float(raw_denom)
                if not math.isfinite(denom_cfa) or denom_cfa < 0.0:
                    raise ValueError(f"effective_denoms['clean_mask'] wajib finite >= 0.0, diterima: {raw_denom!r}")

            eps_f = float(charb_eps)
            eps_sq = eps_f * eps_f
            du0 = pred_flow_cfa[:, 0:1] - bf0_f[:, 0:1]
            dv0 = pred_flow_cfa[:, 1:2] - bf0_f[:, 1:2]
            epe0_cfa = torch.sqrt(du0 * du0 + dv0 * dv0 + eps_sq) - eps_f
            du1 = pred_flow_cfa[:, 2:3] - bf1_f[:, 0:1]
            dv1 = pred_flow_cfa[:, 3:4] - bf1_f[:, 1:2]
            epe1_cfa = torch.sqrt(du1 * du1 + dv1 * dv1 + eps_sq) - eps_f
            per_px_clean_flow = 0.5 * (epe0_cfa + epe1_cfa)
            l_clean_flow_anchor = _masked_normalized_sum(
                per_px_clean_flow,
                cm_cfa,
                denom_override=denom_cfa,
                graph_anchor=pred_flow_cfa,
            )
        else:
            l_clean_flow_anchor = zero_g

        # 3. Supervisi flow guru RAFT offline (`teacher_flow_t0/t1`, `valid_ba/bc` terpisah)
        tf0 = batch.get("teacher_flow_t0")
        tf1 = batch.get("teacher_flow_t1")
        vba = batch.get("valid_ba")
        vbc = batch.get("valid_bc")
        teacher_kept_ratio_ba: float = 1.0
        teacher_kept_ratio_bc: float = 1.0
        raw_twin_flow = aux.get("flow_twin") if use_twin_tf else None
        has_teacher_flow_src = (raw_twin_flow is not None) or bool(flow_list)
        if float(w_teacher_flow) > 0.0 and has_teacher_flow_src:
            if raw_twin_flow is not None:
                if not isinstance(raw_twin_flow, torch.Tensor) or raw_twin_flow.ndim != 4 or int(raw_twin_flow.shape[1]) != 4:
                    raise ValueError(
                        f"aux['flow_twin'] wajib torch.Tensor 4D (B, 4, H, W), diterima: "
                        f"{tuple(raw_twin_flow.shape) if isinstance(raw_twin_flow, torch.Tensor) else type(raw_twin_flow).__name__}"
                    )
                pred_flow_final = raw_twin_flow.float()
            else:
                pred_flow_final = flow_list[-1].float()
            _check_finite_tensor(pred_flow_final, "pred_flow_final")
            cm_cache: Dict[Tuple[int, int], torch.Tensor] = {}
            grad_cache: Dict[Tuple[int, int], torch.Tensor] = {}

            def _apply_teacher_mask_gating(
                v_raw_f: torch.Tensor,
                denom_key: str,
            ) -> Tuple[torch.Tensor, Optional[float], float]:
                if not exclude_clean and tau_val == 0.0:
                    denom_val = effective_denoms.get(denom_key) if effective_denoms is not None else None
                    return v_raw_f, denom_val, 1.0

                hw_key = (int(v_raw_f.shape[-2]), int(v_raw_f.shape[-1]))
                v_raw_bin = (v_raw_f > 0.5).to(dtype=torch.float32)
                raw_sum = float(v_raw_bin.sum().item())
                v_eff = v_raw_bin

                if exclude_clean and clean_mask is not None:
                    if hw_key not in cm_cache:
                        cm_tf = clean_mask.to(device=pred.device, dtype=torch.float32)
                        _check_finite_tensor(cm_tf, "clean_mask")
                        if (int(cm_tf.shape[-2]), int(cm_tf.shape[-1])) != hw_key:
                            cm_tf = F.interpolate(cm_tf, size=hw_key, mode="nearest")
                        cm_cache[hw_key] = (cm_tf <= 0.5).to(dtype=torch.float32)
                    v_eff = v_eff * cm_cache[hw_key]

                if tau_val > 0.0:
                    if hw_key not in grad_cache:
                        grad_cache[hw_key] = _compute_gt_sobel_grad_mask(gt_f, hw_key, tau_val)
                    v_eff = v_eff * grad_cache[hw_key]

                eff_sum = float(v_eff.sum().item())
                kept_ratio = (eff_sum / raw_sum) if raw_sum > 0.0 else 1.0
                if effective_denoms is not None and denom_key in effective_denoms:
                    denom_val = float(effective_denoms[denom_key])
                else:
                    denom_val = raw_sum
                return v_eff, denom_val, float(kept_ratio)

            if tf0 is not None and vba is not None:
                tf0_f = tf0.to(device=pred.device, dtype=torch.float32)
                vba_f = vba.to(device=pred.device, dtype=torch.float32)
                _check_finite_tensor(tf0_f, "teacher_flow_t0")
                _check_finite_tensor(vba_f, "valid_ba")
                vba_eff, denom_ba, teacher_kept_ratio_ba = _apply_teacher_mask_gating(vba_f, "valid_ba")
                if float((vba_eff > 0.5).sum().item()) <= 0.0:
                    l_flow_ba = pred_flow_final.sum() * 0.0
                else:
                    pf0 = _resize_flow_to(pred_flow_final[:, 0:2], (tf0_f.shape[-2], tf0_f.shape[-1]))
                    epe0 = torch.sqrt(((pf0 - tf0_f) ** 2).sum(dim=1, keepdim=True) + 1e-6)
                    l_flow_ba = _masked_normalized_sum(epe0, vba_eff, denom_override=denom_ba, graph_anchor=pred_flow_final)
            else:
                l_flow_ba = pred_flow_final.sum() * 0.0

            if tf1 is not None and vbc is not None:
                tf1_f = tf1.to(device=pred.device, dtype=torch.float32)
                vbc_f = vbc.to(device=pred.device, dtype=torch.float32)
                _check_finite_tensor(tf1_f, "teacher_flow_t1")
                _check_finite_tensor(vbc_f, "valid_bc")
                vbc_eff, denom_bc, teacher_kept_ratio_bc = _apply_teacher_mask_gating(vbc_f, "valid_bc")
                if float((vbc_eff > 0.5).sum().item()) <= 0.0:
                    l_flow_bc = pred_flow_final.sum() * 0.0
                else:
                    pf1 = _resize_flow_to(pred_flow_final[:, 2:4], (tf1_f.shape[-2], tf1_f.shape[-1]))
                    epe1 = torch.sqrt(((pf1 - tf1_f) ** 2).sum(dim=1, keepdim=True) + 1e-6)
                    l_flow_bc = _masked_normalized_sum(epe1, vbc_eff, denom_override=denom_bc, graph_anchor=pred_flow_final)
            else:
                l_flow_bc = pred_flow_final.sum() * 0.0

            l_teacher_flow = 0.5 * (l_flow_ba + l_flow_bc)
        else:
            l_flow_ba = zero_g
            l_flow_bc = zero_g
            l_teacher_flow = zero_g

        # 4. BCE visibilitas langsung ke `vis2`, `vis3`, `vis4` (`vis_target`, `vis_valid` dgn zona abaikan)
        vis_logits_map = aux.get("vis_logits")
        vis_target = batch.get("vis_target")
        vis_valid = batch.get("vis_valid")
        hw_weights = dict(DEFAULT_VIS_HEAD_WEIGHTS if vis_head_weights is None else vis_head_weights)
        if float(w_vis_bce) > 0.0 and isinstance(vis_logits_map, Mapping) and vis_target is not None and vis_valid is not None:
            vt_f = vis_target.to(device=pred.device, dtype=torch.float32)
            vv_f = vis_valid.to(device=pred.device, dtype=torch.float32)
            _check_finite_tensor(vt_f, "vis_target")
            _check_finite_tensor(vv_f, "vis_valid")
            if vv_f.shape[1] == 1 and vt_f.shape[1] == 2:
                vv_f = vv_f.expand(-1, 2, -1, -1)
            denom_vis = effective_denoms.get("vis_valid") if effective_denoms is not None else None
            vis_terms: List[torch.Tensor] = []
            w_sum = 0.0
            for hk in ("vis2", "vis3", "vis4"):
                if hk not in vis_logits_map:
                    continue
                hw = float(hw_weights.get(hk, 1.0))
                if hw <= 0.0:
                    continue
                v_log = vis_logits_map[hk].float()
                _check_finite_tensor(v_log, f"vis_logits.{hk}")
                if v_log.shape[-2:] != vt_f.shape[-2:]:
                    v_log = F.interpolate(v_log, size=vt_f.shape[-2:], mode="bilinear", align_corners=False)
                bce_map = F.binary_cross_entropy_with_logits(v_log, vt_f, reduction="none")
                vis_terms.append(hw * _masked_normalized_sum(bce_map, vv_f, denom_override=denom_vis, graph_anchor=v_log))
                w_sum += hw
            if vis_terms and w_sum > 0.0:
                l_vis_bce = sum(vis_terms) / w_sum
            else:
                l_vis_bce = zero_g
        else:
            l_vis_bce = zero_g

        total_loss = (
            float(w_charb) * l_charb
            + float(w_lap) * l_lap
            + float(w_sobel) * l_sobel
            + float(w_dists) * l_dists
            + float(w_clean_anchor) * l_clean
            + float(w_teacher_flow) * l_teacher_flow
            + float(w_vis_bce) * l_vis_bce
        )
        if w_cfa > 0.0:
            total_loss = total_loss + w_cfa * l_clean_flow_anchor
        _check_finite_tensor(total_loss, "total_loss")

    return {
        "total_loss": total_loss,
        "loss_charb": l_charb,
        "loss_lap": l_lap,
        "loss_sobel": l_sobel,
        "loss_dists": l_dists,
        "loss_clean_anchor": l_clean,
        "loss_clean_flow_anchor": l_clean_flow_anchor,
        "loss_teacher_flow": l_teacher_flow,
        "loss_flow_ba": l_flow_ba,
        "loss_flow_bc": l_flow_bc,
        "loss_vis_bce": l_vis_bce,
        "teacher_kept_ratio_ba": float(teacher_kept_ratio_ba),
        "teacher_kept_ratio_bc": float(teacher_kept_ratio_bc),
    }


def _validate_nonneg_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} wajib float finite >= 0.0, bukan bool: {val!r}")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} wajib float finite >= 0.0, diterima: {val!r}") from exc
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} wajib float finite >= 0.0, diterima: {val!r}")
    return out


def compute_gate_loss(
    gate_logits: Any,
    gate_prob: Any,
    damaged_v2: Any,
    clean_line_v2: Any,
    *,
    w_dmg: float = DEFAULT_W_GATE_DMG,
    w_clean: float = DEFAULT_W_GATE_CLEAN,
    w_clean_line: float = DEFAULT_W_GATE_CLEAN_LINE,
    w_dice: float = DEFAULT_W_GATE_DICE,
    w_tv: float = DEFAULT_W_GATE_TV,
    loss_mode: str = "pixel_weighted",
    w_hinge: float = DEFAULT_W_GATE_HINGE,
    hinge_tau: float = DEFAULT_GATE_HINGE_TAU,
    gate_region_denoms: Optional[Mapping[str, float]] = None,
    min_region_px: int = DEFAULT_GATE_MIN_REGION_PX,
    microbatch_weight: float = 1.0,
    clean_mask_override: Optional[Any] = None,
) -> Dict[str, Any]:
    """Loss supervisi `DamageGateNet` WF #33/#34/#35 (FP32, 0 LPIPS).

    - `loss_mode="pixel_weighted"` (default, 100% bit-identik WF #33): WeightedBCE + SoftDice + TV.
    - `loss_mode="region_balanced"` (WF #34 opt-in): rata-rata BCE per region `(dmg, cln_nonline, cln_line)`
      dengan skip region `< min_region_px`, normalisasi opsional atas `gate_region_denoms`
      (`{"dmg_px", "cln_nl_px", "cln_ln_px"}`), hinge garis bersih `+ w_hinge * relu(prob - hinge_tau)^2`,
      skip `SoftDice` saat `w_dice == 0.0`, serta penskalaan `tv` oleh `microbatch_weight` saat
      `gate_region_denoms` diberikan.
    - `clean_mask_override` (WF #35 opt-in, default `None` = bit-identik WF #33/34): mask area bersih 3-kelas
      `(B, 1, h, w)` sehingga piksel `ignore` (`~dmg & ~cln`) berbobot `0` di BCE/hinge dan termask pada SoftDice
      (`prob_v = prob_f * (dmg + cln).clamp(0.0, 1.0)`) saat `w_dice > 0.0`.
    """
    import torch
    import torch.nn.functional as F

    mode_norm = str(loss_mode).strip().lower()
    if mode_norm not in VALID_GATE_LOSS_MODES:
        raise ValueError(f"loss_mode tidak valid: {loss_mode!r}. Pilihan valid: {VALID_GATE_LOSS_MODES}")

    wd = _validate_nonneg_float(w_dmg, "w_dmg")
    wc = _validate_nonneg_float(w_clean, "w_clean")
    wcl = _validate_nonneg_float(w_clean_line, "w_clean_line")
    wdice = _validate_nonneg_float(w_dice, "w_dice")
    wtv = _validate_nonneg_float(w_tv, "w_tv")
    whinge = _validate_nonneg_float(w_hinge, "w_hinge")
    htau = _validate_nonneg_float(hinge_tau, "hinge_tau")
    if htau > 1.0:
        raise ValueError(f"hinge_tau wajib dalam [0.0, 1.0], diterima: {hinge_tau!r}")
    if isinstance(min_region_px, (bool, np.bool_)) or not isinstance(min_region_px, (int, np.integer)):
        raise ValueError(f"min_region_px wajib int >= 1, diterima: {min_region_px!r}")
    min_px = int(min_region_px)
    if min_px < 1:
        raise ValueError(f"min_region_px wajib >= 1, diterima: {min_region_px!r}")
    mb_w = _validate_nonneg_float(microbatch_weight, "microbatch_weight")
    if mb_w <= 0.0:
        raise ValueError(f"microbatch_weight wajib > 0.0, diterima: {microbatch_weight!r}")

    parsed_denoms: Optional[Dict[str, float]] = None
    if gate_region_denoms is not None:
        if not isinstance(gate_region_denoms, Mapping):
            raise ValueError(f"gate_region_denoms wajib Mapping atau None, diterima: {type(gate_region_denoms).__name__}")
        parsed_denoms = {}
        for dk in ("dmg_px", "cln_nl_px", "cln_ln_px"):
            if dk not in gate_region_denoms:
                raise ValueError(f"gate_region_denoms wajib memuat kunci {dk!r}.")
            parsed_denoms[dk] = _validate_nonneg_float(gate_region_denoms[dk], f"gate_region_denoms[{dk!r}]")

    if not isinstance(gate_logits, torch.Tensor) or not isinstance(gate_prob, torch.Tensor):
        raise ValueError("gate_logits dan gate_prob wajib torch.Tensor.")
    if not isinstance(damaged_v2, torch.Tensor) or not isinstance(clean_line_v2, torch.Tensor):
        raise ValueError("damaged_v2 dan clean_line_v2 wajib torch.Tensor.")

    if gate_logits.ndim != 4 or int(gate_logits.shape[1]) != 1:
        raise ValueError(f"gate_logits wajib 4D (B, 1, H, W), diterima: {tuple(gate_logits.shape)}")
    if tuple(gate_prob.shape) != tuple(gate_logits.shape):
        raise ValueError(
            f"Shape gate_prob ({tuple(gate_prob.shape)}) tidak cocok dengan gate_logits ({tuple(gate_logits.shape)})."
        )
    b, _, h, w = gate_logits.shape
    if damaged_v2.ndim != 4 or int(damaged_v2.shape[0]) != int(b) or int(damaged_v2.shape[1]) != 1:
        raise ValueError(f"damaged_v2 wajib 4D (B={int(b)}, 1, h, w), diterima: {tuple(damaged_v2.shape)}")
    if clean_line_v2.ndim != 4 or int(clean_line_v2.shape[0]) != int(b) or int(clean_line_v2.shape[1]) != 1:
        raise ValueError(f"clean_line_v2 wajib 4D (B={int(b)}, 1, h, w), diterima: {tuple(clean_line_v2.shape)}")
    if clean_mask_override is not None:
        if not isinstance(clean_mask_override, torch.Tensor):
            raise ValueError("clean_mask_override wajib torch.Tensor atau None.")
        if (
            clean_mask_override.ndim != 4
            or int(clean_mask_override.shape[0]) != int(b)
            or int(clean_mask_override.shape[1]) != 1
        ):
            raise ValueError(
                f"clean_mask_override wajib 4D (B={int(b)}, 1, h, w), diterima: {tuple(clean_mask_override.shape)}"
            )

    dev = gate_logits.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        logits_f = gate_logits.float()
        prob_f = gate_prob.to(device=dev, dtype=torch.float32)
        dmg_f = damaged_v2.detach().to(device=dev, dtype=torch.float32)
        cln_line_f = clean_line_v2.detach().to(device=dev, dtype=torch.float32)

        _check_finite_tensor(logits_f, "gate_logits")
        _check_finite_tensor(prob_f, "gate_prob")
        _check_finite_tensor(dmg_f, "damaged_v2")
        _check_finite_tensor(cln_line_f, "clean_line_v2")

        if (int(dmg_f.shape[-2]), int(dmg_f.shape[-1])) != (int(h), int(w)):
            dmg_f = F.interpolate(dmg_f, size=(int(h), int(w)), mode="nearest")
        if (int(cln_line_f.shape[-2]), int(cln_line_f.shape[-1])) != (int(h), int(w)):
            cln_line_f = F.interpolate(cln_line_f, size=(int(h), int(w)), mode="nearest")

        dmg = (dmg_f > 0.5).to(dtype=torch.float32)
        if clean_mask_override is not None:
            override_f = clean_mask_override.detach().to(device=dev, dtype=torch.float32)
            _check_finite_tensor(override_f, "clean_mask_override")
            if (int(override_f.shape[-2]), int(override_f.shape[-1])) != (int(h), int(w)):
                override_f = F.interpolate(override_f, size=(int(h), int(w)), mode="nearest")
            cln = (override_f > 0.5).to(dtype=torch.float32) * (1.0 - dmg)
        else:
            cln = 1.0 - dmg
        cln_line = (cln_line_f > 0.5).to(dtype=torch.float32) * cln
        cln_nonline = cln - cln_line

        if mode_norm == "pixel_weighted":
            w_map = wd * dmg + wc * cln_nonline + wcl * cln_line
            w_sum = float(w_map.sum().item())
            if w_sum > 0.0:
                bce_map = F.binary_cross_entropy_with_logits(logits_f, dmg, reduction="none")
                bce = (bce_map * w_map).sum() / w_sum
            else:
                bce = logits_f.sum() * 0.0

            # Soft Dice pada gate_prob vs damaged_v2 (Laplace smoothing 1.0 -> aman & finite untuk semua-clean)
            if clean_mask_override is not None and wdice > 0.0:
                prob_v = prob_f * (dmg + cln).clamp(0.0, 1.0)
            else:
                prob_v = prob_f
            inter = (prob_v * dmg).sum(dim=(1, 2, 3))
            denom = prob_v.sum(dim=(1, 2, 3)) + dmg.sum(dim=(1, 2, 3))
            dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()

            # Total Variation halus pada gate_prob
            tv_h = torch.abs(prob_f[:, :, 1:, :] - prob_f[:, :, :-1, :]).mean() if int(h) > 1 else (prob_f.sum() * 0.0)
            tv_w = torch.abs(prob_f[:, :, :, 1:] - prob_f[:, :, :, :-1]).mean() if int(w) > 1 else (prob_f.sum() * 0.0)
            tv = 0.5 * (tv_h + tv_w)

            if whinge > 0.0:
                d_ln = parsed_denoms["cln_ln_px"] if parsed_denoms is not None else float(cln_line.sum().item())
                if d_ln >= float(min_px):
                    hinge_diff = F.relu(prob_f - htau)
                    hinge = ((hinge_diff * hinge_diff) * cln_line).sum() / d_ln
                else:
                    hinge = prob_f.sum() * 0.0
                total = bce + wdice * dice + wtv * tv + whinge * hinge
                _check_finite_tensor(total, "gate_loss_total")
                return {
                    "total": total,
                    "bce": bce,
                    "dice": dice,
                    "tv": tv,
                    "hinge": hinge,
                }

            total = bce + wdice * dice + wtv * tv
            _check_finite_tensor(total, "gate_loss_total")
            return {
                "total": total,
                "bce": bce,
                "dice": dice,
                "tv": tv,
            }

        # Mode WF #34: region_balanced
        d_dmg = parsed_denoms["dmg_px"] if parsed_denoms is not None else float(dmg.sum().item())
        d_nl = parsed_denoms["cln_nl_px"] if parsed_denoms is not None else float(cln_nonline.sum().item())
        d_ln = parsed_denoms["cln_ln_px"] if parsed_denoms is not None else float(cln_line.sum().item())

        bce_map = F.binary_cross_entropy_with_logits(logits_f, dmg, reduction="none")
        region_terms: List[torch.Tensor] = []
        active_w_sum = 0.0
        if d_dmg >= float(min_px) and wd > 0.0:
            region_terms.append(wd * ((bce_map * dmg).sum() / d_dmg))
            active_w_sum += wd
        if d_nl >= float(min_px) and wc > 0.0:
            region_terms.append(wc * ((bce_map * cln_nonline).sum() / d_nl))
            active_w_sum += wc
        if d_ln >= float(min_px) and wcl > 0.0:
            region_terms.append(wcl * ((bce_map * cln_line).sum() / d_ln))
            active_w_sum += wcl

        if region_terms and active_w_sum > 0.0:
            bce = sum(region_terms) / active_w_sum
        else:
            bce = logits_f.sum() * 0.0

        # Hinge piksel garis bersih: relu(prob - hinge_tau)^2 di cln_line (skip jika < min_region_px)
        if whinge > 0.0 and d_ln >= float(min_px):
            hinge_diff = F.relu(prob_f - htau)
            hinge = ((hinge_diff * hinge_diff) * cln_line).sum() / d_ln
        else:
            hinge = prob_f.sum() * 0.0

        # SoftDice diskip saat w_dice == 0.0
        if wdice == 0.0:
            dice = prob_f.sum() * 0.0
        else:
            prob_v = (prob_f * (dmg + cln).clamp(0.0, 1.0)) if clean_mask_override is not None else prob_f
            inter = (prob_v * dmg).sum(dim=(1, 2, 3))
            denom = prob_v.sum(dim=(1, 2, 3)) + dmg.sum(dim=(1, 2, 3))
            dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
            if parsed_denoms is not None:
                dice = dice * mb_w

        tv_h = torch.abs(prob_f[:, :, 1:, :] - prob_f[:, :, :-1, :]).mean() if int(h) > 1 else (prob_f.sum() * 0.0)
        tv_w = torch.abs(prob_f[:, :, :, 1:] - prob_f[:, :, :, :-1]).mean() if int(w) > 1 else (prob_f.sum() * 0.0)
        tv = 0.5 * (tv_h + tv_w)
        if parsed_denoms is not None:
            tv = tv * mb_w

        total = bce + wdice * dice + wtv * tv + whinge * hinge
        _check_finite_tensor(total, "gate_loss_total")

    return {
        "total": total,
        "bce": bce,
        "dice": dice,
        "tv": tv,
        "hinge": hinge,
    }


def compute_delta_flow_clean_reg(
    delta_flow: Any,
    clean_v2: Any,
    clean_line_v2: Optional[Any] = None,
    *,
    w_line_mult: float = DEFAULT_W_DELTA_CLEAN_LINE_MULT,
) -> Any:
    """Regularisasi L2 langsung pada `delta_flow` di area bersih `clean_v2` (bukan `g * delta_flow`).

    Piksel `clean_line_v2` diberi pengali `w_line_mult` untuk menjaga ketajaman garis tipis.
    """
    import torch
    import torch.nn.functional as F

    wlm = _validate_nonneg_float(w_line_mult, "w_line_mult")

    if not isinstance(delta_flow, torch.Tensor) or not isinstance(clean_v2, torch.Tensor):
        raise ValueError("delta_flow dan clean_v2 wajib torch.Tensor.")
    if delta_flow.ndim != 4 or int(delta_flow.shape[1]) not in (2, 4):
        raise ValueError(f"delta_flow wajib 4D (B, 2|4, H, W), diterima: {tuple(delta_flow.shape)}")
    b, _, h, w = delta_flow.shape
    if clean_v2.ndim != 4 or int(clean_v2.shape[0]) != int(b) or int(clean_v2.shape[1]) != 1:
        raise ValueError(f"clean_v2 wajib 4D (B={int(b)}, 1, h, w), diterima: {tuple(clean_v2.shape)}")
    if clean_line_v2 is not None:
        if not isinstance(clean_line_v2, torch.Tensor):
            raise ValueError("clean_line_v2 wajib torch.Tensor atau None.")
        if clean_line_v2.ndim != 4 or int(clean_line_v2.shape[0]) != int(b) or int(clean_line_v2.shape[1]) != 1:
            raise ValueError(f"clean_line_v2 wajib 4D (B={int(b)}, 1, h, w), diterima: {tuple(clean_line_v2.shape)}")

    dev = delta_flow.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        df = delta_flow.float()
        cln_f = clean_v2.detach().to(device=dev, dtype=torch.float32)
        _check_finite_tensor(df, "delta_flow")
        _check_finite_tensor(cln_f, "clean_v2")

        if (int(cln_f.shape[-2]), int(cln_f.shape[-1])) != (int(h), int(w)):
            cln_f = F.interpolate(cln_f, size=(int(h), int(w)), mode="nearest")
        cln = (cln_f > 0.5).to(dtype=torch.float32)

        cln_sum = float(cln.sum().item())
        if cln_sum <= 0.0:
            return df.sum() * 0.0

        if clean_line_v2 is not None:
            clnl_f = clean_line_v2.detach().to(device=dev, dtype=torch.float32)
            _check_finite_tensor(clnl_f, "clean_line_v2")
            if (int(clnl_f.shape[-2]), int(clnl_f.shape[-1])) != (int(h), int(w)):
                clnl_f = F.interpolate(clnl_f, size=(int(h), int(w)), mode="nearest")
            clnl = (clnl_f > 0.5).to(dtype=torch.float32) * cln
            weight = (cln - clnl) + wlm * clnl
        else:
            weight = cln

        per_px_l2 = (df * df).mean(dim=1, keepdim=True)
        reg = (per_px_l2 * weight).sum() / cln_sum
        _check_finite_tensor(reg, "delta_flow_clean_reg")
        return reg


def compute_mask_clean_reg(
    delta_mask_logit: Any,
    clean_v2: Any,
    *,
    w_tv: float = 0.0,
) -> Any:
    """Regularisasi L2 pada `delta_mask_logit` di area bersih `clean_v2` (+ TV opsional, FP32)."""
    import torch
    import torch.nn.functional as F

    wtv = _validate_nonneg_float(w_tv, "w_tv")

    if not isinstance(delta_mask_logit, torch.Tensor) or not isinstance(clean_v2, torch.Tensor):
        raise ValueError("delta_mask_logit dan clean_v2 wajib torch.Tensor.")
    if delta_mask_logit.ndim != 4 or int(delta_mask_logit.shape[1]) != 1:
        raise ValueError(
            f"delta_mask_logit wajib 4D (B, 1, H, W), diterima: {tuple(delta_mask_logit.shape)}"
        )
    b, _, h, w = delta_mask_logit.shape
    if int(b) <= 0 or int(h) <= 0 or int(w) <= 0:
        raise ValueError(
            f"delta_mask_logit wajib memiliki dimensi positif, diterima: {tuple(delta_mask_logit.shape)}"
        )
    if (
        clean_v2.ndim != 4
        or int(clean_v2.shape[0]) != int(b)
        or int(clean_v2.shape[1]) != 1
        or int(clean_v2.shape[2]) <= 0
        or int(clean_v2.shape[3]) <= 0
    ):
        raise ValueError(
            f"clean_v2 wajib 4D (B={int(b)}, 1, h, w) berdimensi positif, diterima: {tuple(clean_v2.shape)}"
        )

    dev = delta_mask_logit.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        dm = delta_mask_logit.float()
        cln_f = clean_v2.detach().to(device=dev, dtype=torch.float32)
        _check_finite_tensor(dm, "delta_mask_logit")
        _check_finite_tensor(cln_f, "clean_v2")

        if (int(cln_f.shape[-2]), int(cln_f.shape[-1])) != (int(h), int(w)):
            cln_f = F.interpolate(cln_f, size=(int(h), int(w)), mode="nearest")
        cln = (cln_f > 0.5).to(dtype=torch.float32)

        cln_sum = float(cln.sum().item())
        if cln_sum > 0.0:
            reg = ((dm * dm) * cln).sum() / cln_sum
        else:
            reg = dm.sum() * 0.0

        if wtv > 0.0:
            tv_h = (
                torch.abs(dm[:, :, 1:, :] - dm[:, :, :-1, :]).mean()
                if int(h) > 1
                else (dm.sum() * 0.0)
            )
            tv_w = (
                torch.abs(dm[:, :, :, 1:] - dm[:, :, :, :-1]).mean()
                if int(w) > 1
                else (dm.sum() * 0.0)
            )
            tv = 0.5 * (tv_h + tv_w)
            reg = reg + wtv * tv

        _check_finite_tensor(reg, "mask_clean_reg")
        return reg


def compute_grad_norm_ratio_and_cosine(
    loss_a: Any,
    loss_b: Any,
    params: Iterable[Any],
    *,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Hitung rasio norma gradien `||g_b|| / (||g_a|| + eps)` & cosine similarity antara 2 loss (diagnostik WF #30)."""
    import torch

    plist = [p for p in params if p.requires_grad]
    if not plist:
        return {"norm_a": 0.0, "norm_b": 0.0, "norm_ratio_b_over_a": 0.0, "cosine_sim": 0.0}

    ga = torch.autograd.grad(loss_a, plist, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss_b, plist, retain_graph=True, allow_unused=True)

    dot = 0.0
    sq_a = 0.0
    sq_b = 0.0
    for xa, xb in zip(ga, gb):
        fa = xa.detach().float().reshape(-1) if xa is not None else None
        fb = xb.detach().float().reshape(-1) if xb is not None else None
        if fa is not None:
            sq_a += float(torch.dot(fa, fa).item())
        if fb is not None:
            sq_b += float(torch.dot(fb, fb).item())
        if fa is not None and fb is not None:
            dot += float(torch.dot(fa, fb).item())

    norm_a = math.sqrt(max(0.0, sq_a))
    norm_b = math.sqrt(max(0.0, sq_b))
    ratio = norm_b / (norm_a + float(eps)) if norm_a > 0.0 else 0.0
    cos = dot / (norm_a * norm_b + float(eps)) if (norm_a > 0.0 and norm_b > 0.0) else 0.0
    return {
        "norm_a": float(norm_a),
        "norm_b": float(norm_b),
        "norm_ratio_b_over_a": float(ratio),
        "cosine_sim": float(cos),
    }


__all__ = [
    "WF30_PLAN_DIGEST_PREFIX",
    "DEFAULT_W_CHARB",
    "DEFAULT_W_LAP",
    "DEFAULT_W_SOBEL",
    "DEFAULT_W_DISTS",
    "DEFAULT_W_CLEAN_ANCHOR",
    "DEFAULT_W_CLEAN_FLOW_ANCHOR",
    "DEFAULT_W_TEACHER_FLOW",
    "DEFAULT_W_VIS_BCE",
    "DEFAULT_W_GATE_DMG",
    "DEFAULT_W_GATE_CLEAN",
    "DEFAULT_W_GATE_CLEAN_LINE",
    "DEFAULT_W_GATE_DICE",
    "DEFAULT_W_GATE_TV",
    "DEFAULT_W_GATE_HINGE",
    "DEFAULT_GATE_HINGE_TAU",
    "DEFAULT_GATE_MIN_REGION_PX",
    "VALID_GATE_LOSS_MODES",
    "DEFAULT_W_DELTA_CLEAN_LINE_MULT",
    "DEFAULT_CHARB_EPS",
    "DEFAULT_SOBEL_SCALES",
    "DEFAULT_LAP_LEVELS",
    "DEFAULT_VIS_HEAD_WEIGHTS",
    "VALID_DISTS_BACKENDS",
    "compute_effective_batch_valid_denoms",
    "apply_anime_v3_augmentation",
    "charbonnier_loss",
    "laplacian_pyramid_loss",
    "multi_scale_sobel_edge_loss",
    "build_dists_loss_fn",
    "compute_anime_v3_losses",
    "compute_gate_loss",
    "compute_delta_flow_clean_reg",
    "compute_mask_clean_reg",
    "compute_grad_norm_ratio_and_cosine",
]
