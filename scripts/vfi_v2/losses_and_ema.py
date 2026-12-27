"""
Stage 07 v2 — loss, optimizer, dan EMA.

  L = Charbonnier(pred, gt) + w_lap * MultiScaleLaplacianL1(pred, gt) + lambda_dists * DISTS(pred, gt)

  * Tanpa anchor C4 (sengaja tidak ada suku anchor).
  * spatial_weight opsional ([B,1,H,W] atau [B,H,W], non-negatif) memboboti Charbonnier
    dan tiap pita Laplacian; bobot dinormalisasi per sampel ke rerata 1 sehingga skala
    loss sebanding dengan versi tanpa bobot. DISTS tidak diboboti.
  * AdamW tanpa weight decay untuk parameter 1-D (ndim < 2: bias, norm, beta, dll.).
  * ModelEMA dengan peluruhan opsional ber-warmup (tau).
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps2 = float(eps) ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        err = torch.sqrt((pred - target) ** 2 + self.eps2)
        if weight is None:
            return err.mean()
        return (err * weight).mean()


def normalize_spatial_weight(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """w / mean_{H,W}(w) per sampel (pembagi di-clamp ke eps). w: [B,1,H,W]."""
    return w / w.mean(dim=(-2, -1), keepdim=True).clamp_min(eps)


def prepare_spatial_weight(weight: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """Validasi dan ubah ke [B,1,H,W] float ternormalisasi (rerata 1 per sampel)."""
    if not torch.is_tensor(weight):
        raise TypeError("spatial_weight harus torch.Tensor")
    w = weight
    if w.dim() == 3:
        w = w.unsqueeze(1)
    if w.dim() != 4 or w.shape[1] != 1:
        raise ValueError(f"spatial_weight harus [B,1,H,W] atau [B,H,W], didapat {tuple(weight.shape)}")
    if w.shape[0] != pred.shape[0] or w.shape[-2:] != pred.shape[-2:]:
        raise ValueError(f"spatial_weight {tuple(w.shape)} tidak cocok dengan pred {tuple(pred.shape)}")
    w = w.to(device=pred.device, dtype=pred.dtype)
    if not bool(torch.isfinite(w).all()):
        raise ValueError("spatial_weight berisi NaN/inf")
    if bool((w < 0).any()):
        raise ValueError("spatial_weight harus non-negatif")
    return normalize_spatial_weight(w)


def _gaussian_kernel_1d(k: int = 5, sigma: float = 1.0, device=None, dtype=torch.float32) -> torch.Tensor:
    ax = torch.arange(k, device=device, dtype=dtype) - (k - 1) / 2.0
    g = torch.exp(-(ax * ax) / (2.0 * sigma * sigma))
    return g / g.sum()


def gaussian_blur(x: torch.Tensor, k: int = 5, sigma: float = 1.0) -> torch.Tensor:
    """Blur Gaussian separabel per-kanal dengan reflect padding."""
    c = x.shape[1]
    g = _gaussian_kernel_1d(k, sigma, device=x.device, dtype=x.dtype)
    kh = g.view(1, 1, 1, k).repeat(c, 1, 1, 1)
    kv = g.view(1, 1, k, 1).repeat(c, 1, 1, 1)
    p = k // 2
    y = F.pad(x, (p, p, 0, 0), mode="reflect")
    y = F.conv2d(y, kh, groups=c)
    y = F.pad(y, (0, 0, p, p), mode="reflect")
    return F.conv2d(y, kv, groups=c)


def laplacian_bands(x: torch.Tensor, levels: int) -> List[torch.Tensor]:
    """Piramida Laplacian: `levels` pita detail + 1 residu low-pass."""
    bands: List[torch.Tensor] = []
    cur = x
    for _ in range(levels):
        blur = gaussian_blur(cur)
        down = blur[:, :, ::2, ::2]
        up = F.interpolate(down, size=cur.shape[-2:], mode="bilinear", align_corners=False)
        bands.append(cur - up)
        cur = down
    bands.append(cur)
    return bands


class MultiScaleLaplacianL1(nn.Module):
    def __init__(self, levels: int = 3, weights: Optional[Sequence[float]] = None) -> None:
        super().__init__()
        self.levels = int(levels)
        if weights is None:
            weights = [1.0] * (self.levels + 1)
        if len(weights) != self.levels + 1:
            raise ValueError("weights harus berpanjang levels+1")
        self.weights = [float(w) for w in weights]

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """weight: None atau [B,1,H,W] ternormalisasi; di-resize "area" ke tiap pita lalu
        dinormalisasi ulang ke rerata 1 per sampel."""
        bp = laplacian_bands(pred, self.levels)
        bt = laplacian_bands(target, self.levels)
        loss = pred.new_zeros(())
        for w, a, b in zip(self.weights, bp, bt):
            if weight is None:
                loss = loss + w * F.l1_loss(a, b)
            else:
                wb = weight
                if wb.shape[-2:] != a.shape[-2:]:
                    wb = normalize_spatial_weight(F.interpolate(weight, size=a.shape[-2:], mode="area"))
                loss = loss + w * ((a - b).abs() * wb).mean()
        return loss


class VFILoss(nn.Module):
    """Charbonnier + Laplacian L1 + lambda_dists * DISTSMetric (tanpa anchor)."""

    def __init__(
        self,
        dists_metric: nn.Module,
        lambda_dists: float,
        lap_weight: float = 1.0,
        lap_levels: int = 3,
        charb_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        if lambda_dists is None:
            raise ValueError("lambda_dists wajib eksplisit (tidak ada default)")
        self.dists = dists_metric
        self.lambda_dists = float(lambda_dists)
        self.lap_weight = float(lap_weight)
        self.charb = CharbonnierLoss(charb_eps)
        self.lap = MultiScaleLaplacianL1(lap_levels)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        spatial_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """spatial_weight None = perilaku lama. Bila diisi, memboboti Charbonnier dan
        Laplacian (lihat docstring modul); DISTS tetap tanpa bobot."""
        w = None if spatial_weight is None else prepare_spatial_weight(spatial_weight, pred)
        l_char = self.charb(pred, target, w)
        l_lap = self.lap(pred, target, w)
        l_dists = self.dists(pred, target, require_grad=True)
        total = l_char + self.lap_weight * l_lap + self.lambda_dists * l_dists
        parts = {
            "charb": float(l_char.detach()),
            "lap": float(l_lap.detach()),
            "dists": float(l_dists.detach()),
            "total": float(total.detach()),
        }
        return total, parts


def build_adamw_no_decay_1d(
    model: nn.Module,
    lr: float,
    weight_decay: float = 1e-4,
    betas: Tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    """AdamW dengan weight decay hanya pada parameter ndim >= 2 (trainable saja)."""
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 else decay).append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if not groups:
        raise ValueError("tidak ada parameter trainable")
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


class ModelEMA:
    """Exponential moving average bobot model. `tau>0` memberi warmup: d = decay*(1-exp(-n/tau))."""

    def __init__(self, model: nn.Module, decay: float = 0.999, tau: float = 2000.0) -> None:
        self.decay = float(decay)
        self.tau = float(tau)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def _d(self) -> float:
        if self.tau <= 0:
            return self.decay
        return self.decay * (1.0 - math.exp(-self.updates / self.tau))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self._d()
        for (_, e), (_, m) in zip(self.ema.state_dict().items(), model.state_dict().items()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1.0 - d)
            else:
                e.copy_(m)

    def state_dict(self) -> dict:
        return {"ema": self.ema.state_dict(), "updates": self.updates}

    def load_state_dict(self, sd: dict) -> None:
        self.ema.load_state_dict(sd["ema"])
        self.updates = int(sd["updates"])
