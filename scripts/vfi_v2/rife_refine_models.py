"""
Stage 05 v2 — RifeFrozenWithRefineNet.

Komposisi: IFNet_HDv3 beku (pretrained RIFE) + Contextnet/Unet residual dari
`model/refine.py` dengan inisialisasi nol pada konvolusi keluaran Unet.

Invarian:
  * step-0 identik: unet.conv.weight == 0 dan bias == 0 => res == 0
    => output == clamp(base_merged, 0, 1) bit-exact terhadap RIFE dasar.
  * IFNet tidak pernah menerima gradien (requires_grad=False, eval()).
  * `timestep` dinamis: float skalar, tensor [B], atau tensor [B,1,1,1].
  * Tidak ada akses ground-truth; input hanya (img0, img1, t).

Varian skala (sama dengan run_stage_a_gate.py):
  * "1.0": scale_list=[16,8,4,2,1], pad=128
  * "0.5": scale_list=[32,16,8,4,2], pad=256
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.refine import Contextnet, Unet  # noqa: E402
from model.warplayer import warp as rife_warp  # noqa: E402

SCALE_10_LIST = (16.0, 8.0, 4.0, 2.0, 1.0)
SCALE_05_LIST = (32.0, 16.0, 8.0, 4.0, 2.0)
PAD_FACTOR_10 = 128
PAD_FACTOR_05 = 256
VRAM_BUDGET_MIB = 8192.0

_SCALE_TABLE = {
    "1.0": (SCALE_10_LIST, PAD_FACTOR_10),
    "0.5": (SCALE_05_LIST, PAD_FACTOR_05),
}


def pad_to_factor(x: torch.Tensor, factor: int) -> tuple[torch.Tensor, int, int]:
    """Replicate-pad [B,C,H,W] ke kelipatan `factor`; identik dengan scripts/config.pad_tensor_to_factor."""
    h, w = x.shape[-2:]
    ph = (factor - h % factor) % factor
    pw = (factor - w % factor) % factor
    if ph == 0 and pw == 0:
        return x, h, w
    return F.pad(x, (0, pw, 0, ph), mode="replicate"), h, w


def _timestep_tensor(t: Union[float, torch.Tensor], b: int, device, dtype) -> torch.Tensor:
    """Normalisasi timestep ke [B,1,1,1] agar IFNet.repeat() bekerja untuk setiap sampel."""
    if torch.is_tensor(t):
        tt = t.to(device=device, dtype=dtype).reshape(-1)
        if tt.numel() == 1:
            tt = tt.expand(b)
        if tt.numel() != b:
            raise ValueError(f"timestep numel {tt.numel()} tidak cocok dengan batch {b}")
    else:
        tt = torch.full((b,), float(t), device=device, dtype=dtype)
    if bool(((tt < 0.0) | (tt > 1.0)).any()):
        raise ValueError("timestep harus berada di [0, 1]")
    return tt.view(b, 1, 1, 1)


class RifeFrozenWithRefineNet(nn.Module):
    """Frozen IFNet (RIFE) + zero-init Contextnet/Unet residual refinement."""

    def __init__(self, flownet: nn.Module, scale: Union[str, float] = "0.5") -> None:
        super().__init__()
        key = "1.0" if str(scale) in ("1.0", "1") else "0.5" if str(scale) == "0.5" else None
        if key is None:
            raise ValueError(f"scale harus '1.0' atau '0.5', dapat: {scale!r}")
        self.scale_tag = key
        self.scale_list, self.pad_factor = _SCALE_TABLE[key]

        self.flownet = flownet
        for p in self.flownet.parameters():
            p.requires_grad_(False)
        self.flownet.eval()

        self.contextnet = Contextnet()
        self.unet = Unet()
        nn.init.zeros_(self.unet.conv.weight)
        nn.init.zeros_(self.unet.conv.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.flownet.eval()  # IFNet beku selalu eval
        return self

    def forward(self, img0: torch.Tensor, img1: torch.Tensor, timestep: Union[float, torch.Tensor] = 0.5) -> torch.Tensor:
        if img0.ndim != 4 or img0.shape != img1.shape or img0.shape[1] != 3:
            raise ValueError(f"Expected [B,3,H,W] sama bentuk, dapat {tuple(img0.shape)} vs {tuple(img1.shape)}")
        b = img0.shape[0]
        t = _timestep_tensor(timestep, b, img0.device, img0.dtype)

        a, h, w = pad_to_factor(img0, self.pad_factor)
        c, _, _ = pad_to_factor(img1, self.pad_factor)

        with torch.no_grad():
            flow_list, mask_logit, merged = self.flownet(
                torch.cat([a, c], dim=1), timestep=t, scale_list=list(self.scale_list)
            )
            flow = flow_list[4].detach()
            mask = torch.sigmoid(mask_logit).detach()
            base = merged[4].detach()
            warped0 = rife_warp(a, flow[:, :2]).detach()
            warped1 = rife_warp(c, flow[:, 2:4]).detach()

        c0 = self.contextnet(a, flow[:, :2])
        c1 = self.contextnet(c, flow[:, 2:4])
        tmp = self.unet(a, c, warped0, warped1, mask, flow, c0, c1)
        res = tmp[:, :3] * 2.0 - 1.0
        out = torch.clamp(base + res, 0.0, 1.0)
        return out[:, :, :h, :w]

    @torch.no_grad()
    def base_only(self, img0: torch.Tensor, img1: torch.Tensor, timestep: Union[float, torch.Tensor] = 0.5) -> torch.Tensor:
        """Keluaran RIFE dasar (tanpa residual) untuk uji step-0 dan telemetri."""
        b = img0.shape[0]
        t = _timestep_tensor(timestep, b, img0.device, img0.dtype)
        a, h, w = pad_to_factor(img0, self.pad_factor)
        c, _, _ = pad_to_factor(img1, self.pad_factor)
        _, _, merged = self.flownet(torch.cat([a, c], dim=1), timestep=t, scale_list=list(self.scale_list))
        return torch.clamp(merged[4], 0.0, 1.0)[:, :, :h, :w]


def load_rife_flownet(ckpt_dir: Union[str, Path], device: Union[str, torch.device] = "cpu") -> nn.Module:
    """Muat IFNet dari checkpoint RIFE (runtime saja; tidak dipanggil oleh smoke test)."""
    from model.RIFE_HDv3 import Model  # import lazy: berat dan butuh checkpoint

    m = Model()
    m.load_model(str(ckpt_dir), -1)
    flownet = m.flownet
    if hasattr(flownet, "module"):  # lepas DDP wrapper bila ada
        flownet = flownet.module
    return flownet.to(device).eval()


def param_memory_mib(module: nn.Module, trainable_only: bool = False) -> float:
    total = 0
    for p in module.parameters():
        if trainable_only and not p.requires_grad:
            continue
        total += p.numel() * p.element_size()
    return total / float(1 << 20)


def count_params(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))


def check_flownet_frozen(model: RifeFrozenWithRefineNet) -> dict:
    """Telemetri: IFNet tidak boleh punya parameter trainable atau gradien."""
    trainable = [n for n, p in model.flownet.named_parameters() if p.requires_grad]
    grads = [p.grad for p in model.flownet.parameters() if p.grad is not None]
    return {
        "flownet_trainable_params": len(trainable),
        "ifnet_all_grads_none": len(grads) == 0,
        "flownet_mode_eval": not model.flownet.training,
    }


def unet_zero_init_ok(model: RifeFrozenWithRefineNet) -> bool:
    return bool(
        torch.all(model.unet.conv.weight == 0).item() and torch.all(model.unet.conv.bias == 0).item()
    )
