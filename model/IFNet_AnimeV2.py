"""
model/IFNet_AnimeV2.py — Arsitektur Milestone 2 (Paket 2A / #300):
Pembungkus 1-pass atas `IFNet` beku (`model/IFNet_HDv3.py` tidak diubah) dengan modul
`OccMaskRefiner` 2-skala ringan (~60K–180K param, murni `M_occ`, 0 sintesis RGB, zero-init).

Invarian kunci:
  - `torch_on_import=False`: tidak mengimpor `torch` saat impor modul (PEP 562 lazy `__getattr__`).
  - `0` statement `assert` produksi (memakai `ValueError`/`RuntimeError` eksplisit).
  - Tanpa kanal skalar `timestep` mentah pada `OccMaskRefiner`; memakai asimetri flow invarian-`t`
    bebas-pembagian `|(1 - t) * F_{t->0} + t * F_{t->1}|`.
  - Peta validitas *in-bounds* (`valid_0`, `valid_1`) dihitung terhadap dimensi `(H, W)` asli
    (`orig_hw`) sebelum padding `128`/`256`, bukan `(ph, pw)` ter-pad.
  - Step-0 bit-parity `max |merged_v2 - merged_base| <= 1e-6` berkat zero-init lapisan akhir.
  - Checkpoint hanya menyimpan tipe primitif Python + CPU Tensor agar lulus `weights_only=True`.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

SCHEMA_VERSION = "ifnet_anime_v2_ckpt_v1"
ARCH_NAME = "ifnet_anime_v2"

SCALE_10_LIST: Tuple[int, ...] = (16, 8, 4, 2, 1)
SCALE_05_LIST: Tuple[int, ...] = (32, 16, 8, 4, 2)
PAD_FACTOR_10 = 128
PAD_FACTOR_05 = 256

ALLOWED_BACKBONE_TRAINING_ONLY_PREFIXES: Tuple[str, ...] = ("teacher.", "caltime.")

DEFAULT_ARCH_CONFIG: Dict[str, Any] = {
    "mid_channels": 48,
    "dilations": [1, 2, 4, 8],
    "fullres_channels": 12,
    "use_fullres_skip": True,
    "use_flow_geom": True,
    "delta_clamp": 6.0,
}

_NN_CLASSES_CACHE: Optional[Tuple[Any, Any]] = None


def normalize_arch_config(arch_config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Validasi dan normalisasi `arch_config` menjadi kamus tipe primitif murni (`weights_only=True`)."""
    cfg = dict(DEFAULT_ARCH_CONFIG)
    if arch_config is not None:
        unknown = sorted(set(arch_config.keys()) - set(DEFAULT_ARCH_CONFIG.keys()))
        if unknown:
            raise ValueError(f"Kunci arch_config tidak dikenal: {unknown}")
        cfg.update(arch_config)

    mid_channels = int(cfg["mid_channels"])
    fullres_channels = int(cfg["fullres_channels"])
    dilations = [int(d) for d in cfg["dilations"]]
    use_fullres_skip = bool(cfg["use_fullres_skip"])
    use_flow_geom = bool(cfg["use_flow_geom"])
    delta_clamp = float(cfg["delta_clamp"])

    if mid_channels < 8 or mid_channels > 128:
        raise ValueError(f"mid_channels harus dalam [8, 128], diterima: {mid_channels}")
    if fullres_channels < 4 or fullres_channels > 64:
        raise ValueError(f"fullres_channels harus dalam [4, 64], diterima: {fullres_channels}")
    if not dilations or any(d < 1 for d in dilations):
        raise ValueError(f"dilations harus list bilangan bulat >= 1, diterima: {dilations}")
    if delta_clamp <= 0.0 or not np.isfinite(delta_clamp):
        raise ValueError(f"delta_clamp harus > 0 dan finite, diterima: {delta_clamp}")

    return {
        "mid_channels": mid_channels,
        "dilations": dilations,
        "fullres_channels": fullres_channels,
        "use_fullres_skip": use_fullres_skip,
        "use_flow_geom": use_flow_geom,
        "delta_clamp": delta_clamp,
    }


def _validate_primitive_tree(obj: Any, path: str = "root") -> Any:
    """Pastikan seluruh metadata checkpoint hanya berisi tipe primitif aman `weights_only=True`."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_validate_primitive_tree(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Kunci metadata {path} harus str, diterima: {type(k).__name__}")
            out[k] = _validate_primitive_tree(v, f"{path}.{k}")
        return out
    raise TypeError(
        f"Metadata checkpoint tidak aman untuk weights_only=True pada {path}: tipe {type(obj).__name__}"
    )


def sha256_file(path: Path) -> str:
    """Hitung SHA-256 berkas secara streaming."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonicalize_device(dev: Any) -> Any:
    """Kanonikalisasi `torch.device('cuda')` tanpa indeks ke `cuda:<idx>` agar perbandingan stabil."""
    import torch

    d = dev if isinstance(dev, torch.device) else torch.device(dev)
    if d.type == "cuda" and d.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return d


def _sync_warplayer_device(target_device: Any) -> None:
    """Sinkronkan `model.warplayer.device` & bersihkan grid cache hanya bila device kanonik berubah."""
    from model import warplayer

    target_canon = _canonicalize_device(target_device)
    current_dev = getattr(warplayer, "device", None)
    current_canon = _canonicalize_device(current_dev) if current_dev is not None else None
    if current_canon != target_canon:
        warplayer.device = target_canon
        warplayer.backwarp_tenGrid.clear()


def _build_nn_classes() -> Tuple[Any, Any]:
    """Bangun dan cache kelas `OccMaskRefiner` dan `IFNetAnimeV2` secara lazy (zero top-level torch import)."""
    global _NN_CLASSES_CACHE
    if _NN_CLASSES_CACHE is not None:
        return _NN_CLASSES_CACHE

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from model.IFNet_HDv3 import IFNet
    from model.warplayer import warp

    class _DilatedResBlock(nn.Module):
        def __init__(self, channels: int, dilation: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                padding=int(dilation),
                dilation=int(dilation),
                bias=True,
            )
            self.conv2 = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=True)
            self.beta = nn.Parameter(torch.ones((1, channels, 1, 1)))
            self.act = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act(self.conv1(x))
            h = self.conv2(h)
            return self.act(x + h * self.beta)

    class OccMaskRefiner(nn.Module):
        """
        Head 2-skala ringan (~60K–180K param) pasca-warp akhir untuk memprediksi residual logit mask `Δmask`.
        - Cabang utama skala 1/2 dengan konvolusi berdilasi (`dilations=[1,2,4,8]`, jangkauan halo 8–32 px).
        - Cabang tepi tipis skala 1/1 (opsional via `use_fullres_skip`).
        - Tanpa kanal skalar `timestep` mentah; lapisan output diinisialisasi nol (`weight=0, bias=0`).
        """

        BASE_INPUT_CHANNELS = 41
        FLOW_GEOM_CHANNELS = 4

        def __init__(self, arch_config: Optional[Mapping[str, Any]] = None) -> None:
            super().__init__()
            self.arch_config = normalize_arch_config(arch_config)
            self.use_fullres_skip = bool(self.arch_config["use_fullres_skip"])
            self.use_flow_geom = bool(self.arch_config["use_flow_geom"])
            self.delta_clamp = float(self.arch_config["delta_clamp"])
            self.mid_channels = int(self.arch_config["mid_channels"])
            self.fullres_channels = int(self.arch_config["fullres_channels"])
            self.dilations = list(self.arch_config["dilations"])

            self.in_channels = self.BASE_INPUT_CHANNELS + (
                self.FLOW_GEOM_CHANNELS if self.use_flow_geom else 0
            )

            # Cabang utama skala 1/2 berdilasi (menjangkau cincin halo 8-32 px di 1080p)
            self.down_conv = nn.Sequential(
                nn.Conv2d(self.in_channels, self.mid_channels, kernel_size=3, stride=2, padding=1, bias=True),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.dilated_blocks = nn.Sequential(
                *[_DilatedResBlock(self.mid_channels, d) for d in self.dilations]
            )
            self.up_proj = nn.Sequential(
                nn.Conv2d(self.mid_channels, 16, kernel_size=3, stride=1, padding=1, bias=True),
                nn.LeakyReLU(0.2, inplace=True),
            )

            # Cabang tepi tipis skala 1/1 (opsional untuk menjaga garis tipis 1-2 px)
            if self.use_fullres_skip:
                self.fullres_branch = nn.Sequential(
                    nn.Conv2d(self.in_channels, self.fullres_channels, kernel_size=3, stride=1, padding=1, bias=True),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv2d(self.fullres_channels, self.fullres_channels, kernel_size=3, stride=1, padding=1, bias=True),
                    nn.LeakyReLU(0.2, inplace=True),
                )
                fuse_in = 16 + self.fullres_channels
            else:
                self.fullres_branch = None
                fuse_in = 16

            self.fuse = nn.Sequential(
                nn.Conv2d(fuse_in, 16, kernel_size=3, stride=1, padding=1, bias=True),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.out_conv = nn.Conv2d(16, 1, kernel_size=1, stride=1, padding=0, bias=True)
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)

            # Kernel Sobel beku untuk fitur beda tepi W0 vs W1 (tanpa parameter latih)
            sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
            sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32)
            self.register_buffer("_sobel_x", sx.view(1, 1, 3, 3), persistent=False)
            self.register_buffer("_sobel_y", sy.view(1, 1, 3, 3), persistent=False)

        def _sobel_mag(self, rgb: torch.Tensor) -> torch.Tensor:
            orig_dtype = rgb.dtype
            with torch.amp.autocast(device_type=rgb.device.type, enabled=False):
                rgb_f = rgb.float()
                gray = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
                kx = self._sobel_x.to(device=gray.device, dtype=torch.float32)
                ky = self._sobel_y.to(device=gray.device, dtype=torch.float32)
                gp = F.pad(gray, (1, 1, 1, 1), mode="replicate")
                gx = F.conv2d(gp, kx)
                gy = F.conv2d(gp, ky)
                mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            return mag.to(dtype=orig_dtype)

        @staticmethod
        def _flow_geometry(flow_2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """Hitung divergensi `div(F)` dan magnitudo gradien `||grad F||` dalam float32 agar aman fp16 AMP."""
            orig_dtype = flow_2.dtype
            with torch.amp.autocast(device_type=flow_2.device.type, enabled=False):
                f = flow_2.float()
                fx = f[:, 0:1]
                fy = f[:, 1:2]
                fx_p = F.pad(fx, (1, 1, 1, 1), mode="replicate")
                fy_p = F.pad(fy, (1, 1, 1, 1), mode="replicate")
                dfx_dx = 0.5 * (fx_p[:, :, 1:-1, 2:] - fx_p[:, :, 1:-1, :-2])
                dfx_dy = 0.5 * (fx_p[:, :, 2:, 1:-1] - fx_p[:, :, :-2, 1:-1])
                dfy_dx = 0.5 * (fy_p[:, :, 1:-1, 2:] - fy_p[:, :, 1:-1, :-2])
                dfy_dy = 0.5 * (fy_p[:, :, 2:, 1:-1] - fy_p[:, :, :-2, 1:-1])
                div = torch.clamp((dfx_dx + dfy_dy) / 8.0, -4.0, 4.0)
                grad_mag = torch.clamp(
                    torch.sqrt(dfx_dx * dfx_dx + dfx_dy * dfx_dy + dfy_dx * dfy_dx + dfy_dy * dfy_dy + 1e-6) / 8.0,
                    0.0,
                    4.0,
                )
            return div.to(dtype=orig_dtype), grad_mag.to(dtype=orig_dtype)

        def build_features(
            self,
            w0: torch.Tensor,
            w1: torch.Tensor,
            wf0_final: torch.Tensor,
            wf1_final: torch.Tensor,
            flow_final: torch.Tensor,
            valid_0: torch.Tensor,
            valid_1: torch.Tensor,
            mask_logit_4: torch.Tensor,
            feat_4: torch.Tensor,
            t_scalar: torch.Tensor,
        ) -> torch.Tensor:
            """
            Susun tensor fitur bebas GT/RAFT/alpha & tanpa kanal skalar `timestep` mentah.
            Asimetri flow memakai rumus invarian-`t` bebas-pembagian `|(1 - t) * F0 + t * F1|`.
            """
            diff_w = torch.abs(w0 - w1)
            e0 = self._sobel_mag(w0)
            e1 = self._sobel_mag(w1)
            diff_e = torch.abs(e0 - e1)

            diff_wf = torch.abs(wf0_final - wf1_final)
            flow_norm = torch.clamp(flow_final / 32.0, -4.0, 4.0)

            f0 = flow_final[:, 0:2]
            f1 = flow_final[:, 2:4]
            t_b = t_scalar.to(device=flow_final.device, dtype=flow_final.dtype)
            asym = torch.clamp(torch.abs((1.0 - t_b) * f0 + t_b * f1) / 32.0, 0.0, 4.0)

            m_clamped = torch.clamp(mask_logit_4, -10.0, 10.0) / 4.0

            parts = [
                w0,
                w1,
                diff_w,
                e0,
                e1,
                diff_e,
                wf0_final,
                wf1_final,
                diff_wf,
                valid_0,
                valid_1,
                flow_norm,
                asym,
            ]
            if self.use_flow_geom:
                div0, g0 = self._flow_geometry(f0)
                div1, g1 = self._flow_geometry(f1)
                parts.extend([div0, div1, g0, g1])
            parts.extend([m_clamped, feat_4])
            return torch.cat(parts, dim=1)

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            h, w = features.shape[2], features.shape[3]
            half = self.down_conv(features)
            half = self.dilated_blocks(half)
            half = self.up_proj(half)
            half_up = F.interpolate(half, size=(h, w), mode="bilinear", align_corners=False)

            if self.fullres_branch is not None:
                full = self.fullres_branch(features)
                fused = torch.cat([half_up, full], dim=1)
            else:
                fused = half_up
            fused = self.fuse(fused)
            return self.out_conv(fused)

    class IFNetAnimeV2(nn.Module):
        """
        Pembungkus 1-pass `IFNet` beku (`model/IFNet_HDv3.py`) + `OccMaskRefiner` pasca-warp akhir.
        Murni `M_occ` (`W0 * sigmoid(mask_logit_4 + delta_logit) + W1 * (1 - mask)`), 0 sintesis RGB.
        """

        def __init__(
            self,
            arch_config: Optional[Mapping[str, Any]] = None,
            *,
            freeze_backbone: bool = True,
            unfreeze_last_block: bool = False,
            bypass_head: bool = False,
        ) -> None:
            super().__init__()
            self.arch_config = normalize_arch_config(arch_config)
            self.backbone = IFNet()
            self.refiner = OccMaskRefiner(self.arch_config)
            self.freeze_backbone = bool(freeze_backbone)
            self.unfreeze_last_block = bool(unfreeze_last_block)
            self.bypass_head = bool(bypass_head)
            self.set_backbone_trainable(
                freeze_backbone=self.freeze_backbone,
                unfreeze_last_block=self.unfreeze_last_block,
            )

        def set_backbone_trainable(
            self,
            freeze_backbone: bool = True,
            unfreeze_last_block: bool = False,
        ) -> None:
            self.freeze_backbone = bool(freeze_backbone)
            self.unfreeze_last_block = bool(unfreeze_last_block)
            for p in self.backbone.parameters():
                p.requires_grad = not self.freeze_backbone
            if self.freeze_backbone and self.unfreeze_last_block:
                for p in self.backbone.block4.parameters():
                    p.requires_grad = True
            if self.freeze_backbone and not self.unfreeze_last_block:
                self.backbone.eval()

        def train(self, mode: bool = True):
            super().train(mode)
            if self.freeze_backbone:
                if self.unfreeze_last_block:
                    self.backbone.encode.eval()
                    self.backbone.block0.eval()
                    self.backbone.block1.eval()
                    self.backbone.block2.eval()
                    self.backbone.block3.eval()
                else:
                    self.backbone.eval()
            return self

        def count_refiner_parameters(self) -> int:
            return int(sum(p.numel() for p in self.refiner.parameters()))

        @staticmethod
        def _compute_in_bounds_valid(
            flow_2: torch.Tensor,
            orig_hw: Tuple[int, int],
        ) -> torch.Tensor:
            """
            Hitung peta validitas *in-bounds* (`1.0` dalam batas, `0.0` di luar batas) secara ketat
            terhadap dimensi asli `orig_hw = (orig_h, orig_w)` sebelum `replicate`-padding `128`/`256`.
            """
            b, _, ph, pw = flow_2.shape
            orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
            if orig_h <= 0 or orig_w <= 0 or orig_h > ph or orig_w > pw:
                raise ValueError(
                    f"orig_hw={orig_hw} tidak valid terhadap dimensi tensor ({ph}, {pw})"
                )
            yy = torch.arange(ph, device=flow_2.device, dtype=flow_2.dtype).view(1, 1, ph, 1)
            xx = torch.arange(pw, device=flow_2.device, dtype=flow_2.dtype).view(1, 1, 1, pw)

            tx = xx + flow_2[:, 0:1]
            ty = yy + flow_2[:, 1:2]

            in_src = (
                (tx >= 0.0)
                & (tx <= float(orig_w - 1))
                & (ty >= 0.0)
                & (ty <= float(orig_h - 1))
                & (xx < float(orig_w))
                & (yy < float(orig_h))
            )
            return in_src.to(dtype=flow_2.dtype)

        @staticmethod
        def _resolve_pad_factor(scale_list: Sequence[int]) -> int:
            s0 = int(scale_list[0])
            if s0 == 16:
                return PAD_FACTOR_10
            if s0 == 32:
                return PAD_FACTOR_05
            return max(16, s0 * 8)

        def forward(
            self,
            x: torch.Tensor,
            timestep: Any = 0.5,
            scale_list: Sequence[int] = SCALE_10_LIST,
            training: bool = False,
            fastmode: bool = True,
            ensemble: bool = False,
            *,
            orig_hw: Optional[Tuple[int, int]] = None,
            return_aux: bool = False,
        ):
            if x.ndim != 4 or x.shape[1] != 6:
                raise ValueError(f"Input x wajib berbentuk (B, 6, H, W), diterima: {tuple(x.shape)}")
            if len(scale_list) != 5:
                raise ValueError(f"scale_list wajib memiliki 5 elemen, diterima: {list(scale_list)}")

            _sync_warplayer_device(x.device)

            b, _, in_h, in_w = x.shape
            pad_factor = self._resolve_pad_factor(scale_list)
            auto_padded = False
            if (in_h % pad_factor) != 0 or (in_w % pad_factor) != 0:
                ph = ((in_h - 1) // pad_factor + 1) * pad_factor
                pw = ((in_w - 1) // pad_factor + 1) * pad_factor
                x_pad = F.pad(x, (0, pw - in_w, 0, ph - in_h), mode="replicate")
                eff_orig_hw = (in_h, in_w) if orig_hw is None else (int(orig_hw[0]), int(orig_hw[1]))
                auto_padded = True
            else:
                x_pad = x
                ph, pw = in_h, in_w
                eff_orig_hw = (in_h, in_w) if orig_hw is None else (int(orig_hw[0]), int(orig_hw[1]))

            img0 = x_pad[:, :3]
            img1 = x_pad[:, 3:6]

            if torch.is_tensor(timestep):
                t_tensor = timestep.to(device=x_pad.device, dtype=x_pad.dtype)
                if t_tensor.ndim == 0:
                    t_scalar = t_tensor.view(1, 1, 1, 1).expand(b, 1, 1, 1)
                elif t_tensor.ndim == 1:
                    t_scalar = t_tensor.view(b, 1, 1, 1)
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (1, 1):
                    t_scalar = t_tensor
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (ph, pw):
                    t_scalar = t_tensor
                else:
                    raise ValueError(f"Bentuk timestep tidak didukung: {tuple(t_tensor.shape)}")
                t_map = t_scalar.expand(b, 1, ph, pw) if t_scalar.shape[-2:] == (1, 1) else t_scalar
            else:
                t_val = float(timestep)
                t_scalar = torch.full((b, 1, 1, 1), t_val, device=x_pad.device, dtype=x_pad.dtype)
                t_map = t_scalar.expand(b, 1, ph, pw)

            # 1-pass IFNet backbone (identik model/IFNet_HDv3.py:128-159)
            blocks = [
                self.backbone.block0,
                self.backbone.block1,
                self.backbone.block2,
                self.backbone.block3,
                self.backbone.block4,
            ]
            f0 = self.backbone.encode(img0)
            f1 = self.backbone.encode(img1)

            flow_list = []
            merged = []
            warped_img0 = img0
            warped_img1 = img1
            flow = None
            mask_logit = None
            feat = None

            for i in range(5):
                if flow is None:
                    flow, mask_logit, feat = blocks[i](
                        torch.cat((img0, img1, f0, f1, t_map), dim=1),
                        None,
                        scale=scale_list[i],
                    )
                else:
                    wf0 = warp(f0, flow[:, :2])
                    wf1 = warp(f1, flow[:, 2:4])
                    fd, m0, feat = blocks[i](
                        torch.cat((warped_img0, warped_img1, wf0, wf1, t_map, mask_logit, feat), dim=1),
                        flow,
                        scale=scale_list[i],
                    )
                    mask_logit = m0
                    flow = flow + fd
                flow_list.append(flow)
                warped_img0 = warp(img0, flow[:, :2])
                warped_img1 = warp(img1, flow[:, 2:4])
                merged.append((warped_img0, warped_img1))

            flow_final = flow
            mask_logit_base = mask_logit
            feat_4 = feat
            w0 = warped_img0
            w1 = warped_img1

            mask_base = torch.sigmoid(mask_logit_base)
            merged_base = w0 * mask_base + w1 * (1.0 - mask_base)

            # Warp fitur encoder akhir memakai flow_final & hitung validitas in-bounds pada orig_hw asli
            wf0_final = warp(f0, flow_final[:, :2])
            wf1_final = warp(f1, flow_final[:, 2:4])
            valid_0 = self._compute_in_bounds_valid(flow_final[:, :2], eff_orig_hw)
            valid_1 = self._compute_in_bounds_valid(flow_final[:, 2:4], eff_orig_hw)
            both_invalid = (valid_0 < 0.5) & (valid_1 < 0.5)

            if self.bypass_head:
                delta_logit = torch.zeros_like(mask_logit_base)
            else:
                ref_feats = self.refiner.build_features(
                    w0=w0,
                    w1=w1,
                    wf0_final=wf0_final,
                    wf1_final=wf1_final,
                    flow_final=flow_final,
                    valid_0=valid_0,
                    valid_1=valid_1,
                    mask_logit_4=mask_logit_base,
                    feat_4=feat_4,
                    t_scalar=t_scalar,
                )
                raw_delta = self.refiner(ref_feats)
                delta_clamp = float(self.refiner.delta_clamp)
                delta_logit = delta_clamp * torch.tanh(raw_delta / delta_clamp)
                delta_logit = torch.where(both_invalid, torch.zeros_like(delta_logit), delta_logit)

            mask_logit_final = mask_logit_base + delta_logit
            mask_final = torch.sigmoid(mask_logit_final)
            merged_final = w0 * mask_final + w1 * (1.0 - mask_final)

            if auto_padded:
                merged_final = merged_final[:, :, :in_h, :in_w]
                merged_base = merged_base[:, :, :in_h, :in_w]
                mask_final = mask_final[:, :, :in_h, :in_w]
                mask_base = mask_base[:, :, :in_h, :in_w]
                mask_logit_final = mask_logit_final[:, :, :in_h, :in_w]
                mask_logit_base = mask_logit_base[:, :, :in_h, :in_w]
                delta_logit = delta_logit[:, :, :in_h, :in_w]
                w0 = w0[:, :, :in_h, :in_w]
                w1 = w1[:, :, :in_h, :in_w]
                valid_0 = valid_0[:, :, :in_h, :in_w]
                valid_1 = valid_1[:, :, :in_h, :in_w]
                flow_final = flow_final[:, :, :in_h, :in_w]
                both_invalid = both_invalid[:, :, :in_h, :in_w]
                flow_list = [fl[:, :, :in_h, :in_w] for fl in flow_list]
                merged = [(mw0[:, :, :in_h, :in_w], mw1[:, :, :in_h, :in_w]) for mw0, mw1 in merged]

            merged[4] = merged_final

            if return_aux:
                return {
                    "merged": merged_final,
                    "merged_base": merged_base,
                    "mask": mask_final,
                    "mask_base": mask_base,
                    "mask_logit": mask_logit_final,
                    "mask_logit_base": mask_logit_base,
                    "delta_logit": delta_logit,
                    "W0": w0,
                    "W1": w1,
                    "valid_0": valid_0,
                    "valid_1": valid_1,
                    "flow_final": flow_final,
                    "both_invalid": both_invalid,
                    "flow_list": flow_list,
                }
            return flow_list, mask_logit_final, merged

    _NN_CLASSES_CACHE = (OccMaskRefiner, IFNetAnimeV2)
    return _NN_CLASSES_CACHE


def __getattr__(name: str) -> Any:
    if name == "OccMaskRefiner":
        return _build_nn_classes()[0]
    if name == "IFNetAnimeV2":
        return _build_nn_classes()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ----------------------------------------------------------------------------- Loader & Checkpoint Strict (`weights_only=True`)


def load_backbone_weights_strict(backbone: Any, ckpt_path: Path) -> Any:
    """
    Muat bobot `IFNet_HDv3` (`flownet.pkl` atau hasil `08g` seperti `ema_step*.pt`) secara ketat:
      - `weights_only=True`, membuka bungkus `ema_state_dict`/`state_dict`/`model`.
      - Mengupas prefiks `module.`/`flownet.` secara iteratif.
      - Menolak kolisi key pasca-normalisasi (`RuntimeError`).
      - Hanya membuang allowlist pelatihan (`teacher.*`, `caltime.*`), lalu `strict=True`.
    """
    import torch

    ckpt_p = Path(ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint backbone IFNet tidak ditemukan: {ckpt_p}")

    raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise RuntimeError(f"Format checkpoint backbone tidak didukung ({type(raw).__name__}): {ckpt_p}")

    if isinstance(raw.get("ema_state_dict"), Mapping):
        sd_raw = raw["ema_state_dict"]
    elif isinstance(raw.get("state_dict"), Mapping):
        sd_raw = raw["state_dict"]
    elif isinstance(raw.get("model"), Mapping):
        sd_raw = raw["model"]
    else:
        sd_raw = raw

    cleaned: Dict[str, Any] = {}
    seen_sources: Dict[str, str] = {}
    for orig_k, val in sd_raw.items():
        k = str(orig_k)
        changed = True
        while changed:
            changed = False
            for pref in ("module.", "flownet."):
                if k.startswith(pref):
                    k = k[len(pref) :]
                    changed = True
        if any(k.startswith(ap) for ap in ALLOWED_BACKBONE_TRAINING_ONLY_PREFIXES):
            continue
        if k in cleaned:
            raise RuntimeError(
                f"Kolisi key pasca-normalisasi pada {ckpt_p}: {seen_sources[k]!r} & {orig_k!r} -> {k!r}"
            )
        cleaned[k] = val
        seen_sources[k] = str(orig_k)

    backbone.load_state_dict(cleaned, strict=True)
    return backbone


def save_anime_v2_checkpoint(
    model: Any,
    out_path: Path,
    *,
    base_ckpt_sha256: str = "",
    extra_meta: Optional[Mapping[str, Any]] = None,
    save_full_backbone: bool = True,
    ema_state_dict: Optional[Mapping[str, Any]] = None,
    stage: Optional[str] = None,
) -> Path:
    """
    Simpan checkpoint `IFNetAnimeV2` secara atomik dengan metadata primitif murni agar
    100% kompatibel dengan `torch.load(..., weights_only=True)`.
    Mendukung penyimpanan opsional `ema_state_dict` dan metadata `stage` untuk kontrak `2A <-> 2C`.
    """
    import torch

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    arch_cfg = normalize_arch_config(getattr(model, "arch_config", None))

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "arch": ARCH_NAME,
        "arch_config": _validate_primitive_tree(arch_cfg, "arch_config"),
        "base_ckpt_sha256": str(base_ckpt_sha256),
        "save_full_backbone": bool(save_full_backbone),
        "stage": "" if stage is None else str(stage),
    }
    if extra_meta is not None:
        payload["extra_meta"] = _validate_primitive_tree(dict(extra_meta), "extra_meta")

    if save_full_backbone:
        payload["state_dict"] = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
    else:
        payload["refiner_state_dict"] = {
            k: v.detach().cpu().clone() for k, v in model.refiner.state_dict().items()
        }

    if ema_state_dict is not None:
        if not isinstance(ema_state_dict, Mapping):
            raise TypeError(f"ema_state_dict harus berupa Mapping, diterima: {type(ema_state_dict).__name__}")
        ema_clean: Dict[str, Any] = {}
        for k, v in ema_state_dict.items():
            if not isinstance(v, torch.Tensor):
                raise TypeError(
                    f"Nilai ema_state_dict[{k!r}] harus torch.Tensor agar weights_only=True, diterima: {type(v).__name__}"
                )
            ema_clean[str(k)] = v.detach().cpu().clone()
        payload["ema_state_dict"] = ema_clean

    tmp_p = out_p.with_name(f"{out_p.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, str(tmp_p))
        tmp_p.replace(out_p)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink()
        raise
    return out_p


def load_anime_v2_checkpoint(
    ckpt_path: Path,
    device: Any = "cpu",
    *,
    backbone_ckpt_path: Optional[Path] = None,
    freeze_backbone: bool = True,
    unfreeze_last_block: bool = False,
    bypass_head: bool = False,
    use_ema: bool = True,
) -> Any:
    """
    Muat checkpoint `IFNetAnimeV2` dengan `weights_only=True` dan `strict=True`.
    Jika `use_ema=True` dan `ema_state_dict` tersedia pada checkpoint, bobot EMA diprioritaskan.
    Menolak keras checkpoint korup, schema tidak cocok, atau checkpoint `IFNet_HDv3` polos.
    """
    import torch

    ckpt_p = Path(ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint IFNetAnimeV2 tidak ditemukan: {ckpt_p}")

    raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Format checkpoint IFNetAnimeV2 tidak valid ({type(raw).__name__}): {ckpt_p}")

    schema = raw.get("schema_version")
    arch = raw.get("arch")
    if schema != SCHEMA_VERSION or arch != ARCH_NAME:
        raise ValueError(
            f"Metadata checkpoint tidak cocok: expected schema={SCHEMA_VERSION!r}, arch={ARCH_NAME!r}; "
            f"got schema={schema!r}, arch={arch!r}"
        )

    arch_cfg = normalize_arch_config(raw.get("arch_config"))
    _, IFNetAnimeV2Cls = _build_nn_classes()
    model = IFNetAnimeV2Cls(
        arch_config=arch_cfg,
        freeze_backbone=freeze_backbone,
        unfreeze_last_block=unfreeze_last_block,
        bypass_head=bypass_head,
    )

    save_full = bool(raw.get("save_full_backbone", True))
    ema_sd = raw.get("ema_state_dict") if use_ema else None
    if isinstance(ema_sd, Mapping):
        has_backbone_keys = any(str(k).startswith("backbone.") for k in ema_sd)
        if save_full or has_backbone_keys:
            model.load_state_dict(ema_sd, strict=True)
        else:
            if backbone_ckpt_path is None:
                raise ValueError(
                    f"Checkpoint {ckpt_p} bertipe refiner-only (EMA) sehingga wajib menyertakan backbone_ckpt_path."
                )
            load_backbone_weights_strict(model.backbone, Path(backbone_ckpt_path))
            model.refiner.load_state_dict(ema_sd, strict=True)
    elif save_full:
        sd = raw.get("state_dict")
        if not isinstance(sd, Mapping):
            raise ValueError(f"Checkpoint IFNetAnimeV2 korup: 'state_dict' hilang pada {ckpt_p}")
        model.load_state_dict(sd, strict=True)
    else:
        ref_sd = raw.get("refiner_state_dict")
        if not isinstance(ref_sd, Mapping):
            raise ValueError(f"Checkpoint refiner-only korup: 'refiner_state_dict' hilang pada {ckpt_p}")
        if backbone_ckpt_path is None:
            raise ValueError(
                f"Checkpoint {ckpt_p} bertipe refiner-only sehingga wajib menyertakan backbone_ckpt_path."
            )
        load_backbone_weights_strict(model.backbone, Path(backbone_ckpt_path))
        model.refiner.load_state_dict(ref_sd, strict=True)

    dev = _canonicalize_device(device)
    _sync_warplayer_device(dev)
    return model.to(dev)


def build_eval_infer_fn(
    ckpt_path: Path,
    device: str = "cpu",
    *,
    scale: float = 1.0,
    backbone_ckpt_path: Optional[Path] = None,
    use_ema: bool = True,
) -> Callable[[np.ndarray, np.ndarray, float], np.ndarray]:
    """
    Factory inferensi resmi lintas `1C` (`--candidate-factory model.IFNet_AnimeV2:build_eval_infer_fn`)
    dan `1B` (`P0`):
      - Memuat checkpoint lewat `weights_only=True` & `strict=True` (prioritas `ema_state_dict` bila `use_ema=True`).
      - Menerima `(img_a_u8, img_c_u8, t_val)` RGB `uint8 [H, W, 3]` -> `pred_u8 [H, W, 3]`.
      - Melakukan padding `replicate` ke kelipatan `128` (`scale=1.0`) / `256` (`scale=0.5`),
        meneruskan `orig_hw=(H, W)` asli, lalu memotong balik ke `(H, W)`.
    """
    import torch
    import torch.nn.functional as F

    sc = float(scale)
    if abs(sc - 1.0) < 1e-6:
        scale_list = SCALE_10_LIST
        pad_factor = PAD_FACTOR_10
    elif abs(sc - 0.5) < 1e-6:
        scale_list = SCALE_05_LIST
        pad_factor = PAD_FACTOR_05
    else:
        raise ValueError(f"scale tidak didukung: {scale!r} (hanya 1.0 atau 0.5)")

    dev = _canonicalize_device(device)
    model = load_anime_v2_checkpoint(
        Path(ckpt_path),
        device=dev,
        backbone_ckpt_path=backbone_ckpt_path,
        freeze_backbone=True,
        use_ema=use_ema,
    ).eval()

    @torch.inference_mode()
    def _infer(img_a_u8: np.ndarray, img_c_u8: np.ndarray, t_val: float = 0.5) -> np.ndarray:
        a = np.asarray(img_a_u8)
        c = np.asarray(img_c_u8)
        if a.dtype != np.uint8 or c.dtype != np.uint8:
            raise TypeError(
                f"Input frame wajib bertipe uint8 [0..255]: img_a.dtype={a.dtype}, img_c.dtype={c.dtype}"
            )
        if a.ndim != 3 or a.shape[2] != 3 or c.shape != a.shape:
            raise ValueError(f"Bentuk frame tidak valid: img_a={a.shape}, img_c={c.shape}")
        h, w = int(a.shape[0]), int(a.shape[1])
        _sync_warplayer_device(dev)

        ta = torch.from_numpy(np.ascontiguousarray(a, dtype=np.uint8)).to(dev, dtype=torch.float32)
        tc = torch.from_numpy(np.ascontiguousarray(c, dtype=np.uint8)).to(dev, dtype=torch.float32)
        ta = ta.permute(2, 0, 1).unsqueeze(0) / 255.0
        tc = tc.permute(2, 0, 1).unsqueeze(0) / 255.0

        ph = ((h - 1) // pad_factor + 1) * pad_factor
        pw = ((w - 1) // pad_factor + 1) * pad_factor
        if ph != h or pw != w:
            ta = F.pad(ta, (0, pw - w, 0, ph - h), mode="replicate")
            tc = F.pad(tc, (0, pw - w, 0, ph - h), mode="replicate")

        _, _, merged = model(
            torch.cat([ta, tc], dim=1),
            timestep=float(t_val),
            scale_list=scale_list,
            orig_hw=(h, w),
        )
        pred = merged[4][0, :, :h, :w].clamp(0.0, 1.0)
        out_u8 = (pred.permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return np.ascontiguousarray(out_u8)

    setattr(_infer, "_is_mock", False)
    setattr(_infer, "_ckpt_path", str(Path(ckpt_path)))
    setattr(_infer, "_device", str(dev))
    setattr(_infer, "_arch", ARCH_NAME)
    setattr(_infer, "_scale", sc)
    setattr(_infer, "_use_ema", bool(use_ema))
    return _infer
