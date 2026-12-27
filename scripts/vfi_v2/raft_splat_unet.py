"""
Stage 06 v2 — RaftSplatSynthesisNet (komparator diagnostik, blind (A, C, t)).

Alur (tanpa argumen ground-truth B di mana pun):
  1. RAFT_AnimeRun beku, dua arah. Resolusi flow:
       - input persegi (H == W): pada resolusi native (dibulatkan ke kelipatan 8), sehingga
         crop 512x512 tidak terdistorsi ke 16:9;
       - input non-persegi: FLOW_HW (576x1024) kecuali `flow_hw` diberikan.
     Flow di-upscale ke resolusi asli dengan penskalaan vektor.
     `precomputed_flow` (f_ac, f_ca) dapat diberikan untuk melewati RAFT; flow tersebut
     harus dihitung dari (A, C) saja.
  2. Bobot Z_a, Z_c dari konsistensi fotometrik + forward-backward.
  3. Softmax splatting bilinear via `scatter_add_` (pure PyTorch). Mode:
       - "flow"        : yang di-splat hanya RGB A/C.
       - "feature_rgb" : RGB + fitur 8-ch dari FeatureEncoder (terlatih) di-splat bersama.
  4. Lubang (den < 1e-5) diisi blend linear (1-t)A + tC.
  5. SynthesisUNet residual; lapisan keluaran zero-init => step-0 == base splat.

`t` boleh skalar atau tensor per-sampel [B] / [B,1,1,1].

Catatan: fitur di jalur feature_rgb baru menerima gradien setelah lapisan keluaran U-Net
tidak nol (gating zero-init). Interpretasi "feature_rgb" perlu ditinjau.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FLOW_HW = (576, 1024)
RAFT_ITERS = 20
SPLAT_MODES = ("flow", "feature_rgb")
VRAM_BUDGET_MIB = 8192.0
TensorOrFloat = Union[float, torch.Tensor]


def _round8(n: int) -> int:
    return ((int(n) + 7) // 8) * 8


def resolve_flow_hw(h: int, w: int, flow_hw: Optional[Sequence[int]] = None) -> Tuple[int, int]:
    if flow_hw is not None:
        return int(flow_hw[0]), int(flow_hw[1])
    if h == w:
        return _round8(h), _round8(w)
    return FLOW_HW


def _warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward warp (setara model.warplayer.warp) yang mengikuti device tensor masukan."""
    b, _, h, w = x.shape
    xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
    fx = flow[:, 0:1].to(x.dtype) / ((w - 1.0) / 2.0)
    fy = flow[:, 1:2].to(x.dtype) / ((h - 1.0) / 2.0)
    grid = torch.cat([xs + fx, ys + fy], dim=1).permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _t_tensor(t: TensorOrFloat, b: int, device, dtype=torch.float32) -> torch.Tensor:
    """Normalisasi t ke [B,1,1,1]; nilai harus di (0,1)."""
    if torch.is_tensor(t):
        tt = t.to(device=device, dtype=dtype).reshape(-1)
    else:
        tt = torch.tensor([float(t)], device=device, dtype=dtype)
    if tt.numel() == 1:
        tt = tt.expand(b)
    elif tt.numel() != b:
        raise ValueError(f"t numel {tt.numel()} tidak cocok dengan batch {b}")
    if bool(((tt <= 0.0) | (tt >= 1.0)).any()):
        raise ValueError("t harus berada di (0, 1)")
    return tt.reshape(b, 1, 1, 1)


# ----------------------------------------------------------------------------
# Flow teacher (RAFT_AnimeRun) — dijalankan beku, dua arah
# ----------------------------------------------------------------------------
@torch.no_grad()
def bidir_raft_flow(
    raft: nn.Module,
    img_a: torch.Tensor,
    img_c: torch.Tensor,
    flow_hw: Optional[Sequence[int]] = None,
    iters: int = RAFT_ITERS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mengembalikan (f_ac, f_ca) pada resolusi asli, satuan piksel asli."""
    _, _, h, w = img_a.shape
    fh, fw = resolve_flow_hw(h, w, flow_hw)
    if (fh, fw) != (h, w):
        a = F.interpolate(img_a, size=(fh, fw), mode="bilinear", align_corners=False, antialias=True)
        c = F.interpolate(img_c, size=(fh, fw), mode="bilinear", align_corners=False, antialias=True)
    else:
        a, c = img_a, img_c
    f_ac = raft(a * 2.0 - 1.0, c * 2.0 - 1.0, num_flow_updates=iters)[-1].float()
    f_ca = raft(c * 2.0 - 1.0, a * 2.0 - 1.0, num_flow_updates=iters)[-1].float()
    out = []
    for f in (f_ac, f_ca):
        if (fh, fw) != (h, w):
            f = F.interpolate(f, size=(h, w), mode="bilinear", align_corners=False)
            f = torch.stack([f[:, 0] * (w / float(fw)), f[:, 1] * (h / float(fh))], dim=1)
        out.append(f)
    return out[0], out[1]


def fb_consistency_and_valid(fwd: torch.Tensor, bwd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Salinan logika audit_gate0_flow_teachers.fb_consistency_and_valid (tanpa impor berat)."""
    _, _, h, w = fwd.shape
    yy = torch.arange(h, device=fwd.device, dtype=torch.float32).view(1, 1, h, 1).expand(1, 1, h, w)
    xx = torch.arange(w, device=fwd.device, dtype=torch.float32).view(1, 1, 1, w).expand(1, 1, h, w)
    tx = xx + fwd[:, 0:1]
    ty = yy + fwd[:, 1:2]
    in_bounds = (tx >= 0.0) & (tx <= float(w - 1)) & (ty >= 0.0) & (ty <= float(h - 1))
    warped_bwd = _warp(bwd, fwd)
    fb_err = torch.linalg.norm(fwd + warped_bwd, dim=1, keepdim=True)
    mag = torch.linalg.norm(fwd, dim=1, keepdim=True) + torch.linalg.norm(warped_bwd, dim=1, keepdim=True)
    valid = in_bounds & (fb_err <= (0.02 * mag + 1.5))
    fb_err_pen = torch.where(in_bounds, fb_err, fb_err + 25.0)
    return fb_err_pen, valid.float()


def blind_importance_z(
    img_a: torch.Tensor, img_c: torch.Tensor, f_ac: torch.Tensor, f_ca: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Z_a, Z_c dari fotometrik + FB; tidak menyentuh GT."""
    w_c2a = _warp(img_c, f_ac).clamp(0.0, 1.0)
    w_a2c = _warp(img_a, f_ca).clamp(0.0, 1.0)
    photo_a = torch.abs(img_a - w_c2a).mean(dim=1, keepdim=True)
    photo_c = torch.abs(img_c - w_a2c).mean(dim=1, keepdim=True)
    fb_a, _ = fb_consistency_and_valid(f_ac, f_ca)
    fb_c, _ = fb_consistency_and_valid(f_ca, f_ac)
    z_a = -10.0 * photo_a - 0.15 * fb_a.clamp(max=25.0)
    z_c = -10.0 * photo_c - 0.15 * fb_c.clamp(max=25.0)
    return z_a, z_c


# ----------------------------------------------------------------------------
# Softmax splatting (scatter_add_, generik untuk C kanal)
# ----------------------------------------------------------------------------
def _splat_one(
    x: torch.Tensor,
    flow: torch.Tensor,
    w: torch.Tensor,
    num: torch.Tensor,
    den: torch.Tensor,
) -> None:
    b, c, h, wd = x.shape
    hw = h * wd
    dev = x.device
    yy = torch.arange(h, device=dev, dtype=torch.float32).view(1, 1, h, 1).expand(b, 1, h, wd)
    xx = torch.arange(wd, device=dev, dtype=torch.float32).view(1, 1, 1, wd).expand(b, 1, h, wd)
    tx = xx + flow[:, 0:1].float()
    ty = yy + flow[:, 1:2].float()
    x0f_ = torch.floor(tx)
    y0f_ = torch.floor(ty)
    fx = (tx - x0f_).reshape(b, 1, hw)
    fy = (ty - y0f_).reshape(b, 1, hw)
    x0 = x0f_.long().reshape(b, 1, hw)
    y0 = y0f_.long().reshape(b, 1, hw)
    xf = x.reshape(b, c, hw)
    wf = w.reshape(b, 1, hw)
    corners = (
        (x0, y0, (1.0 - fx) * (1.0 - fy)),
        (x0 + 1, y0, fx * (1.0 - fy)),
        (x0, y0 + 1, (1.0 - fx) * fy),
        (x0 + 1, y0 + 1, fx * fy),
    )
    for cx, cy, cw in corners:
        valid = (cx >= 0) & (cx < wd) & (cy >= 0) & (cy < h)
        ew = torch.where(valid, wf * cw, torch.zeros_like(wf))
        idx = cy.clamp(0, h - 1) * wd + cx.clamp(0, wd - 1)
        den.scatter_add_(2, idx, ew)
        num.scatter_add_(2, idx.expand(b, c, hw), xf * ew)


def softmax_splat_bidir(
    a: torch.Tensor,
    c: torch.Tensor,
    f_ac: torch.Tensor,
    f_ca: torch.Tensor,
    z_a: torch.Tensor,
    z_c: torch.Tensor,
    t: TensorOrFloat,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (hasil ternormalisasi [B,C,H,W], bobot penyebut [B,1,H,W]). `t` skalar atau per-sampel."""
    b, cch, h, w = a.shape
    tt = _t_tensor(t, b, a.device)
    z_ref = torch.maximum(z_a.amax(dim=(1, 2, 3), keepdim=True), z_c.amax(dim=(1, 2, 3), keepdim=True))
    w_a = (1.0 - tt) * torch.exp((z_a - z_ref).clamp(-20.0, 0.0))
    w_c = tt * torch.exp((z_c - z_ref).clamp(-20.0, 0.0))
    num = torch.zeros((b, cch, h * w), device=a.device, dtype=torch.float32)
    den = torch.zeros((b, 1, h * w), device=a.device, dtype=torch.float32)
    _splat_one(a.float(), f_ac * tt, w_a, num, den)
    _splat_one(c.float(), f_ca * (1.0 - tt), w_c, num, den)
    den_img = den.view(b, 1, h, w)
    out = num.view(b, cch, h, w) / den_img.clamp(min=1e-6)
    return out, den_img


# ----------------------------------------------------------------------------
# Jaringan
# ----------------------------------------------------------------------------
class FeatureEncoder(nn.Module):
    """Encoder fitur ringan (3 -> feat_ch), resolusi penuh, terlatih."""

    def __init__(self, feat_ch: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, feat_ch, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(feat_ch, feat_ch, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ConvAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__(nn.Conv2d(cin, cout, 3, stride, 1), nn.LeakyReLU(0.2, inplace=False))


class SynthesisUNet(nn.Module):
    """U-Net kecil dua-skala; keluaran residual 3-ch dengan lapisan akhir zero-init."""

    def __init__(self, in_ch: int, base: int = 16) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(_ConvAct(in_ch, base), _ConvAct(base, base))
        self.down = _ConvAct(base, 2 * base, stride=2)
        self.mid = nn.Sequential(_ConvAct(2 * base, 2 * base), _ConvAct(2 * base, 2 * base))
        self.up = nn.ConvTranspose2d(2 * base, base, 4, 2, 1)
        self.dec = nn.Sequential(_ConvAct(2 * base, base), _ConvAct(base, base))
        self.out = nn.Conv2d(base, 3, 3, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.enc1(x)
        m = self.mid(self.down(e))
        u = self.up(m)
        d = self.dec(torch.cat([u, e], dim=1))
        return self.out(d)


class RaftSplatSynthesisNet(nn.Module):
    """Komparator diagnostik Bab IV: RAFT_AnimeRun beku + softmax splat + residual U-Net."""

    def __init__(
        self,
        raft: nn.Module,
        splat_mode: str = "flow",
        flow_hw: Optional[Sequence[int]] = None,
        raft_iters: int = RAFT_ITERS,
        feat_ch: int = 8,
        base: int = 16,
    ) -> None:
        super().__init__()
        if splat_mode not in SPLAT_MODES:
            raise ValueError(f"splat_mode harus salah satu {SPLAT_MODES}, dapat {splat_mode!r}")
        self.splat_mode = splat_mode
        self.flow_hw = None if flow_hw is None else (int(flow_hw[0]), int(flow_hw[1]))
        self.raft_iters = int(raft_iters)

        self.raft = raft
        for p in self.raft.parameters():
            p.requires_grad_(False)
        self.raft.eval()

        self.feat_enc = FeatureEncoder(feat_ch) if splat_mode == "feature_rgb" else None
        self.feat_ch = feat_ch if self.feat_enc is not None else 0
        # inp: A(3) C(3) base(3) den(1) [feat(F)] f_ac(2) f_ca(2)
        in_ch = 3 + 3 + 3 + 1 + self.feat_ch + 2 + 2
        self.synth = SynthesisUNet(in_ch, base=base)

    def train(self, mode: bool = True):
        super().train(mode)
        self.raft.eval()  # RAFT beku selalu eval
        return self

    def forward(
        self,
        img_a: torch.Tensor,
        img_c: torch.Tensor,
        t: TensorOrFloat = 0.5,
        precomputed_flow: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Input hanya (A, C, t[, flow dari A/C]). Tidak ada argumen ground-truth."""
        if img_a.shape != img_c.shape or img_a.ndim != 4 or img_a.shape[1] != 3:
            raise ValueError("img_a dan img_c harus [B,3,H,W] dengan bentuk sama")
        b, _, h, w = img_a.shape
        tt = _t_tensor(t, b, img_a.device)

        if precomputed_flow is None:
            f_ac, f_ca = bidir_raft_flow(self.raft, img_a, img_c, self.flow_hw, self.raft_iters)
        else:
            f_ac, f_ca = precomputed_flow
            for name, f in (("f_ac", f_ac), ("f_ca", f_ca)):
                if not torch.is_tensor(f) or tuple(f.shape) != (b, 2, h, w):
                    raise ValueError(f"precomputed {name} harus tensor {(b, 2, h, w)}")
            f_ac = f_ac.to(device=img_a.device, dtype=torch.float32)
            f_ca = f_ca.to(device=img_a.device, dtype=torch.float32)

        with torch.no_grad():
            z_a, z_c = blind_importance_z(img_a, img_c, f_ac, f_ca)

        if self.feat_enc is not None:
            src_a = torch.cat([img_a, self.feat_enc(img_a)], dim=1)
            src_c = torch.cat([img_c, self.feat_enc(img_c)], dim=1)
        else:
            src_a, src_c = img_a, img_c

        # Splat tidak di-no_grad: gradien harus mengalir ke FeatureEncoder (mode feature_rgb).
        splat, den = softmax_splat_bidir(src_a, src_c, f_ac, f_ca, z_a, z_c, tt)
        den = den.detach()

        lin = (1.0 - tt) * img_a + tt * img_c
        base = torch.where(den >= 1e-5, splat[:, :3], lin).clamp(0.0, 1.0)
        parts = [img_a, img_c, base, den.clamp(0.0, 1.0)]
        if self.feat_enc is not None:
            parts.append(splat[:, 3:])
        parts += [f_ac, f_ca]
        res = self.synth(torch.cat(parts, dim=1))
        return torch.clamp(base + res, 0.0, 1.0)

    def memory_report_mib(self) -> dict:
        def _mib(m: nn.Module) -> float:
            return sum(p.numel() * p.element_size() for p in m.parameters()) / float(1 << 20)

        trainable = sum(p.numel() * p.element_size() for p in self.parameters() if p.requires_grad) / float(1 << 20)
        return {
            "raft_frozen_mib": round(_mib(self.raft), 2),
            "synth_trainable_mib": round(trainable, 2),
            "total_param_mib": round(_mib(self), 2),
            "budget_mib": VRAM_BUDGET_MIB,
            "within_budget_params_only": _mib(self) < VRAM_BUDGET_MIB,
        }


def load_raft_animerun(safetensors_path: Union[str, Path]) -> nn.Module:
    """Muat RAFT_AnimeRun v2 (runtime). Memakai pemetaan kunci yang sama dengan audit Gerbang 0."""
    import importlib.util

    import torchvision.models.optical_flow as tv_of

    audit_path = REPO_ROOT / "08_VISUAL_COMPARISON" / "gate0_flow_teacher_audit" / "audit_gate0_flow_teachers.py"
    spec = importlib.util.spec_from_file_location("_gate0_audit_keymap", audit_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"tidak dapat memuat {audit_path}")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)  # mengimpor lpips/gmflow/model: dibutuhkan hanya saat runtime
    raw_sd = audit.load_safetensors_pure(safetensors_path)
    mapped = {audit.map_animerun_raft_key(k): v for k, v in raw_sd.items()}
    m = tv_of.raft_large(weights=None)
    m.load_state_dict(mapped, strict=True)
    return m.eval()
