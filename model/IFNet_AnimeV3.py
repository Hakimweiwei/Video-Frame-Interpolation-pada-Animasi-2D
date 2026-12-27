"""
model/IFNet_AnimeV3.py — Arsitektur WF #30 Paket 30C (#395):
Pembungkus 1-pass atas `IFNet` (`model/IFNet_HDv3.py` byte-identik, tidak diubah) dengan:
  - Strict-load `flownet.pkl` pada skala `(16, 8, 4, 2, 1)`.
  - Buka `block2..4` + modul baru sejak G1 (`encode + block0..1` beku default).
  - Tanpa RGB residual dan tanpa head `Δflow` terpisah pasca-`block4`.
  - 3 Head Visibilitas Bertingkat (`vis2`, `vis3`, `vis4`):
      input 22 ch (`feat[8] + |w0 - w1|[3] + valid[2] + mask[1] + wf0[4] + wf1[4]`)
      -> `Conv3x3(22->16) -> SiLU -> Conv3x3(16->16, dil=2) -> SiLU -> Conv1x1(16->2)`
      -> sigmoid independen `(v0, v1)`.
  - Injeksi `block2->3` & `block3->4`:
      `feat_next = feat + upsample(Conv1x1_zero(vis))` (`2 -> 8`, HANYA proyeksi akhir zero-init).
  - Fusi akhir (`vis4`):
      `mask = sigmoid(mask_logit + 10.0 * a * (v0 - v1))` (`a` init `0.0`, `wd=0.0`, catat `alpha = 10.0 * a`).
  - WF #32 Paket A (#442):
      `set_trainable_blocks` mendukung allowlist `block1..4` (tolak `encode`/`block0`/duplikat/kosong/invalid fail-closed;
      default tetap `block2..4`). `forward_fullframe_crop` mengizinkan `block1` trainable (`encode`/`block0` tetap
      fail-closed `RuntimeError`) dengan opsi `block1_grad_ckpt: bool = False` (`use_reentrant=False` khusus di dalam
      `block1` pasca-downsample agar menghemat VRAM tanpa menyimpan tensor full-frame 24-ch); saat `block1` beku tetap
      menjalankan jalur `torch.no_grad()` bit-identik WF #31.

Invarian wajib:
  - `torch_on_import == False` (PEP 562 lazy `__getattr__`).
  - `0` statement `assert` produksi.
  - Step-0 FP32 parity `max |merged_v3 - merged_base| <= 1e-5`.
  - Gradien hidup & finite via BCE langsung ke `vis2/3/4` dan fusi akhir.
  - `forward()` inferensi 100% 0-GT (hanya menerima `x` dan `timestep`).
"""

from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SCHEMA_VERSION: str = "ifnet_anime_v3_ckpt_v1"
SCHEMA_VERSION_H2: str = "ifnet_anime_v3_h2_v1"
SCHEMA_VERSION_H2_V2: str = "ifnet_anime_v3_h2_v2"
SUPPORTED_SCHEMA_VERSIONS: Tuple[str, ...] = (SCHEMA_VERSION, SCHEMA_VERSION_H2, SCHEMA_VERSION_H2_V2)
ARCH_NAME: str = "ifnet_anime_v3"
WF30_PLAN_DIGEST_PREFIX: str = "23768f6b"

SCALE_10_LIST: Tuple[int, ...] = (16, 8, 4, 2, 1)
PAD_FACTOR_10: int = 128

VIS_INPUT_CHANNELS: int = 22  # feat[8] + |w0-w1|[3] + valid[2] + mask[1] + wf0[4] + wf1[4]
VIS_HIDDEN_CHANNELS: int = 16
VIS_OUT_CHANNELS: int = 2
FEAT_CHANNELS: int = 8
ALPHA_SCALE: float = 10.0

DEFAULT_GATE_BASE_CH: int = 24
GATE_INPUT_CHANNELS: int = 29
GATE_V2_INPUT_CHANNELS: int = 32
GATE_REFINE_LINE_CHANNELS: int = 4
GATE_V2_REFINE_CHANNELS: int = 15
GATE_V2_REFINE_EXTRA_CHANNELS: int = 6
SUPPORTED_GATE_ARCH_VERSIONS: Tuple[str, ...] = ("v1", "v2")

ALLOWED_BACKBONE_TRAINING_ONLY_PREFIXES: Tuple[str, ...] = ("teacher.", "caltime.")
DEFAULT_UNFROZEN_BLOCKS: Tuple[str, ...] = ("block2", "block3", "block4")
ALLOWED_UNFROZEN_BLOCKS: Tuple[str, ...] = ("block1", "block2", "block3", "block4")
ALL_BACKBONE_BLOCKS: Tuple[str, ...] = ("encode", "block0", "block1", "block2", "block3", "block4")

_NN_CLASSES_CACHE: Optional[Tuple[Any, Any, Any]] = None


def sha256_file(path: Path) -> str:
    """Hitung SHA-256 berkas secara streaming."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_gate_arch_version(value: Any) -> str:
    if not isinstance(value, str) or value not in SUPPORTED_GATE_ARCH_VERSIONS:
        raise ValueError(
            f"gate_arch_version wajib salah satu dari {SUPPORTED_GATE_ARCH_VERSIONS!r}, "
            f"diterima: {value!r} ({type(value).__name__})"
        )
    return value


def _require_gate_dropout(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"gate_dropout wajib float dalam [0.0, 1.0), diterima: {value!r} ({type(value).__name__})")
    v = float(value)
    if (not math.isfinite(v)) or v < 0.0 or v >= 1.0:
        raise ValueError(f"gate_dropout wajib finite dalam [0.0, 1.0), diterima: {v!r}")
    return v


def _resolve_detach_gate_in_flow(value: Optional[bool], gate_arch_version: str) -> bool:
    if value is None:
        return gate_arch_version == "v2"
    if not isinstance(value, bool):
        raise ValueError(
            f"detach_gate_in_flow wajib bool atau None, diterima: {value!r} ({type(value).__name__})"
        )
    return value


def _canonicalize_device(dev: Any) -> Any:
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


def _validate_primitive_tree(obj: Any, path: str = "root") -> Any:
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
    raise TypeError(f"Metadata checkpoint tidak aman untuk weights_only=True pada {path}: {type(obj).__name__}")


def load_backbone_weights_strict(backbone: Any, ckpt_path: Path) -> str:
    """Muat bobot `flownet.pkl` secara strict ke `IFNet` (hapus prefix `module.`, abaikan `teacher.`/`caltime.`)."""
    import torch

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint backbone RIFE tidak ditemukan: {p}")

    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    if isinstance(raw, Mapping) and "state_dict" in raw and isinstance(raw["state_dict"], Mapping):
        raw_sd = raw["state_dict"]
    elif isinstance(raw, Mapping):
        raw_sd = raw
    else:
        raise ValueError(f"Format checkpoint backbone tidak valid ({type(raw).__name__}): {p}")

    cleaned: Dict[str, Any] = {}
    for k, v in raw_sd.items():
        ks = str(k)
        if ks.startswith("module."):
            ks = ks[len("module.") :]
        if any(ks.startswith(pref) for pref in ALLOWED_BACKBONE_TRAINING_ONLY_PREFIXES):
            continue
        cleaned[ks] = v

    backbone.load_state_dict(cleaned, strict=True)
    return sha256_file(p)


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} wajib int non-bool, diterima: {val!r} ({type(val).__name__})")
    return int(val)


def compute_fullframe_crop_window(
    x0: int,
    y0: int,
    inner_h: int,
    inner_w: int,
    *,
    margin: int,
    full_h_pad: int,
    full_w_pad: int,
) -> Tuple[int, int, int, int]:
    """Hitung jendela outer `(cx0, cy0, cw, ch)` kelipatan-16 untuk training konteks full-frame M4.

    - Sisi `cw = min(full_w_pad, ((inner_w + 2*margin + 15)//16)*16 + 16)` (sama untuk `ch`).
    - Asal `cx0 = max(0, min(full_w_pad - cw, ((x0 - margin)//16)*16))` (geser ke dalam di dekat tepi, tidak menyempit).
    - Fail-closed `ValueError` jika input tidak valid atau tidak konsisten.
    """
    ix0 = _require_int(x0, "x0")
    iy0 = _require_int(y0, "y0")
    ih = _require_int(inner_h, "inner_h")
    iw = _require_int(inner_w, "inner_w")
    m = _require_int(margin, "margin")
    fhp = _require_int(full_h_pad, "full_h_pad")
    fwp = _require_int(full_w_pad, "full_w_pad")

    if ih <= 0 or iw <= 0:
        raise ValueError(f"inner_h/inner_w wajib > 0, diterima: {(ih, iw)}")
    if m < 0:
        raise ValueError(f"margin wajib >= 0, diterima: {m}")
    if fhp <= 0 or fwp <= 0 or (fhp % 16) != 0 or (fwp % 16) != 0:
        raise ValueError(f"full_h_pad/full_w_pad wajib > 0 dan kelipatan 16, diterima: {(fhp, fwp)}")
    if ix0 < 0 or iy0 < 0 or (ix0 + iw) > fwp or (iy0 + ih) > fhp:
        raise ValueError(
            f"Inner box ({ix0}, {iy0}, {ih}, {iw}) di luar batas frame ter-pad ({fhp}, {fwp})."
        )

    cw = min(fwp, ((iw + 2 * m + 15) // 16) * 16 + 16)
    ch = min(fhp, ((ih + 2 * m + 15) // 16) * 16 + 16)
    cx0 = max(0, min(fwp - cw, ((ix0 - m) // 16) * 16))
    cy0 = max(0, min(fhp - ch, ((iy0 - m) // 16) * 16))

    if (
        (cx0 % 16) != 0
        or (cy0 % 16) != 0
        or (cw % 16) != 0
        or (ch % 16) != 0
        or cx0 > ix0
        or cy0 > iy0
        or (cx0 + cw) < (ix0 + iw)
        or (cy0 + ch) < (iy0 + ih)
    ):
        raise ValueError(
            f"Jendela outer invalid {(cx0, cy0, cw, ch)} untuk inner {(ix0, iy0, ih, iw)} pada {(fhp, fwp)}."
        )
    return (cx0, cy0, cw, ch)


def _normalize_crop_offsets(offsets: Any, batch_size: int, name: str) -> List[int]:
    if isinstance(offsets, bool):
        raise ValueError(f"{name} tidak boleh bool.")
    if isinstance(offsets, (int, np.integer)):
        return [int(offsets)] * batch_size
    if hasattr(offsets, "tolist"):
        raw = offsets.tolist()
        if isinstance(raw, int):
            return [int(raw)] * batch_size
        seq = list(raw)
    elif isinstance(offsets, Sequence) and not isinstance(offsets, (str, bytes)):
        seq = list(offsets)
    else:
        raise ValueError(f"{name} wajib int atau sequence sepanjang batch ({batch_size}), diterima: {type(offsets).__name__}")
    if len(seq) != batch_size:
        raise ValueError(f"Panjang {name} ({len(seq)}) harus cocok batch ({batch_size}).")
    return [_require_int(v, f"{name}[{i}]") for i, v in enumerate(seq)]


def _fullframe_warp(
    src_full: Any,
    flow_crop: Any,
    cx0: Any,
    cy0: Any,
) -> Any:
    """Warp bilinear dari `src_full` `(B, C, H_full, W_full)` pada koordinat global untuk `flow_crop` `(B, 2, ch, cw)`.

    Identik dengan `model.warplayer.warp` (`align_corners=True`, `padding_mode="border"`),
    mendukung batch `B >= 1` dengan offset `(cx0, cy0)` per-sampel serta FP16 AMP.
    """
    import torch
    import torch.nn.functional as F

    if src_full.ndim != 4 or flow_crop.ndim != 4 or flow_crop.shape[1] != 2:
        raise ValueError(
            f"Bentuk input _fullframe_warp tidak valid: src_full={tuple(src_full.shape)}, flow_crop={tuple(flow_crop.shape)}"
        )
    b, _, full_h, full_w = src_full.shape
    bf, _, ch, cw = flow_crop.shape
    if bf != b:
        raise ValueError(f"Batch mismatch pada _fullframe_warp: src_full={b} vs flow_crop={bf}")
    if full_h < 2 or full_w < 2 or ch <= 0 or cw <= 0:
        raise ValueError(f"Dimensi tidak valid pada _fullframe_warp: full={(full_h, full_w)}, crop={(ch, cw)}")

    cx0_list = _normalize_crop_offsets(cx0, b, "cx0")
    cy0_list = _normalize_crop_offsets(cy0, b, "cy0")
    for i in range(b):
        if cx0_list[i] < 0 or cy0_list[i] < 0 or (cx0_list[i] + cw) > full_w or (cy0_list[i] + ch) > full_h:
            raise ValueError(
                f"Offset crop sampel {i} ({cx0_list[i]}, {cy0_list[i]}, {cw}, {ch}) di luar full ({full_h}, {full_w})."
            )

    dev = flow_crop.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        lin_x = torch.linspace(-1.0, 1.0, full_w, device=dev, dtype=torch.float32)
        lin_y = torch.linspace(-1.0, 1.0, full_h, device=dev, dtype=torch.float32)
        gx_base = torch.stack([lin_x[c : c + cw] for c in cx0_list], dim=0).view(b, 1, 1, cw).expand(b, 1, ch, cw)
        gy_base = torch.stack([lin_y[c : c + ch] for c in cy0_list], dim=0).view(b, 1, ch, 1).expand(b, 1, ch, cw)

        flow_f = flow_crop.float()
        sx = (float(full_w) - 1.0) / 2.0
        sy = (float(full_h) - 1.0) / 2.0
        g = torch.cat([gx_base + flow_f[:, 0:1] / sx, gy_base + flow_f[:, 1:2] / sy], dim=1).permute(0, 2, 3, 1)

        src_in = src_full if src_full.dtype == torch.float32 else src_full.float()
        out = F.grid_sample(input=src_in, grid=g, mode="bilinear", padding_mode="border", align_corners=True)
    if out.dtype != src_full.dtype:
        out = out.to(dtype=src_full.dtype)
    return out


def _compute_in_bounds_valid_crop(
    flow_2_crop: Any,
    orig_hw: Tuple[int, int],
    cx0: Any,
    cy0: Any,
) -> Any:
    """Peta validitas in-bounds (`1.0` dalam batas, `0.0` di luar) pada koordinat global `orig_hw` untuk crop `(cx0, cy0)`."""
    import torch

    if flow_2_crop.ndim != 4 or flow_2_crop.shape[1] != 2:
        raise ValueError(f"flow_2_crop wajib (B, 2, ch, cw), diterima: {tuple(flow_2_crop.shape)}")
    b, _, ch, cw = flow_2_crop.shape
    orig_h, orig_w = _require_int(orig_hw[0], "orig_h"), _require_int(orig_hw[1], "orig_w")
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"orig_hw wajib > 0, diterima: {orig_hw}")

    cx0_list = _normalize_crop_offsets(cx0, b, "cx0")
    cy0_list = _normalize_crop_offsets(cy0, b, "cy0")

    with torch.amp.autocast(device_type=flow_2_crop.device.type, enabled=False):
        f = flow_2_crop.float()
        cx_t = torch.tensor(cx0_list, device=f.device, dtype=torch.float32).view(b, 1, 1, 1)
        cy_t = torch.tensor(cy0_list, device=f.device, dtype=torch.float32).view(b, 1, 1, 1)
        xx = cx_t + torch.arange(cw, device=f.device, dtype=torch.float32).view(1, 1, 1, cw)
        yy = cy_t + torch.arange(ch, device=f.device, dtype=torch.float32).view(1, 1, ch, 1)
        tx = xx + f[:, 0:1]
        ty = yy + f[:, 1:2]
        in_src = (
            (tx >= 0.0)
            & (tx <= float(orig_w - 1))
            & (ty >= 0.0)
            & (ty <= float(orig_h - 1))
            & (xx >= 0.0)
            & (xx < float(orig_w))
            & (yy >= 0.0)
            & (yy < float(orig_h))
        )
    return in_src.to(dtype=flow_2_crop.dtype)


def _parse_boxes_b4(boxes: Any, batch_size: int, name: str) -> List[Tuple[int, int, int, int]]:
    """Parse `(B, 4)` (atau `(4,)` saat `B == 1`) ke list tuple `(x0, y0, h, w)` / `(cx0, cy0, cw, ch)`."""
    if hasattr(boxes, "tolist"):
        raw = boxes.tolist()
    elif isinstance(boxes, Sequence) and not isinstance(boxes, (str, bytes)):
        raw = list(boxes)
    else:
        raise ValueError(f"{name} wajib sequence/tensor berbentuk (B, 4), diterima: {type(boxes).__name__}")

    if len(raw) == 4 and batch_size == 1 and not isinstance(raw[0], (list, tuple)):
        rows = [raw]
    else:
        rows = list(raw)

    if len(rows) != batch_size:
        raise ValueError(f"Jumlah baris {name} ({len(rows)}) tidak cocok batch ({batch_size}).")
    out: List[Tuple[int, int, int, int]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError(f"{name}[{i}] wajib berisi 4 bilangan bulat, diterima: {row!r}")
        out.append(
            (
                _require_int(row[0], f"{name}[{i}][0]"),
                _require_int(row[1], f"{name}[{i}][1]"),
                _require_int(row[2], f"{name}[{i}][2]"),
                _require_int(row[3], f"{name}[{i}][3]"),
            )
        )
    return out


def _build_nn_classes() -> Tuple[Any, Any, Any]:
    """Bangun dan cache kelas `VisibilityHead`, `DamageGateNet`, & `IFNetAnimeV3` secara lazy (zero top-level torch import)."""
    global _NN_CLASSES_CACHE
    if _NN_CLASSES_CACHE is not None:
        return _NN_CLASSES_CACHE

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from model.IFNet_HDv3 import IFNet
    from model.warplayer import warp

    def _gn_groups(channels: int) -> int:
        for g in (8, 4, 2, 1):
            if (channels % g) == 0:
                return g
        return 1

    def _sobel_edge_mag(img_rgb: torch.Tensor, *, norm: float = 8.0) -> torch.Tensor:
        """Hitung magnitudo tepi Sobel luminans (B, 1, H, W) secara deterministik 0-parameter (FP32)."""
        with torch.amp.autocast(device_type=img_rgb.device.type, enabled=False):
            x = img_rgb.float()
            luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            denom = float(norm)
            kx = torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                device=x.device,
                dtype=torch.float32,
            ).view(1, 1, 3, 3) / denom
            ky = torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                device=x.device,
                dtype=torch.float32,
            ).view(1, 1, 3, 3) / denom
            lp = F.pad(luma, (1, 1, 1, 1), mode="replicate")
            gx = F.conv2d(lp, kx)
            gy = F.conv2d(lp, ky)
            mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        return mag.to(dtype=img_rgb.dtype)

    def _local_ssim_fp32(
        a_rgb: torch.Tensor,
        b_rgb: torch.Tensor,
        *,
        sigma: float = 2.5,
    ) -> torch.Tensor:
        """Hitung peta SSIM lokal (B, 1, H, W) FP32 0-parameter dengan kernel Gaussian separabel (C1=0.01^2, C2=0.03^2)."""
        with torch.amp.autocast(device_type=a_rgb.device.type, enabled=False):
            a = a_rgb.float()
            b = b_rgb.float()
            c = int(a.shape[1])
            sig = float(sigma)
            rad = max(1, int(math.ceil(3.0 * sig)))
            coords = torch.arange(-rad, rad + 1, device=a.device, dtype=torch.float32)
            k1d = torch.exp(-0.5 * (coords / sig) ** 2)
            k1d = k1d / k1d.sum()
            kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous()
            kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous()

            def _gblur(t: torch.Tensor) -> torch.Tensor:
                th = F.conv2d(F.pad(t, (rad, rad, 0, 0), mode="replicate"), kh, groups=c)
                return F.conv2d(F.pad(th, (0, 0, rad, rad), mode="replicate"), kv, groups=c)

            mu_a = _gblur(a)
            mu_b = _gblur(b)
            mu_a2 = mu_a * mu_a
            mu_b2 = mu_b * mu_b
            mu_ab = mu_a * mu_b
            sig_a2 = torch.clamp(_gblur(a * a) - mu_a2, min=0.0)
            sig_b2 = torch.clamp(_gblur(b * b) - mu_b2, min=0.0)
            sig_ab = _gblur(a * b) - mu_ab
            c1_val = 0.01 * 0.01
            c2_val = 0.03 * 0.03
            num = (2.0 * mu_ab + c1_val) * (2.0 * sig_ab + c2_val)
            den = (mu_a2 + mu_b2 + c1_val) * (sig_a2 + sig_b2 + c2_val) + 1e-12
            return (num / den).mean(dim=1, keepdim=True)

    def _dark_ridge_mag(img_rgb: torch.Tensor, *, kernel_size: int = 11) -> torch.Tensor:
        """Hitung peta dark-ridge luminans `relu(box_mean_11x11_replicate(luma) - luma)` (B, 1, H, W) FP32 0-parameter."""
        with torch.amp.autocast(device_type=img_rgb.device.type, enabled=False):
            x = img_rgb.float()
            luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            ks = int(kernel_size)
            pad = ks // 2
            lp = F.pad(luma, (pad, pad, pad, pad), mode="replicate")
            local_mean = F.avg_pool2d(lp, kernel_size=ks, stride=1)
            return F.relu(local_mean - luma)

    def _flow_spatial_grad_mag(flow_4: torch.Tensor) -> torch.Tensor:
        """Hitung magnitudo gradien spasial flow 2-arah (B, 2, H, W) ternormalisasi (/64) tanpa parameter."""
        with torch.amp.autocast(device_type=flow_4.device.type, enabled=False):
            f = flow_4.float() / 64.0
            fp = F.pad(f, (1, 1, 1, 1), mode="replicate")
            dx = 0.5 * (fp[:, :, 1:-1, 2:] - fp[:, :, 1:-1, :-2])
            dy = 0.5 * (fp[:, :, 2:, 1:-1] - fp[:, :, :-2, 1:-1])
            g0 = torch.sqrt((dx[:, 0:2] ** 2 + dy[:, 0:2] ** 2).sum(dim=1, keepdim=True) + 1e-8)
            g1 = torch.sqrt((dx[:, 2:4] ** 2 + dy[:, 2:4] ** 2).sum(dim=1, keepdim=True) + 1e-8)
            out = torch.cat([g0, g1], dim=1)
        return out.to(dtype=flow_4.dtype)

    class DamageGateNet(nn.Module):
        """Edge-aware DamageGateNet (0-GT): UNet 4-skala (GroupNorm+SiLU) pada 1/2 res + head refine full-res residual.

        - `gate_arch_version="v1"` (default WF #33): input 29 ch, refine 1-layer (5 ch -> 16 -> 1),
          `out_half` & `refine_out` zero-init (`gate_prob == 0.5` eksak di step-0).
        - `gate_arch_version="v2"` (WF #34): input 32 ch, `Dropout2d(gate_dropout)` khusus di bottleneck,
          `d1_proj` (1x1 c1->8), refine 2-layer full-res (`15 -> 24 -> 24 -> 1` dengan GroupNorm+SiLU),
          dan inisialisasi `normal_(std=0.02)` + `zeros_(bias)` pada `out_half` & `refine_out` agar gradien
          UNet langsung hidup sejak step-0 (tetap parity eksak karena `delta_flow == 0.0` di step-0).
        """

        def __init__(
            self,
            in_channels: Optional[int] = None,
            base_channels: int = DEFAULT_GATE_BASE_CH,
            refine_hidden: int = 16,
            gate_arch_version: str = "v1",
            gate_dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.gate_arch_version = _require_gate_arch_version(gate_arch_version)
            self.gate_dropout = _require_gate_dropout(gate_dropout)
            default_in_ch = GATE_V2_INPUT_CHANNELS if self.gate_arch_version == "v2" else GATE_INPUT_CHANNELS
            eff_in_ch = default_in_ch if in_channels is None else _require_int(in_channels, "in_channels")
            self.in_channels = eff_in_ch
            self.base_channels = _require_int(base_channels, "base_channels")
            if self.in_channels <= 0 or self.base_channels <= 0:
                raise ValueError(f"in_channels/base_channels wajib > 0: {(self.in_channels, self.base_channels)}")

            c1 = self.base_channels
            c2 = self.base_channels * 2
            c3 = self.base_channels * 3
            c4 = self.base_channels * 4

            def _conv_block(ci: int, co: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
                return nn.Sequential(
                    nn.Conv2d(ci, co, kernel_size=3, stride=stride, padding=1, bias=True),
                    nn.GroupNorm(_gn_groups(co), co),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(co, co, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=True),
                    nn.GroupNorm(_gn_groups(co), co),
                    nn.SiLU(inplace=True),
                )

            def _dec_block(ci: int, co: int) -> nn.Sequential:
                return nn.Sequential(
                    nn.Conv2d(ci, co, kernel_size=3, stride=1, padding=1, bias=True),
                    nn.GroupNorm(_gn_groups(co), co),
                    nn.SiLU(inplace=True),
                )

            self.enc1 = _conv_block(self.in_channels, c1, stride=1)
            self.enc2 = _conv_block(c1, c2, stride=2)
            self.enc3 = _conv_block(c2, c3, stride=2)
            self.bottleneck = _conv_block(c3, c4, stride=2, dilation=2)
            self.bottleneck_drop = nn.Dropout2d(p=self.gate_dropout) if self.gate_dropout > 0.0 else None

            self.dec3 = _dec_block(c4 + c3, c3)
            self.dec2 = _dec_block(c3 + c2, c2)
            self.dec1 = _dec_block(c2 + c1, c1)
            self.out_half = nn.Conv2d(c1, 1, kernel_size=1, stride=1, padding=0, bias=True)

            if self.gate_arch_version == "v2":
                nn.init.normal_(self.out_half.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.out_half.bias)
                self.d1_proj = nn.Conv2d(c1, 8, kernel_size=1, stride=1, padding=0, bias=True)
                rh_v2 = 24
                self.refine_net = nn.Sequential(
                    nn.Conv2d(GATE_V2_REFINE_CHANNELS, rh_v2, kernel_size=3, stride=1, padding=1, bias=True),
                    nn.GroupNorm(_gn_groups(rh_v2), rh_v2),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(rh_v2, rh_v2, kernel_size=3, stride=1, padding=1, bias=True),
                    nn.GroupNorm(_gn_groups(rh_v2), rh_v2),
                    nn.SiLU(inplace=True),
                )
                self.refine_out = nn.Conv2d(rh_v2, 1, kernel_size=1, stride=1, padding=0, bias=True)
                nn.init.normal_(self.refine_out.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.refine_out.bias)
                self.expected_refine_extra_channels = GATE_V2_REFINE_EXTRA_CHANNELS
            else:
                nn.init.zeros_(self.out_half.weight)
                nn.init.zeros_(self.out_half.bias)
                # Head refine full-res residual: [up(gate_logits_half)(1) + 4 peta garis full-res] -> delta_logit
                rh = max(4, int(refine_hidden))
                self.refine_conv1 = nn.Conv2d(
                    1 + GATE_REFINE_LINE_CHANNELS, rh, kernel_size=3, stride=1, padding=1, bias=True
                )
                self.refine_act1 = nn.SiLU(inplace=True)
                self.refine_out = nn.Conv2d(rh, 1, kernel_size=1, stride=1, padding=0, bias=True)
                nn.init.zeros_(self.refine_out.weight)
                nn.init.zeros_(self.refine_out.bias)
                self.expected_refine_extra_channels = GATE_REFINE_LINE_CHANNELS

        def forward(
            self,
            x_full: torch.Tensor,
            line_maps_full: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if x_full.ndim != 4 or x_full.shape[1] != self.in_channels:
                raise ValueError(
                    f"Input DamageGateNet wajib (B, {self.in_channels}, H, W), diterima: {tuple(x_full.shape)}"
                )
            if line_maps_full.ndim != 4 or line_maps_full.shape[1] != self.expected_refine_extra_channels:
                raise ValueError(
                    f"line_maps_full wajib (B, {self.expected_refine_extra_channels}, H, W), "
                    f"diterima: {tuple(line_maps_full.shape)}"
                )
            _, _, full_h, full_w = x_full.shape
            if line_maps_full.shape[0] != x_full.shape[0] or line_maps_full.shape[-2:] != (full_h, full_w):
                raise ValueError(
                    f"Dimensi spasial/batch line_maps_full {tuple(line_maps_full.shape)} tidak cocok dengan "
                    f"x_full {tuple(x_full.shape)}"
                )
            half_h = max(1, full_h // 2)
            half_w = max(1, full_w // 2)
            x_half = F.interpolate(x_full, size=(half_h, half_w), mode="bilinear", align_corners=False)

            e1 = self.enc1(x_half)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            b4 = self.bottleneck(e3)
            if self.bottleneck_drop is not None:
                b4 = self.bottleneck_drop(b4)

            d3 = self.dec3(torch.cat([F.interpolate(b4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
            d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
            d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

            gate_logits_half = self.out_half(d1)
            up_logits = F.interpolate(gate_logits_half, size=(full_h, full_w), mode="bilinear", align_corners=False)
            if self.gate_arch_version == "v2":
                up_d1_proj = F.interpolate(self.d1_proj(d1), size=(full_h, full_w), mode="bilinear", align_corners=False)
                ref_in = torch.cat([up_logits, up_d1_proj, line_maps_full], dim=1)
                ref_delta = self.refine_out(self.refine_net(ref_in))
            else:
                ref_in = torch.cat([up_logits, line_maps_full], dim=1)
                ref_delta = self.refine_out(self.refine_act1(self.refine_conv1(ref_in)))
            gate_logits_full = up_logits + ref_delta
            gate_prob = torch.sigmoid(gate_logits_full)
            return gate_logits_half, gate_logits_full, gate_prob

    class VisibilityHead(nn.Module):
        """Head visibilitas dua sisi: 22ch -> Conv3x3(16) -> SiLU -> Conv3x3(16,dil=2) -> SiLU -> Conv1x1(2).

        TIDAK diinisialisasi nol agar gradien BCE langsung mengalir hidup pada step-0.
        """

        def __init__(
            self,
            in_channels: int = VIS_INPUT_CHANNELS,
            hidden_channels: int = VIS_HIDDEN_CHANNELS,
            out_channels: int = VIS_OUT_CHANNELS,
        ) -> None:
            super().__init__()
            self.in_channels = int(in_channels)
            self.hidden_channels = int(hidden_channels)
            self.out_channels = int(out_channels)
            self.conv1 = nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=3, stride=1, padding=1, bias=True)
            self.act1 = nn.SiLU(inplace=True)
            self.conv2 = nn.Conv2d(
                self.hidden_channels,
                self.hidden_channels,
                kernel_size=3,
                stride=1,
                padding=2,
                dilation=2,
                bias=True,
            )
            self.act2 = nn.SiLU(inplace=True)
            self.conv_out = nn.Conv2d(self.hidden_channels, self.out_channels, kernel_size=1, stride=1, padding=0, bias=True)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            if x.ndim != 4 or x.shape[1] != self.in_channels:
                raise ValueError(
                    f"Input VisibilityHead wajib (B, {self.in_channels}, H, W), diterima: {tuple(x.shape)}"
                )
            h = self.act1(self.conv1(x))
            h = self.act2(self.conv2(h))
            logits = self.conv_out(h)
            probs = torch.sigmoid(logits)
            return logits, probs

    class IFNetAnimeV3(nn.Module):
        """Pembungkus 1-pass `IFNet_HDv3` (16,8,4,2,1) + vis2/3/4 + injeksi zero-init + fusi `alpha*(v0-v1)`."""

        def __init__(
            self,
            *,
            unfrozen_blocks: Sequence[str] = DEFAULT_UNFROZEN_BLOCKS,
            enable_gated_residual_flow: bool = False,
            gate_base_ch: int = DEFAULT_GATE_BASE_CH,
            twin_grad_ckpt: bool = False,
            gate_arch_version: str = "v1",
            detach_gate_in_flow: Optional[bool] = None,
            gate_dropout: float = 0.0,
            enable_gated_twin_mask: bool = False,
        ) -> None:
            super().__init__()
            if not isinstance(enable_gated_residual_flow, bool):
                raise ValueError(
                    f"enable_gated_residual_flow wajib bool, diterima: {enable_gated_residual_flow!r} "
                    f"({type(enable_gated_residual_flow).__name__})"
                )
            if not isinstance(twin_grad_ckpt, bool):
                raise ValueError(
                    f"twin_grad_ckpt wajib bool, diterima: {twin_grad_ckpt!r} ({type(twin_grad_ckpt).__name__})"
                )
            if not isinstance(enable_gated_twin_mask, bool):
                raise ValueError(
                    f"enable_gated_twin_mask wajib bool, diterima: {enable_gated_twin_mask!r} "
                    f"({type(enable_gated_twin_mask).__name__})"
                )
            if enable_gated_twin_mask and not enable_gated_residual_flow:
                raise ValueError(
                    "enable_gated_twin_mask=True mewajibkan enable_gated_residual_flow=True."
                )
            eff_gate_base_ch = _require_int(gate_base_ch, "gate_base_ch")
            if eff_gate_base_ch <= 0:
                raise ValueError(f"gate_base_ch wajib > 0, diterima: {eff_gate_base_ch}")
            eff_gate_arch = _require_gate_arch_version(gate_arch_version)
            eff_detach_gate = _resolve_detach_gate_in_flow(detach_gate_in_flow, eff_gate_arch)
            eff_gate_dropout = _require_gate_dropout(gate_dropout)

            self.enable_gated_residual_flow: bool = enable_gated_residual_flow
            self.gate_base_ch: int = eff_gate_base_ch
            self.twin_grad_ckpt: bool = twin_grad_ckpt
            self.gate_arch_version: str = eff_gate_arch
            self.detach_gate_in_flow: bool = eff_detach_gate
            self.gate_dropout: float = eff_gate_dropout
            self.enable_gated_twin_mask: bool = enable_gated_twin_mask
            if enable_gated_residual_flow:
                self.schema_version: str = (
                    SCHEMA_VERSION_H2_V2 if eff_gate_arch == "v2" else SCHEMA_VERSION_H2
                )
            else:
                self.schema_version = SCHEMA_VERSION

            self.backbone = IFNet()

            # 3 head visibilitas bertingkat (block2, block3, block4) — tidak zero-init
            self.vis2 = VisibilityHead()
            self.vis3 = VisibilityHead()
            self.vis4 = VisibilityHead()

            # Proyeksi injeksi 2 -> 8 HANYA lapisan akhir yang zero-init (menjaga step-0 parity)
            self.inj_2to3 = nn.Conv2d(VIS_OUT_CHANNELS, FEAT_CHANNELS, kernel_size=1, stride=1, padding=0, bias=True)
            self.inj_3to4 = nn.Conv2d(VIS_OUT_CHANNELS, FEAT_CHANNELS, kernel_size=1, stride=1, padding=0, bias=True)
            nn.init.zeros_(self.inj_2to3.weight)
            nn.init.zeros_(self.inj_2to3.bias)
            nn.init.zeros_(self.inj_3to4.weight)
            nn.init.zeros_(self.inj_3to4.bias)

            # Skala fusi akhir: alpha = 10.0 * a, dengan a init 0.0 & weight_decay = 0.0
            self.alpha_raw = nn.Parameter(torch.zeros(1, dtype=torch.float32))

            if self.enable_gated_residual_flow:
                self.res_block2 = copy.deepcopy(self.backbone.block2)
                self.res_block3 = copy.deepcopy(self.backbone.block3)
                self.res_block4 = copy.deepcopy(self.backbone.block4)
                self.damage_gate = DamageGateNet(
                    in_channels=GATE_V2_INPUT_CHANNELS if self.gate_arch_version == "v2" else GATE_INPUT_CHANNELS,
                    base_channels=self.gate_base_ch,
                    gate_arch_version=self.gate_arch_version,
                    gate_dropout=self.gate_dropout,
                )
            else:
                self.res_block2 = None
                self.res_block3 = None
                self.res_block4 = None
                self.damage_gate = None

            self.unfrozen_blocks: Tuple[str, ...] = ()
            self.set_trainable_blocks(unfrozen_blocks)

        def sync_twin_from_backbone(self) -> None:
            """Salin bobot `backbone.block2..4` secara persis ke `res_block2..4` (mode H2) agar step-0 delta_flow == 0."""
            if not self.enable_gated_residual_flow:
                raise RuntimeError("sync_twin_from_backbone hanya tersedia saat enable_gated_residual_flow=True.")
            self.res_block2.load_state_dict(self.backbone.block2.state_dict(), strict=True)
            self.res_block3.load_state_dict(self.backbone.block3.state_dict(), strict=True)
            self.res_block4.load_state_dict(self.backbone.block4.state_dict(), strict=True)

        def h2_param_groups(self) -> Dict[str, List[nn.Parameter]]:
            """Kembalikan partisi parameter trainable H2 dengan kunci eksplisit `{"twin", "gate", "vis"}`."""
            if not self.enable_gated_residual_flow:
                raise RuntimeError("h2_param_groups hanya tersedia saat enable_gated_residual_flow=True.")
            twin_params = [
                p
                for mod in (self.res_block2, self.res_block3, self.res_block4)
                for p in mod.parameters()
            ]
            gate_params = list(self.damage_gate.parameters())
            vis_params = [
                p
                for mod in (self.vis2, self.vis3, self.vis4, self.inj_2to3, self.inj_3to4)
                for p in mod.parameters()
            ] + [self.alpha_raw]
            return {"twin": twin_params, "gate": gate_params, "vis": vis_params}

        @staticmethod
        def _build_gate_inputs(
            img0_c: torch.Tensor,
            img1_c: torch.Tensor,
            w0_b: torch.Tensor,
            w1_b: torch.Tensor,
            pred_b: torch.Tensor,
            mask_prob_b: torch.Tensor,
            flow_b: torch.Tensor,
            *,
            gate_arch_version: str = "v1",
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Susun kanal input inferensi DamageGateNet (29 ch v1 / 32 ch v2) & peta refine full-res (100% 0-GT)."""
            if gate_arch_version == "v2":
                with torch.amp.autocast(device_type=img0_c.device.type, enabled=False):
                    i0_f = img0_c.float()
                    i1_f = img1_c.float()
                    w0_f = w0_b.float()
                    w1_f = w1_b.float()
                    pred_f = pred_b.float()
                    mask_f = mask_prob_b.float()
                    flow_f = flow_b.float()

                    abs_w = torch.abs(w0_f - w1_f)
                    abs_w_mean = abs_w.mean(dim=1, keepdim=True)
                    abs_img_mean = torch.abs(i0_f - i1_f).mean(dim=1, keepdim=True)
                    flow_norm = flow_f / 64.0
                    mag0 = torch.sqrt((flow_f[:, 0:2] ** 2).sum(dim=1, keepdim=True) + 1e-8) / 64.0
                    mag1 = torch.sqrt((flow_f[:, 2:4] ** 2).sum(dim=1, keepdim=True) + 1e-8) / 64.0
                    flow_mag = torch.cat([mag0, mag1], dim=1)
                    flow_sgrad = _flow_spatial_grad_mag(flow_f)

                    sobel4_pred = _sobel_edge_mag(pred_f, norm=4.0)
                    sobel4_w0 = _sobel_edge_mag(w0_f, norm=4.0)
                    sobel4_w1 = _sobel_edge_mag(w1_f, norm=4.0)
                    abs_sobel4_w = torch.abs(sobel4_w0 - sobel4_w1)
                    sobel4_i0 = _sobel_edge_mag(i0_f, norm=4.0)
                    sobel4_i1 = _sobel_edge_mag(i1_f, norm=4.0)

                    ssim_w0w1 = _local_ssim_fp32(w0_f, w1_f, sigma=2.5)
                    one_minus_ssim_w0w1 = torch.clamp(1.0 - ssim_w0w1, 0.0, 2.0) * 0.5
                    rel_abs_w = torch.clamp(abs_w_mean / (0.5 * (sobel4_w0 + sobel4_w1) + 0.05), 0.0, 5.0) / 5.0
                    dark_ridge_pred = _dark_ridge_mag(pred_f, kernel_size=11)

                    gate_in_32 = torch.cat(
                        [
                            i0_f,
                            i1_f,
                            w0_f,
                            w1_f,
                            abs_w,
                            abs_img_mean,
                            mask_f,
                            flow_norm,
                            flow_mag,
                            flow_sgrad,
                            sobel4_pred,
                            abs_sobel4_w,
                            sobel4_i0,
                            sobel4_i1,
                            one_minus_ssim_w0w1,
                            rel_abs_w,
                            dark_ridge_pred,
                        ],
                        dim=1,
                    ).to(dtype=img0_c.dtype)
                    refine_extra_6 = torch.cat(
                        [
                            sobel4_pred,
                            abs_sobel4_w,
                            dark_ridge_pred,
                            abs_w_mean,
                            one_minus_ssim_w0w1,
                            rel_abs_w,
                        ],
                        dim=1,
                    ).to(dtype=img0_c.dtype)
                return gate_in_32, refine_extra_6

            abs_w = torch.abs(w0_b - w1_b)
            abs_img_mean = torch.abs(img0_c - img1_c).mean(dim=1, keepdim=True)
            flow_norm = flow_b / 64.0
            with torch.amp.autocast(device_type=flow_b.device.type, enabled=False):
                f_f = flow_b.float()
                mag0 = torch.sqrt((f_f[:, 0:2] ** 2).sum(dim=1, keepdim=True) + 1e-8) / 64.0
                mag1 = torch.sqrt((f_f[:, 2:4] ** 2).sum(dim=1, keepdim=True) + 1e-8) / 64.0
                flow_mag = torch.cat([mag0, mag1], dim=1).to(dtype=flow_b.dtype)
            flow_sgrad = _flow_spatial_grad_mag(flow_b)
            sobel_pred = _sobel_edge_mag(pred_b, norm=8.0)
            sobel_w0 = _sobel_edge_mag(w0_b, norm=8.0)
            sobel_w1 = _sobel_edge_mag(w1_b, norm=8.0)
            abs_sobel_w = torch.abs(sobel_w0 - sobel_w1)
            sobel_i0 = _sobel_edge_mag(img0_c, norm=8.0)
            sobel_i1 = _sobel_edge_mag(img1_c, norm=8.0)
            line_maps_full = torch.cat([sobel_pred, abs_sobel_w, sobel_i0, sobel_i1], dim=1)
            gate_in_29 = torch.cat(
                [
                    img0_c,
                    img1_c,
                    w0_b,
                    w1_b,
                    abs_w,
                    abs_img_mean,
                    mask_prob_b,
                    flow_norm,
                    flow_mag,
                    flow_sgrad,
                    line_maps_full,
                ],
                dim=1,
            )
            return gate_in_29, line_maps_full

        @property
        def alpha(self) -> torch.Tensor:
            return self.alpha_raw * ALPHA_SCALE

        def set_trainable_blocks(self, unfrozen_blocks: Sequence[str] = DEFAULT_UNFROZEN_BLOCKS) -> None:
            """Bekukan seluruh backbone lalu buka hanya blok allowlist `block1..4` yang diminta; modul baru selalu trainable."""
            if isinstance(unfrozen_blocks, (str, bytes)) or not isinstance(unfrozen_blocks, Sequence):
                raise ValueError(
                    f"unfrozen_blocks wajib sequence nama blok (bukan str/bytes), diterima: {type(unfrozen_blocks).__name__}"
                )
            cleaned: List[str] = []
            for idx, item in enumerate(unfrozen_blocks):
                if not isinstance(item, str):
                    raise ValueError(
                        f"unfrozen_blocks[{idx}] wajib str, diterima: {item!r} ({type(item).__name__})"
                    )
                cleaned.append(item.strip())
            requested = tuple(cleaned)
            if not requested:
                raise ValueError(
                    f"unfrozen_blocks tidak boleh kosong. Allowlist WF #32: {ALLOWED_UNFROZEN_BLOCKS}"
                )
            seen = set()
            dups: List[str] = []
            for b in requested:
                if b in seen:
                    dups.append(b)
                seen.add(b)
            if dups:
                raise ValueError(f"Duplikat nama blok pada unfrozen_blocks tidak diizinkan: {dups}")
            invalid = [b for b in requested if b not in ALLOWED_UNFROZEN_BLOCKS]
            if invalid:
                raise ValueError(
                    f"Nama blok backbone tidak diizinkan untuk unfrozen_blocks: {invalid}. "
                    f"Allowlist: {ALLOWED_UNFROZEN_BLOCKS} (encode/block0 wajib tetap beku)."
                )
            self.unfrozen_blocks = requested

            for p in self.backbone.parameters():
                p.requires_grad = False
            if self.enable_gated_residual_flow:
                # Mode H2: seluruh backbone asli wajib beku & eval; res_block2..4 + damage_gate + vis/inj/alpha trainable
                for mod in (self.res_block2, self.res_block3, self.res_block4, self.damage_gate):
                    for p in mod.parameters():
                        p.requires_grad = True
                    mod.train(self.training)
            else:
                for name in self.unfrozen_blocks:
                    mod = getattr(self.backbone, name)
                    for p in mod.parameters():
                        p.requires_grad = True

            for mod in (self.vis2, self.vis3, self.vis4, self.inj_2to3, self.inj_3to4):
                for p in mod.parameters():
                    p.requires_grad = True
            self.alpha_raw.requires_grad = True

            # Set eval mode untuk blok beku & sinkronkan mode blok terbuka dengan self.training
            for name in ALL_BACKBONE_BLOCKS:
                mod = getattr(self.backbone, name)
                if (not self.enable_gated_residual_flow) and (name in self.unfrozen_blocks):
                    mod.train(self.training)
                else:
                    mod.eval()

        def train(self, mode: bool = True):
            super().train(mode)
            if mode:
                for name in ALL_BACKBONE_BLOCKS:
                    if self.enable_gated_residual_flow or (name not in self.unfrozen_blocks):
                        getattr(self.backbone, name).eval()
            return self

        def get_optimizer_param_groups(
            self,
            *,
            base_lr: float = 3e-5,
            weight_decay: float = 1e-4,
            new_module_lr_scale: float = 10.0,
            coarse_lr_scale: float = 0.25,
        ) -> List[Dict[str, Any]]:
            """Susun parameter groups selaras resep terkunci WF #30:
            backbone `block2..4` LR `3e-5`, modul baru (`vis2/3/4`, `inj`, `alpha_raw`) LR `3e-4`,
            `weight_decay=1e-4` pada bobot conv, dan `weight_decay=0.0` pada `alpha_raw` serta bias/1D.
            """
            coarse_decay: List[nn.Parameter] = []
            coarse_no_decay: List[nn.Parameter] = []
            fine_decay: List[nn.Parameter] = []
            fine_no_decay: List[nn.Parameter] = []
            twin_decay: List[nn.Parameter] = []
            twin_no_decay: List[nn.Parameter] = []
            gate_decay: List[nn.Parameter] = []
            gate_no_decay: List[nn.Parameter] = []
            new_decay: List[nn.Parameter] = []
            new_no_decay: List[nn.Parameter] = []
            alpha_params: List[nn.Parameter] = []

            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                is_no_decay = name.endswith(".bias") or p.ndim <= 1
                if name == "alpha_raw":
                    alpha_params.append(p)
                elif name.startswith(("backbone.encode.", "backbone.block0.", "backbone.block1.")):
                    (coarse_no_decay if is_no_decay else coarse_decay).append(p)
                elif name.startswith("backbone."):
                    (fine_no_decay if is_no_decay else fine_decay).append(p)
                elif name.startswith(("res_block2.", "res_block3.", "res_block4.")):
                    (twin_no_decay if is_no_decay else twin_decay).append(p)
                elif name.startswith("damage_gate."):
                    (gate_no_decay if is_no_decay else gate_decay).append(p)
                else:
                    (new_no_decay if is_no_decay else new_decay).append(p)

            groups: List[Dict[str, Any]] = []
            if coarse_decay:
                groups.append(
                    {
                        "name": "backbone_coarse",
                        "params": coarse_decay,
                        "lr": float(base_lr) * float(coarse_lr_scale),
                        "weight_decay": float(weight_decay),
                    }
                )
            if coarse_no_decay:
                groups.append(
                    {
                        "name": "backbone_coarse_no_decay",
                        "params": coarse_no_decay,
                        "lr": float(base_lr) * float(coarse_lr_scale),
                        "weight_decay": 0.0,
                    }
                )
            if fine_decay:
                groups.append(
                    {
                        "name": "backbone_fine",
                        "params": fine_decay,
                        "lr": float(base_lr),
                        "weight_decay": float(weight_decay),
                    }
                )
            if fine_no_decay:
                groups.append(
                    {
                        "name": "backbone_fine_no_decay",
                        "params": fine_no_decay,
                        "lr": float(base_lr),
                        "weight_decay": 0.0,
                    }
                )
            if twin_decay:
                groups.append(
                    {
                        "name": "twin",
                        "params": twin_decay,
                        "lr": float(base_lr),
                        "weight_decay": float(weight_decay),
                    }
                )
            if twin_no_decay:
                groups.append(
                    {
                        "name": "twin_no_decay",
                        "params": twin_no_decay,
                        "lr": float(base_lr),
                        "weight_decay": 0.0,
                    }
                )
            if gate_decay:
                groups.append(
                    {
                        "name": "gate",
                        "params": gate_decay,
                        "lr": float(base_lr) * float(new_module_lr_scale),
                        "weight_decay": float(weight_decay),
                    }
                )
            if gate_no_decay:
                groups.append(
                    {
                        "name": "gate_no_decay",
                        "params": gate_no_decay,
                        "lr": float(base_lr) * float(new_module_lr_scale),
                        "weight_decay": 0.0,
                    }
                )
            if new_decay:
                groups.append(
                    {
                        "name": "vis_and_injection",
                        "params": new_decay,
                        "lr": float(base_lr) * float(new_module_lr_scale),
                        "weight_decay": float(weight_decay),
                    }
                )
            if new_no_decay:
                groups.append(
                    {
                        "name": "vis_and_injection_no_decay",
                        "params": new_no_decay,
                        "lr": float(base_lr) * float(new_module_lr_scale),
                        "weight_decay": 0.0,
                    }
                )
            if alpha_params:
                groups.append(
                    {
                        "name": "fusion_alpha",
                        "params": alpha_params,
                        "lr": float(base_lr) * float(new_module_lr_scale),
                        "weight_decay": 0.0,
                    }
                )
            return groups

        def count_new_parameters(self) -> int:
            mods: List[nn.Module] = [self.vis2, self.vis3, self.vis4, self.inj_2to3, self.inj_3to4]
            if self.enable_gated_residual_flow:
                mods.extend([self.res_block2, self.res_block3, self.res_block4, self.damage_gate])
            return int(sum(p.numel() for m in mods for p in m.parameters()) + self.alpha_raw.numel())

        @staticmethod
        def _compute_in_bounds_valid(
            flow_2: torch.Tensor,
            orig_hw: Tuple[int, int],
        ) -> torch.Tensor:
            """Peta validitas in-bounds (`1.0` dalam batas, `0.0` di luar) terhadap dimensi asli `orig_hw`."""
            _, _, ph, pw = flow_2.shape
            orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
            if orig_h <= 0 or orig_w <= 0 or orig_h > ph or orig_w > pw:
                raise ValueError(f"orig_hw={orig_hw} tidak valid terhadap dimensi tensor ({ph}, {pw})")
            with torch.amp.autocast(device_type=flow_2.device.type, enabled=False):
                f = flow_2.float()
                yy = torch.arange(ph, device=f.device, dtype=torch.float32).view(1, 1, ph, 1)
                xx = torch.arange(pw, device=f.device, dtype=torch.float32).view(1, 1, 1, pw)
                tx = xx + f[:, 0:1]
                ty = yy + f[:, 1:2]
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
        def _build_vis_input(
            feat: torch.Tensor,
            warped_img0: torch.Tensor,
            warped_img1: torch.Tensor,
            valid_0: torch.Tensor,
            valid_1: torch.Tensor,
            mask_logit: torch.Tensor,
            wf0: torch.Tensor,
            wf1: torch.Tensor,
        ) -> torch.Tensor:
            """Susun 22 kanal input head visibilitas: feat[8] + |w0-w1|[3] + valid[2] + mask[1] + wf0[4] + wf1[4]."""
            diff_w = torch.abs(warped_img0 - warped_img1)
            mask_prob = torch.sigmoid(mask_logit)
            return torch.cat([feat, diff_w, valid_0, valid_1, mask_prob, wf0, wf1], dim=1)

        @staticmethod
        def _inject_vis_into_feat(
            feat: torch.Tensor,
            vis_probs: torch.Tensor,
            proj: nn.Conv2d,
        ) -> torch.Tensor:
            """Injeksi `feat + upsample(Conv1x1_zero(vis))` (2 -> 8)."""
            delta = proj(vis_probs)
            if delta.shape[-2:] != feat.shape[-2:]:
                delta = F.interpolate(delta, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            return feat + delta

        @staticmethod
        def _resolve_pad_factor(scale_list: Sequence[int]) -> int:
            s0 = int(scale_list[0])
            if s0 == 16:
                return PAD_FACTOR_10
            return max(16, s0 * 8)

        _fullframe_warp = staticmethod(_fullframe_warp)
        _compute_in_bounds_valid_crop = staticmethod(_compute_in_bounds_valid_crop)

        @staticmethod
        def _slice_per_sample_hw(
            tensor: torch.Tensor,
            boxes_xywh: Sequence[Tuple[int, int, int, int]],
        ) -> torch.Tensor:
            """Potong per-sampel `(B, C, H, W)` pada `(x0, y0, w, h)` yang seragam ukuran `(w, h)`."""
            parts = [
                tensor[i : i + 1, :, y0 : y0 + bh, x0 : x0 + bw]
                for i, (x0, y0, bw, bh) in enumerate(boxes_xywh)
            ]
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

        def forward_fullframe_crop(
            self,
            x_full: torch.Tensor,
            inner_boxes: Any,
            *,
            margin: int = 128,
            outer_boxes: Optional[Any] = None,
            timestep: Any = 0.5,
            scale_list: Sequence[int] = SCALE_10_LIST,
            orig_hw: Optional[Tuple[int, int]] = None,
            return_aux: bool = True,
            block1_grad_ckpt: bool = False,
        ):
            """Forward M4 konteks full-frame:
            - Saat `block1` beku: `encode+block0+block1` berjalan dalam `torch.no_grad()` pada full-frame ter-pad
              (bit-identik WF #31).
            - Saat `block1` trainable (`requires_grad=True`): `encode+block0` tetap `no_grad`, sementara `block1`
              berjalan pada full-frame ter-pad dengan autograd penuh mengalir lewat `flow1 = flow0 + fd1`, slicing,
              dan warp `block2..4`; opsi `block1_grad_ckpt=True` mengaktifkan `checkpoint(..., use_reentrant=False)`
              di dalam inti `block1` (pasca-downsample) untuk menekan VRAM.
            - `encode` dan `block0` wajib selalu beku (fail-closed `RuntimeError`).
            - `block2..4+vis2/3/4+inj+alpha` berjalan dengan gradien di jendela outer kelipatan-16 memakai warp
              koordinat global (`_fullframe_warp`) dan validitas global (`_compute_in_bounds_valid_crop`),
              lalu seluruh keluaran dipotong persis ke `inner_boxes` `(x0, y0, inner_h, inner_w)`.
            """
            if x_full.ndim != 4 or x_full.shape[1] != 6:
                raise ValueError(f"Input x_full wajib berbentuk (B, 6, H, W), diterima: {tuple(x_full.shape)}")
            if len(scale_list) != 5:
                raise ValueError(f"scale_list wajib memiliki 5 elemen, diterima: {list(scale_list)}")
            if any(
                isinstance(s, bool) or not isinstance(s, (int, float, np.integer, np.floating)) or float(s) <= 0.0
                for s in scale_list
            ):
                raise ValueError(f"Semua elemen scale_list wajib bilangan positif non-bool, diterima: {list(scale_list)}")
            if not isinstance(block1_grad_ckpt, bool):
                raise ValueError(
                    f"block1_grad_ckpt wajib bool, diterima: {block1_grad_ckpt!r} ({type(block1_grad_ckpt).__name__})"
                )

            if self.enable_gated_residual_flow:
                return self._forward_fullframe_crop_h2(
                    x_full=x_full,
                    inner_boxes=inner_boxes,
                    margin=margin,
                    outer_boxes=outer_boxes,
                    timestep=timestep,
                    scale_list=scale_list,
                    orig_hw=orig_hw,
                    return_aux=return_aux,
                )

            for bname in ("encode", "block0"):
                mod = getattr(self.backbone, bname)
                if any(p.requires_grad for p in mod.parameters()):
                    raise RuntimeError(
                        f"forward_fullframe_crop mewajibkan encode/block0 beku, "
                        f"tetapi backbone.{bname} memiliki parameter requires_grad=True."
                    )
            block1_trainable = any(p.requires_grad for p in self.backbone.block1.parameters())
            use_block1_grad = block1_trainable and torch.is_grad_enabled()

            _sync_warplayer_device(x_full.device)

            b, _, in_h, in_w = x_full.shape
            pad_factor = self._resolve_pad_factor(scale_list)
            if (in_h % pad_factor) != 0 or (in_w % pad_factor) != 0:
                ph = ((in_h - 1) // pad_factor + 1) * pad_factor
                pw = ((in_w - 1) // pad_factor + 1) * pad_factor
                x_pad = F.pad(x_full, (0, pw - in_w, 0, ph - in_h), mode="replicate")
            else:
                x_pad = x_full
                ph, pw = in_h, in_w
            eff_orig_hw = (in_h, in_w) if orig_hw is None else (_require_int(orig_hw[0], "orig_h"), _require_int(orig_hw[1], "orig_w"))
            if eff_orig_hw[0] <= 0 or eff_orig_hw[1] <= 0 or eff_orig_hw[0] > ph or eff_orig_hw[1] > pw:
                raise ValueError(f"orig_hw={eff_orig_hw} tidak valid terhadap dimensi ter-pad ({ph}, {pw})")

            inner_list = _parse_boxes_b4(inner_boxes, b, "inner_boxes")
            inner_h = inner_list[0][2]
            inner_w = inner_list[0][3]
            if inner_h <= 0 or inner_w <= 0:
                raise ValueError(f"inner_h/inner_w wajib > 0, diterima: {(inner_h, inner_w)}")
            for i, (ix0, iy0, ih, iw) in enumerate(inner_list):
                if ih != inner_h or iw != inner_w:
                    raise ValueError(
                        f"Semua sampel dalam batch wajib memiliki (inner_h, inner_w) seragam: "
                        f"sampel 0={(inner_h, inner_w)} vs sampel {i}={(ih, iw)}"
                    )
                if ix0 < 0 or iy0 < 0 or (ix0 + iw) > pw or (iy0 + ih) > ph:
                    raise ValueError(
                        f"inner_boxes[{i}]={(ix0, iy0, ih, iw)} di luar frame ter-pad ({ph}, {pw})."
                    )

            if outer_boxes is None:
                outer_list = [
                    compute_fullframe_crop_window(
                        ix0,
                        iy0,
                        ih,
                        iw,
                        margin=margin,
                        full_h_pad=ph,
                        full_w_pad=pw,
                    )
                    for (ix0, iy0, ih, iw) in inner_list
                ]
            else:
                outer_list = _parse_boxes_b4(outer_boxes, b, "outer_boxes")
                cw0, ch0 = outer_list[0][2], outer_list[0][3]
                for i, ((cx0, cy0, cw, ch), (ix0, iy0, ih, iw)) in enumerate(zip(outer_list, inner_list)):
                    if cw <= 0 or ch <= 0:
                        raise ValueError(f"outer_boxes[{i}] ukuran wajib > 0, diterima: {(cw, ch)}")
                    if (cx0 % 16) != 0 or (cy0 % 16) != 0 or (cw % 16) != 0 or (ch % 16) != 0:
                        raise ValueError(
                            f"outer_boxes[{i}]={(cx0, cy0, cw, ch)} wajib kelipatan 16 pada seluruh elemen."
                        )
                    if cw != cw0 or ch != ch0:
                        raise ValueError(
                            f"Semua sampel wajib memiliki ukuran outer seragam: sampel 0={(cw0, ch0)} vs sampel {i}={(cw, ch)}"
                        )
                    if cx0 < 0 or cy0 < 0 or (cx0 + cw) > pw or (cy0 + ch) > ph:
                        raise ValueError(
                            f"outer_boxes[{i}]={(cx0, cy0, cw, ch)} di luar frame ter-pad ({ph}, {pw})."
                        )
                    if cx0 > ix0 or cy0 > iy0 or (cx0 + cw) < (ix0 + iw) or (cy0 + ch) < (iy0 + ih):
                        raise ValueError(
                            f"outer_boxes[{i}]={(cx0, cy0, cw, ch)} tidak melingkupi inner_boxes[{i}]={(ix0, iy0, ih, iw)}."
                        )

            cx0_list = [o[0] for o in outer_list]
            cy0_list = [o[1] for o in outer_list]
            inner_xywh = [(ix0, iy0, iw, ih) for (ix0, iy0, ih, iw) in inner_list]
            rel_xywh = [
                (ix0 - cx0, iy0 - cy0, iw, ih)
                for (ix0, iy0, ih, iw), (cx0, cy0, _, _) in zip(inner_list, outer_list)
            ]

            img0 = x_pad[:, :3]
            img1 = x_pad[:, 3:6]

            if torch.is_tensor(timestep):
                t_tensor = timestep.to(device=x_pad.device, dtype=x_pad.dtype)
                if t_tensor.ndim == 0:
                    t_map_full = t_tensor.view(1, 1, 1, 1).expand(b, 1, ph, pw)
                elif t_tensor.ndim == 1:
                    t_map_full = t_tensor.view(b, 1, 1, 1).expand(b, 1, ph, pw)
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (1, 1):
                    t_map_full = t_tensor.expand(b, 1, ph, pw)
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (ph, pw):
                    t_map_full = t_tensor
                else:
                    raise ValueError(f"Bentuk timestep tidak didukung: {tuple(t_tensor.shape)}")
            else:
                t_map_full = torch.full((b, 1, ph, pw), float(timestep), device=x_pad.device, dtype=x_pad.dtype)

            flow_list: List[torch.Tensor] = []
            merged: List[Any] = []

            if not use_block1_grad:
                # Fase 1 (block1 beku / eval): encode + block0 + block1 dalam no_grad pada full-frame ter-pad (bit-identik WF #31)
                with torch.no_grad():
                    f0 = self.backbone.encode(img0)
                    f1 = self.backbone.encode(img1)

                    flow0, mask0, feat0 = self.backbone.block0(
                        torch.cat((img0, img1, f0, f1, t_map_full), dim=1),
                        None,
                        scale=scale_list[0],
                    )
                    flow_list.append(self._slice_per_sample_hw(flow0, inner_xywh))
                    w0_full = warp(img0, flow0[:, :2])
                    w1_full = warp(img1, flow0[:, 2:4])
                    merged.append(
                        (self._slice_per_sample_hw(w0_full, inner_xywh), self._slice_per_sample_hw(w1_full, inner_xywh))
                    )

                    wf0_b1 = warp(f0, flow0[:, :2])
                    wf1_b1 = warp(f1, flow0[:, 2:4])
                    fd1, mask1, feat1 = self.backbone.block1(
                        torch.cat((w0_full, w1_full, wf0_b1, wf1_b1, t_map_full, mask0, feat0), dim=1),
                        flow0,
                        scale=scale_list[1],
                    )
                    flow1 = flow0 + fd1
                    del flow0, mask0, feat0, w0_full, w1_full, wf0_b1, wf1_b1, fd1

                    flow_list.append(self._slice_per_sample_hw(flow1, inner_xywh))
                    flow_crop = self._slice_per_sample_hw(flow1, outer_list)
                    mask_crop = self._slice_per_sample_hw(mask1, outer_list)
                    feat_crop = self._slice_per_sample_hw(feat1, outer_list)
                    t_crop = self._slice_per_sample_hw(t_map_full, outer_list)
                    del flow1, mask1, feat1, t_map_full

                    warped_img0_crop = _fullframe_warp(img0, flow_crop[:, :2], cx0_list, cy0_list)
                    warped_img1_crop = _fullframe_warp(img1, flow_crop[:, 2:4], cx0_list, cy0_list)
                    merged.append(
                        (
                            self._slice_per_sample_hw(warped_img0_crop, rel_xywh),
                            self._slice_per_sample_hw(warped_img1_crop, rel_xywh),
                        )
                    )
            else:
                # Fase 1a: encode + block0 tetap ketat dalam no_grad pada full-frame ter-pad
                with torch.no_grad():
                    f0 = self.backbone.encode(img0)
                    f1 = self.backbone.encode(img1)

                    flow0, mask0, feat0 = self.backbone.block0(
                        torch.cat((img0, img1, f0, f1, t_map_full), dim=1),
                        None,
                        scale=scale_list[0],
                    )
                    flow_list.append(self._slice_per_sample_hw(flow0, inner_xywh))
                    w0_full = warp(img0, flow0[:, :2])
                    w1_full = warp(img1, flow0[:, 2:4])
                    merged.append(
                        (self._slice_per_sample_hw(w0_full, inner_xywh), self._slice_per_sample_hw(w1_full, inner_xywh))
                    )

                    wf0_b1 = warp(f0, flow0[:, :2])
                    wf1_b1 = warp(f1, flow0[:, 2:4])
                    b1_in = torch.cat((w0_full, w1_full, wf0_b1, wf1_b1, t_map_full, mask0, feat0), dim=1)
                    t_crop = self._slice_per_sample_hw(t_map_full, outer_list)
                    del mask0, feat0, w0_full, w1_full, wf0_b1, wf1_b1, t_map_full

                # Fase 1b: block1 berjalan pada full-frame ter-pad dengan autograd penuh lewat flow1, slicing, & warp
                s1 = scale_list[1]
                if block1_grad_ckpt:
                    from torch.utils.checkpoint import checkpoint as grad_checkpoint

                    with torch.no_grad():
                        x_b1_down = F.interpolate(b1_in, scale_factor=1.0 / s1, mode="bilinear", align_corners=False)
                        flow0_down = (
                            F.interpolate(flow0, scale_factor=1.0 / s1, mode="bilinear", align_corners=False) * 1.0 / s1
                        )
                        b1_in_down = torch.cat((x_b1_down, flow0_down), dim=1)
                        del b1_in, x_b1_down, flow0_down

                    blk1 = self.backbone.block1

                    def _block1_core(inp: torch.Tensor) -> torch.Tensor:
                        h1 = blk1.conv0(inp)
                        h1 = blk1.convblock(h1)
                        return blk1.lastconv(h1)

                    tmp_down = grad_checkpoint(_block1_core, b1_in_down, use_reentrant=False)
                    del b1_in_down
                    tmp_full = F.interpolate(tmp_down, scale_factor=s1, mode="bilinear", align_corners=False)
                    del tmp_down
                    fd1 = tmp_full[:, :4] * s1
                    mask1 = tmp_full[:, 4:5]
                    feat1 = tmp_full[:, 5:]
                    del tmp_full
                else:
                    fd1, mask1, feat1 = self.backbone.block1(b1_in, flow0, scale=s1)
                    del b1_in

                flow1 = flow0 + fd1
                del flow0, fd1

                flow_list.append(self._slice_per_sample_hw(flow1, inner_xywh))
                flow_crop = self._slice_per_sample_hw(flow1, outer_list)
                mask_crop = self._slice_per_sample_hw(mask1, outer_list)
                feat_crop = self._slice_per_sample_hw(feat1, outer_list)
                del flow1, mask1, feat1

                warped_img0_crop = _fullframe_warp(img0, flow_crop[:, :2], cx0_list, cy0_list)
                warped_img1_crop = _fullframe_warp(img1, flow_crop[:, 2:4], cx0_list, cy0_list)
                merged.append(
                    (
                        self._slice_per_sample_hw(warped_img0_crop, rel_xywh),
                        self._slice_per_sample_hw(warped_img1_crop, rel_xywh),
                    )
                )

            # Fase 2: block2..4 + vis2/3/4 + inj + alpha dengan gradien pada jendela outer & warp global
            fine_blocks = (self.backbone.block2, self.backbone.block3, self.backbone.block4)
            vis_logits: Dict[str, torch.Tensor] = {}
            vis_probs: Dict[str, torch.Tensor] = {}

            for idx, blk in zip((2, 3, 4), fine_blocks):
                wf0_in = _fullframe_warp(f0, flow_crop[:, :2], cx0_list, cy0_list)
                wf1_in = _fullframe_warp(f1, flow_crop[:, 2:4], cx0_list, cy0_list)
                fd, m0, feat_crop = blk(
                    torch.cat(
                        (warped_img0_crop, warped_img1_crop, wf0_in, wf1_in, t_crop, mask_crop, feat_crop),
                        dim=1,
                    ),
                    flow_crop,
                    scale=scale_list[idx],
                )
                mask_crop = m0
                flow_crop = flow_crop + fd

                flow_list.append(self._slice_per_sample_hw(flow_crop, rel_xywh))
                warped_img0_crop = _fullframe_warp(img0, flow_crop[:, :2], cx0_list, cy0_list)
                warped_img1_crop = _fullframe_warp(img1, flow_crop[:, 2:4], cx0_list, cy0_list)
                merged.append(
                    (
                        self._slice_per_sample_hw(warped_img0_crop, rel_xywh),
                        self._slice_per_sample_hw(warped_img1_crop, rel_xywh),
                    )
                )

                wf0_cur = _fullframe_warp(f0, flow_crop[:, :2], cx0_list, cy0_list)
                wf1_cur = _fullframe_warp(f1, flow_crop[:, 2:4], cx0_list, cy0_list)
                valid_0 = _compute_in_bounds_valid_crop(flow_crop[:, :2], eff_orig_hw, cx0_list, cy0_list)
                valid_1 = _compute_in_bounds_valid_crop(flow_crop[:, 2:4], eff_orig_hw, cx0_list, cy0_list)
                vis_in = self._build_vis_input(
                    feat_crop, warped_img0_crop, warped_img1_crop, valid_0, valid_1, mask_crop, wf0_cur, wf1_cur
                )
                if idx == 2:
                    v_log, v_prob = self.vis2(vis_in)
                    vis_logits["vis2"] = self._slice_per_sample_hw(v_log, rel_xywh)
                    vis_probs["vis2"] = self._slice_per_sample_hw(v_prob, rel_xywh)
                    feat_crop = self._inject_vis_into_feat(feat_crop, v_prob, self.inj_2to3)
                elif idx == 3:
                    v_log, v_prob = self.vis3(vis_in)
                    vis_logits["vis3"] = self._slice_per_sample_hw(v_log, rel_xywh)
                    vis_probs["vis3"] = self._slice_per_sample_hw(v_prob, rel_xywh)
                    feat_crop = self._inject_vis_into_feat(feat_crop, v_prob, self.inj_3to4)
                else:
                    v_log, v_prob = self.vis4(vis_in)
                    vis_logits["vis4"] = self._slice_per_sample_hw(v_log, rel_xywh)
                    vis_probs["vis4"] = self._slice_per_sample_hw(v_prob, rel_xywh)

            mask_logit_base = self._slice_per_sample_hw(mask_crop, rel_xywh)
            v4_inner = vis_probs["vis4"]
            alpha_val = self.alpha.to(device=mask_logit_base.device, dtype=mask_logit_base.dtype)
            fused_mask_logit = mask_logit_base + alpha_val * (v4_inner[:, 0:1] - v4_inner[:, 1:2])
            final_mask = torch.sigmoid(fused_mask_logit)
            warped_img0_inner = merged[4][0]
            warped_img1_inner = merged[4][1]
            pred = warped_img0_inner * final_mask + warped_img1_inner * (1.0 - final_mask)
            merged[4] = pred

            if return_aux:
                aux = {
                    "pred": pred,
                    "warped_img0": warped_img0_inner,
                    "warped_img1": warped_img1_inner,
                    "mask_logit_base": mask_logit_base,
                    "mask_logit_fused": fused_mask_logit,
                    "mask": final_mask,
                    "alpha_raw": self.alpha_raw,
                    "alpha": self.alpha,
                    "vis_logits": vis_logits,
                    "vis_probs": vis_probs,
                    "flow_list": flow_list,
                    "inner_boxes": inner_list,
                    "outer_boxes": outer_list,
                }
                return flow_list, fused_mask_logit, merged, aux

            return flow_list, fused_mask_logit, merged

        def _forward_fullframe_crop_h2(
            self,
            *,
            x_full: torch.Tensor,
            inner_boxes: Any,
            margin: int,
            outer_boxes: Optional[Any],
            timestep: Any,
            scale_list: Sequence[int],
            orig_hw: Optional[Tuple[int, int]],
            return_aux: bool,
        ):
            """Forward M4 konteks full-frame mode H2 (`enable_gated_residual_flow=True`, 0-GT)."""
            for bname in ALL_BACKBONE_BLOCKS:
                mod = getattr(self.backbone, bname)
                if any(p.requires_grad for p in mod.parameters()):
                    raise RuntimeError(
                        f"Mode H2 mewajibkan seluruh backbone beku, tetapi backbone.{bname} memiliki requires_grad=True."
                    )

            _sync_warplayer_device(x_full.device)

            b, _, in_h, in_w = x_full.shape
            pad_factor = self._resolve_pad_factor(scale_list)
            if (in_h % pad_factor) != 0 or (in_w % pad_factor) != 0:
                ph = ((in_h - 1) // pad_factor + 1) * pad_factor
                pw = ((in_w - 1) // pad_factor + 1) * pad_factor
                x_pad = F.pad(x_full, (0, pw - in_w, 0, ph - in_h), mode="replicate")
            else:
                x_pad = x_full
                ph, pw = in_h, in_w
            eff_orig_hw = (
                (in_h, in_w)
                if orig_hw is None
                else (_require_int(orig_hw[0], "orig_h"), _require_int(orig_hw[1], "orig_w"))
            )
            if eff_orig_hw[0] <= 0 or eff_orig_hw[1] <= 0 or eff_orig_hw[0] > ph or eff_orig_hw[1] > pw:
                raise ValueError(f"orig_hw={eff_orig_hw} tidak valid terhadap dimensi ter-pad ({ph}, {pw})")

            inner_list = _parse_boxes_b4(inner_boxes, b, "inner_boxes")
            inner_h = inner_list[0][2]
            inner_w = inner_list[0][3]
            if inner_h <= 0 or inner_w <= 0:
                raise ValueError(f"inner_h/inner_w wajib > 0, diterima: {(inner_h, inner_w)}")
            for i, (ix0, iy0, ih, iw) in enumerate(inner_list):
                if ih != inner_h or iw != inner_w:
                    raise ValueError(
                        f"Semua sampel dalam batch wajib memiliki (inner_h, inner_w) seragam: "
                        f"sampel 0={(inner_h, inner_w)} vs sampel {i}={(ih, iw)}"
                    )
                if ix0 < 0 or iy0 < 0 or (ix0 + iw) > pw or (iy0 + ih) > ph:
                    raise ValueError(
                        f"inner_boxes[{i}]={(ix0, iy0, ih, iw)} di luar frame ter-pad ({ph}, {pw})."
                    )

            if outer_boxes is None:
                outer_list = [
                    compute_fullframe_crop_window(
                        ix0, iy0, ih, iw, margin=margin, full_h_pad=ph, full_w_pad=pw
                    )
                    for (ix0, iy0, ih, iw) in inner_list
                ]
            else:
                outer_list = _parse_boxes_b4(outer_boxes, b, "outer_boxes")
                cw0, ch0 = outer_list[0][2], outer_list[0][3]
                for i, ((cx0, cy0, cw, ch), (ix0, iy0, ih, iw)) in enumerate(zip(outer_list, inner_list)):
                    if cw <= 0 or ch <= 0:
                        raise ValueError(f"outer_boxes[{i}] ukuran wajib > 0, diterima: {(cw, ch)}")
                    if (cx0 % 16) != 0 or (cy0 % 16) != 0 or (cw % 16) != 0 or (ch % 16) != 0:
                        raise ValueError(
                            f"outer_boxes[{i}]={(cx0, cy0, cw, ch)} wajib kelipatan 16 pada seluruh elemen."
                        )
                    if cw != cw0 or ch != ch0:
                        raise ValueError(
                            f"Semua sampel wajib memiliki ukuran outer seragam: sampel 0={(cw0, ch0)} vs sampel {i}={(cw, ch)}"
                        )
                    if cx0 < 0 or cy0 < 0 or (cx0 + cw) > pw or (cy0 + ch) > ph:
                        raise ValueError(
                            f"outer_boxes[{i}]={(cx0, cy0, cw, ch)} di luar frame ter-pad ({ph}, {pw})."
                        )
                    if cx0 > ix0 or cy0 > iy0 or (cx0 + cw) < (ix0 + iw) or (cy0 + ch) < (iy0 + ih):
                        raise ValueError(
                            f"outer_boxes[{i}]={(cx0, cy0, cw, ch)} tidak melingkupi inner_boxes[{i}]={(ix0, iy0, ih, iw)}."
                        )

            cx0_list = [o[0] for o in outer_list]
            cy0_list = [o[1] for o in outer_list]
            inner_xywh = [(ix0, iy0, iw, ih) for (ix0, iy0, ih, iw) in inner_list]
            rel_xywh = [
                (ix0 - cx0, iy0 - cy0, iw, ih)
                for (ix0, iy0, ih, iw), (cx0, cy0, _, _) in zip(inner_list, outer_list)
            ]
            rel_half_xywh = [
                ((ix0 - cx0) // 2, (iy0 - cy0) // 2, max(1, iw // 2), max(1, ih // 2))
                for (ix0, iy0, ih, iw), (cx0, cy0, _, _) in zip(inner_list, outer_list)
            ]

            img0 = x_pad[:, :3]
            img1 = x_pad[:, 3:6]

            if torch.is_tensor(timestep):
                t_tensor = timestep.to(device=x_pad.device, dtype=x_pad.dtype)
                if t_tensor.ndim == 0:
                    t_map_full = t_tensor.view(1, 1, 1, 1).expand(b, 1, ph, pw)
                elif t_tensor.ndim == 1:
                    t_map_full = t_tensor.view(b, 1, 1, 1).expand(b, 1, ph, pw)
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (1, 1):
                    t_map_full = t_tensor.expand(b, 1, ph, pw)
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (ph, pw):
                    t_map_full = t_tensor
                else:
                    raise ValueError(f"Bentuk timestep tidak didukung: {tuple(t_tensor.shape)}")
            else:
                t_map_full = torch.full((b, 1, ph, pw), float(timestep), device=x_pad.device, dtype=x_pad.dtype)

            flow_list: List[torch.Tensor] = []
            merged: List[Any] = []

            # Fase 1 + 2a (no_grad): Shared Frozen Stem (encode+block0+block1) + Frozen Base (block2..4)
            with torch.no_grad():
                f0 = self.backbone.encode(img0)
                f1 = self.backbone.encode(img1)

                flow0, mask0, feat0 = self.backbone.block0(
                    torch.cat((img0, img1, f0, f1, t_map_full), dim=1),
                    None,
                    scale=scale_list[0],
                )
                flow_list.append(self._slice_per_sample_hw(flow0, inner_xywh))
                w0_full = warp(img0, flow0[:, :2])
                w1_full = warp(img1, flow0[:, 2:4])
                merged.append(
                    (self._slice_per_sample_hw(w0_full, inner_xywh), self._slice_per_sample_hw(w1_full, inner_xywh))
                )

                wf0_b1 = warp(f0, flow0[:, :2])
                wf1_b1 = warp(f1, flow0[:, 2:4])
                fd1, mask1, feat1 = self.backbone.block1(
                    torch.cat((w0_full, w1_full, wf0_b1, wf1_b1, t_map_full, mask0, feat0), dim=1),
                    flow0,
                    scale=scale_list[1],
                )
                flow1 = flow0 + fd1
                del flow0, mask0, feat0, w0_full, w1_full, wf0_b1, wf1_b1, fd1

                flow_list.append(self._slice_per_sample_hw(flow1, inner_xywh))
                flow1_crop = self._slice_per_sample_hw(flow1, outer_list)
                mask1_crop = self._slice_per_sample_hw(mask1, outer_list)
                feat1_crop = self._slice_per_sample_hw(feat1, outer_list)
                t_crop = self._slice_per_sample_hw(t_map_full, outer_list)
                img0_crop = self._slice_per_sample_hw(img0, outer_list)
                img1_crop = self._slice_per_sample_hw(img1, outer_list)
                del flow1, mask1, feat1, t_map_full

                w0_b1_crop = _fullframe_warp(img0, flow1_crop[:, :2], cx0_list, cy0_list)
                w1_b1_crop = _fullframe_warp(img1, flow1_crop[:, 2:4], cx0_list, cy0_list)
                merged.append(
                    (
                        self._slice_per_sample_hw(w0_b1_crop, rel_xywh),
                        self._slice_per_sample_hw(w1_b1_crop, rel_xywh),
                    )
                )

                # Base block2..4 beku
                flow_b = flow1_crop
                mask_b = mask1_crop
                feat_b = feat1_crop
                w0_b = w0_b1_crop
                w1_b = w1_b1_crop
                for idx, blk_b in zip((2, 3, 4), (self.backbone.block2, self.backbone.block3, self.backbone.block4)):
                    wf0_b = _fullframe_warp(f0, flow_b[:, :2], cx0_list, cy0_list)
                    wf1_b = _fullframe_warp(f1, flow_b[:, 2:4], cx0_list, cy0_list)
                    fd_b, mask_b, feat_b = blk_b(
                        torch.cat((w0_b, w1_b, wf0_b, wf1_b, t_crop, mask_b, feat_b), dim=1),
                        flow_b,
                        scale=scale_list[idx],
                    )
                    flow_b = flow_b + fd_b
                    w0_b = _fullframe_warp(img0, flow_b[:, :2], cx0_list, cy0_list)
                    w1_b = _fullframe_warp(img1, flow_b[:, 2:4], cx0_list, cy0_list)
                mask_prob_b = torch.sigmoid(mask_b)
                pred_b = w0_b * mask_prob_b + w1_b * (1.0 - mask_prob_b)
                gate_in_crop, line_maps_full = self._build_gate_inputs(
                    img0_crop,
                    img1_crop,
                    w0_b,
                    w1_b,
                    pred_b,
                    mask_prob_b,
                    flow_b,
                    gate_arch_version=self.gate_arch_version,
                )

            # Fase 2b: Twin res_block2..4 (autograd, opsional twin_grad_ckpt use_reentrant=False)
            use_twin_ckpt = self.twin_grad_ckpt and torch.is_grad_enabled()
            grad_checkpoint = None
            if use_twin_ckpt:
                from torch.utils.checkpoint import checkpoint as grad_checkpoint

            flow_t = flow1_crop
            mask_t = mask1_crop
            feat_t = feat1_crop
            w0_t = w0_b1_crop
            w1_t = w1_b1_crop
            for idx, blk_t in zip((2, 3, 4), (self.res_block2, self.res_block3, self.res_block4)):
                wf0_t = _fullframe_warp(f0, flow_t[:, :2], cx0_list, cy0_list)
                wf1_t = _fullframe_warp(f1, flow_t[:, 2:4], cx0_list, cy0_list)
                twin_in = torch.cat((w0_t, w1_t, wf0_t, wf1_t, t_crop, mask_t, feat_t), dim=1)
                if use_twin_ckpt and grad_checkpoint is not None:
                    sc_cur = scale_list[idx]
                    fd_t, mask_t, feat_t = grad_checkpoint(
                        lambda x_in, fl_in, _b=blk_t, _s=sc_cur: _b(x_in, fl_in, scale=_s),
                        twin_in,
                        flow_t,
                        use_reentrant=False,
                    )
                else:
                    fd_t, mask_t, feat_t = blk_t(twin_in, flow_t, scale=scale_list[idx])
                flow_t = flow_t + fd_t
                if idx in (2, 3):
                    flow_list.append(self._slice_per_sample_hw(flow_t, rel_xywh))
                    w0_t = _fullframe_warp(img0, flow_t[:, :2], cx0_list, cy0_list)
                    w1_t = _fullframe_warp(img1, flow_t[:, 2:4], cx0_list, cy0_list)
                    merged.append(
                        (self._slice_per_sample_hw(w0_t, rel_xywh), self._slice_per_sample_hw(w1_t, rel_xywh))
                    )
            if not self.enable_gated_twin_mask:
                del mask_t
            del feat_t, w0_t, w1_t

            # Fase 2c: Edge-aware DamageGateNet & fusi akhir tunggal flow_final = flow_base + g * delta_flow (tetap FP32)
            gate_logits_half_crop, gate_logits_full_crop, gate_prob_crop = self.damage_gate(gate_in_crop, line_maps_full)
            flow_t_fp32 = flow_t.float()
            delta_flow_crop = flow_t_fp32 - flow_b.float()
            gate_for_flow_crop = gate_prob_crop.detach().float() if self.detach_gate_in_flow else gate_prob_crop.float()
            flow_final_crop = flow_b.float() + gate_for_flow_crop * delta_flow_crop

            flow_list.append(self._slice_per_sample_hw(flow_final_crop, rel_xywh))
            w0_final_crop = _fullframe_warp(img0, flow_final_crop[:, :2], cx0_list, cy0_list)
            w1_final_crop = _fullframe_warp(img1, flow_final_crop[:, 2:4], cx0_list, cy0_list)

            # Fase 2d: Cabang Mask terpisah (buang mask res_block4; pakai vis2/3/4 + alpha pada w0_final, w1_final)
            wf0_fin = _fullframe_warp(f0, flow_final_crop[:, :2], cx0_list, cy0_list)
            wf1_fin = _fullframe_warp(f1, flow_final_crop[:, 2:4], cx0_list, cy0_list)
            valid_0 = _compute_in_bounds_valid_crop(flow_final_crop[:, :2], eff_orig_hw, cx0_list, cy0_list)
            valid_1 = _compute_in_bounds_valid_crop(flow_final_crop[:, 2:4], eff_orig_hw, cx0_list, cy0_list)

            vis_logits: Dict[str, torch.Tensor] = {}
            vis_probs: Dict[str, torch.Tensor] = {}
            feat_v = feat_b
            v2_log, v2_prob = self.vis2(
                self._build_vis_input(feat_v, w0_final_crop, w1_final_crop, valid_0, valid_1, mask_b, wf0_fin, wf1_fin)
            )
            vis_logits["vis2"] = self._slice_per_sample_hw(v2_log, rel_xywh)
            vis_probs["vis2"] = self._slice_per_sample_hw(v2_prob, rel_xywh)
            feat_v = self._inject_vis_into_feat(feat_v, v2_prob, self.inj_2to3)

            v3_log, v3_prob = self.vis3(
                self._build_vis_input(feat_v, w0_final_crop, w1_final_crop, valid_0, valid_1, mask_b, wf0_fin, wf1_fin)
            )
            vis_logits["vis3"] = self._slice_per_sample_hw(v3_log, rel_xywh)
            vis_probs["vis3"] = self._slice_per_sample_hw(v3_prob, rel_xywh)
            feat_v = self._inject_vis_into_feat(feat_v, v3_prob, self.inj_3to4)

            v4_log, v4_prob = self.vis4(
                self._build_vis_input(feat_v, w0_final_crop, w1_final_crop, valid_0, valid_1, mask_b, wf0_fin, wf1_fin)
            )
            vis_logits["vis4"] = self._slice_per_sample_hw(v4_log, rel_xywh)
            vis_probs["vis4"] = self._slice_per_sample_hw(v4_prob, rel_xywh)

            mask_logit_base = self._slice_per_sample_hw(mask_b, rel_xywh)
            v4_inner = vis_probs["vis4"]
            alpha_val = self.alpha.to(device=mask_logit_base.device, dtype=mask_logit_base.dtype)
            fused_mask_logit = mask_logit_base + alpha_val * (v4_inner[:, 0:1] - v4_inner[:, 1:2])
            delta_mask_logit_inner: Optional[torch.Tensor] = None
            if self.enable_gated_twin_mask:
                delta_mask_logit_crop = mask_t.float() - mask_b.float()
                gate_for_mask_crop = gate_for_flow_crop
                delta_mask_logit_inner = self._slice_per_sample_hw(delta_mask_logit_crop, rel_xywh)
                gate_for_mask_inner = self._slice_per_sample_hw(gate_for_mask_crop, rel_xywh)
                fused_mask_logit = fused_mask_logit + (gate_for_mask_inner * delta_mask_logit_inner).to(
                    dtype=fused_mask_logit.dtype
                )
                del mask_t
            final_mask = torch.sigmoid(fused_mask_logit)
            w0_final_inner = self._slice_per_sample_hw(w0_final_crop, rel_xywh)
            w1_final_inner = self._slice_per_sample_hw(w1_final_crop, rel_xywh)
            pred = w0_final_inner * final_mask + w1_final_inner * (1.0 - final_mask)
            merged.append(pred)

            if return_aux:
                aux = {
                    "pred": pred,
                    "warped_img0": w0_final_inner,
                    "warped_img1": w1_final_inner,
                    "mask_logit_base": mask_logit_base,
                    "mask_logit_fused": fused_mask_logit,
                    "mask": final_mask,
                    "alpha_raw": self.alpha_raw,
                    "alpha": self.alpha,
                    "vis_logits": vis_logits,
                    "vis_probs": vis_probs,
                    "flow_list": flow_list,
                    "inner_boxes": inner_list,
                    "outer_boxes": outer_list,
                    "flow_base": self._slice_per_sample_hw(flow_b, rel_xywh),
                    "flow_twin": self._slice_per_sample_hw(flow_t_fp32, rel_xywh),
                    "delta_flow": self._slice_per_sample_hw(delta_flow_crop, rel_xywh),
                    "gate_logits_half": self._slice_per_sample_hw(gate_logits_half_crop, rel_half_xywh),
                    "gate_logits_full": self._slice_per_sample_hw(gate_logits_full_crop, rel_xywh),
                    "gate_prob": self._slice_per_sample_hw(gate_prob_crop, rel_xywh),
                    "pred_base": self._slice_per_sample_hw(pred_b, rel_xywh),
                    "mask_base": self._slice_per_sample_hw(mask_prob_b, rel_xywh),
                    "mask_final": final_mask,
                }
                if delta_mask_logit_inner is not None:
                    aux["delta_mask_logit"] = delta_mask_logit_inner
                return flow_list, fused_mask_logit, merged, aux

            return flow_list, fused_mask_logit, merged

        def predict_base_crop_no_grad(
            self,
            x_full: torch.Tensor,
            inner_boxes: Any,
            *,
            margin: int = 192,
            outer_boxes: Optional[Any] = None,
            timestep: Any = 0.5,
            scale_list: Sequence[int] = SCALE_10_LIST,
            orig_hw: Optional[Tuple[int, int]] = None,
        ) -> torch.Tensor:
            """Jalankan hanya backbone beku (`encode + block0..4`) dalam `no_grad()` pada crop full-frame.

            Mengembalikan `pred_base` `(B, 3, inner_h, inner_w)` bit-identik dengan `aux['pred_base']`
            pada `forward_fullframe_crop` tanpa menjalankan twin, gate, maupun visibility head.
            """
            if x_full.ndim != 4 or x_full.shape[1] != 6:
                raise ValueError(f"Input x_full wajib berbentuk (B, 6, H, W), diterima: {tuple(x_full.shape)}")
            if len(scale_list) != 5:
                raise ValueError(f"scale_list wajib memiliki 5 elemen, diterima: {list(scale_list)}")
            if any(
                isinstance(s, bool) or not isinstance(s, (int, float, np.integer, np.floating)) or float(s) <= 0.0
                for s in scale_list
            ):
                raise ValueError(f"Semua elemen scale_list wajib bilangan positif non-bool, diterima: {list(scale_list)}")

            _sync_warplayer_device(x_full.device)

            b, _, in_h, in_w = x_full.shape
            pad_factor = self._resolve_pad_factor(scale_list)
            if (in_h % pad_factor) != 0 or (in_w % pad_factor) != 0:
                ph = ((in_h - 1) // pad_factor + 1) * pad_factor
                pw = ((in_w - 1) // pad_factor + 1) * pad_factor
                x_pad = F.pad(x_full, (0, pw - in_w, 0, ph - in_h), mode="replicate")
            else:
                x_pad = x_full
                ph, pw = in_h, in_w
            eff_orig_hw = (
                (in_h, in_w)
                if orig_hw is None
                else (_require_int(orig_hw[0], "orig_h"), _require_int(orig_hw[1], "orig_w"))
            )
            if eff_orig_hw[0] <= 0 or eff_orig_hw[1] <= 0 or eff_orig_hw[0] > ph or eff_orig_hw[1] > pw:
                raise ValueError(f"orig_hw={eff_orig_hw} tidak valid terhadap dimensi ter-pad ({ph}, {pw})")

            inner_list = _parse_boxes_b4(inner_boxes, b, "inner_boxes")
            inner_h = inner_list[0][2]
            inner_w = inner_list[0][3]
            if inner_h <= 0 or inner_w <= 0:
                raise ValueError(f"inner_h/inner_w wajib > 0, diterima: {(inner_h, inner_w)}")
            for i, (ix0, iy0, ih, iw) in enumerate(inner_list):
                if ih != inner_h or iw != inner_w:
                    raise ValueError(
                        f"Semua sampel dalam batch wajib memiliki (inner_h, inner_w) seragam: "
                        f"sampel 0={(inner_h, inner_w)} vs sampel {i}={(ih, iw)}"
                    )
                if ix0 < 0 or iy0 < 0 or (ix0 + iw) > pw or (iy0 + ih) > ph:
                    raise ValueError(
                        f"inner_boxes[{i}]={(ix0, iy0, ih, iw)} di luar frame ter-pad ({ph}, {pw})."
                    )

            if outer_boxes is None:
                outer_list = [
                    compute_fullframe_crop_window(
                        ix0, iy0, ih, iw, margin=margin, full_h_pad=ph, full_w_pad=pw
                    )
                    for (ix0, iy0, ih, iw) in inner_list
                ]
            else:
                outer_list = _parse_boxes_b4(outer_boxes, b, "outer_boxes")
                cw0, ch0 = outer_list[0][2], outer_list[0][3]
                for i, ((cx0, cy0, cw, ch), (ix0, iy0, ih, iw)) in enumerate(zip(outer_list, inner_list)):
                    if cw <= 0 or ch <= 0:
                        raise ValueError(f"outer_boxes[{i}] ukuran wajib > 0, diterima: {(cw, ch)}")
                    if (cx0 % 16) != 0 or (cy0 % 16) != 0 or (cw % 16) != 0 or (ch % 16) != 0:
                        raise ValueError(
                            f"outer_boxes[{i}]={(cx0, cy0, cw, ch)} wajib kelipatan 16 pada seluruh elemen."
                        )
                    if cw != cw0 or ch != ch0:
                        raise ValueError(
                            f"Semua sampel wajib memiliki ukuran outer seragam: sampel 0={(cw0, ch0)} vs sampel {i}={(cw, ch)}"
                        )
                    if cx0 < 0 or cy0 < 0 or (cx0 + cw) > pw or (cy0 + ch) > ph:
                        raise ValueError(
                            f"outer_boxes[{i}]={(cx0, cy0, cw, ch)} di luar frame ter-pad ({ph}, {pw})."
                        )
                    if cx0 > ix0 or cy0 > iy0 or (cx0 + cw) < (ix0 + iw) or (cy0 + ch) < (iy0 + ih):
                        raise ValueError(
                            f"outer_boxes[{i}]={(cx0, cy0, cw, ch)} tidak melingkupi inner_boxes[{i}]={(ix0, iy0, ih, iw)}."
                        )

            cx0_list = [o[0] for o in outer_list]
            cy0_list = [o[1] for o in outer_list]
            rel_xywh = [
                (ix0 - cx0, iy0 - cy0, iw, ih)
                for (ix0, iy0, ih, iw), (cx0, cy0, _, _) in zip(inner_list, outer_list)
            ]

            img0 = x_pad[:, :3]
            img1 = x_pad[:, 3:6]

            if torch.is_tensor(timestep):
                t_tensor = timestep.to(device=x_pad.device, dtype=x_pad.dtype)
                if t_tensor.ndim == 0:
                    t_map_full = t_tensor.view(1, 1, 1, 1).expand(b, 1, ph, pw)
                elif t_tensor.ndim == 1:
                    t_map_full = t_tensor.view(b, 1, 1, 1).expand(b, 1, ph, pw)
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (1, 1):
                    t_map_full = t_tensor.expand(b, 1, ph, pw)
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (ph, pw):
                    t_map_full = t_tensor
                else:
                    raise ValueError(f"Bentuk timestep tidak didukung: {tuple(t_tensor.shape)}")
            else:
                t_map_full = torch.full((b, 1, ph, pw), float(timestep), device=x_pad.device, dtype=x_pad.dtype)

            with torch.no_grad():
                f0 = self.backbone.encode(img0)
                f1 = self.backbone.encode(img1)

                flow0, mask0, feat0 = self.backbone.block0(
                    torch.cat((img0, img1, f0, f1, t_map_full), dim=1),
                    None,
                    scale=scale_list[0],
                )
                w0_full = warp(img0, flow0[:, :2])
                w1_full = warp(img1, flow0[:, 2:4])

                wf0_b1 = warp(f0, flow0[:, :2])
                wf1_b1 = warp(f1, flow0[:, 2:4])
                fd1, mask1, feat1 = self.backbone.block1(
                    torch.cat((w0_full, w1_full, wf0_b1, wf1_b1, t_map_full, mask0, feat0), dim=1),
                    flow0,
                    scale=scale_list[1],
                )
                flow1 = flow0 + fd1
                del flow0, mask0, feat0, w0_full, w1_full, wf0_b1, wf1_b1, fd1

                flow_b = self._slice_per_sample_hw(flow1, outer_list)
                mask_b = self._slice_per_sample_hw(mask1, outer_list)
                feat_b = self._slice_per_sample_hw(feat1, outer_list)
                t_crop = self._slice_per_sample_hw(t_map_full, outer_list)
                del flow1, mask1, feat1, t_map_full

                w0_b = _fullframe_warp(img0, flow_b[:, :2], cx0_list, cy0_list)
                w1_b = _fullframe_warp(img1, flow_b[:, 2:4], cx0_list, cy0_list)
                for idx, blk_b in zip((2, 3, 4), (self.backbone.block2, self.backbone.block3, self.backbone.block4)):
                    wf0_b = _fullframe_warp(f0, flow_b[:, :2], cx0_list, cy0_list)
                    wf1_b = _fullframe_warp(f1, flow_b[:, 2:4], cx0_list, cy0_list)
                    fd_b, mask_b, feat_b = blk_b(
                        torch.cat((w0_b, w1_b, wf0_b, wf1_b, t_crop, mask_b, feat_b), dim=1),
                        flow_b,
                        scale=scale_list[idx],
                    )
                    flow_b = flow_b + fd_b
                    w0_b = _fullframe_warp(img0, flow_b[:, :2], cx0_list, cy0_list)
                    w1_b = _fullframe_warp(img1, flow_b[:, 2:4], cx0_list, cy0_list)
                mask_prob_b = torch.sigmoid(mask_b)
                pred_b = w0_b * mask_prob_b + w1_b * (1.0 - mask_prob_b)
                return self._slice_per_sample_hw(pred_b, rel_xywh)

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
            """Forward 0-GT (hanya menerima pasangan frame `x` (B,6,H,W) & `timestep`)."""
            del training, fastmode, ensemble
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
                    t_map = t_tensor.view(1, 1, 1, 1).expand(b, 1, ph, pw)
                elif t_tensor.ndim == 1:
                    t_map = t_tensor.view(b, 1, 1, 1).expand(b, 1, ph, pw)
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (1, 1):
                    t_map = t_tensor.expand(b, 1, ph, pw)
                elif t_tensor.ndim == 4 and t_tensor.shape[-2:] == (ph, pw):
                    t_map = t_tensor
                else:
                    raise ValueError(f"Bentuk timestep tidak didukung: {tuple(t_tensor.shape)}")
            else:
                t_map = torch.full((b, 1, ph, pw), float(timestep), device=x_pad.device, dtype=x_pad.dtype)

            if self.enable_gated_residual_flow:
                return self._forward_h2(
                    img0=img0,
                    img1=img1,
                    t_map=t_map,
                    scale_list=scale_list,
                    eff_orig_hw=eff_orig_hw,
                    auto_padded=auto_padded,
                    in_h=in_h,
                    in_w=in_w,
                    return_aux=return_aux,
                )

            blocks = (
                self.backbone.block0,
                self.backbone.block1,
                self.backbone.block2,
                self.backbone.block3,
                self.backbone.block4,
            )
            f0 = self.backbone.encode(img0)
            f1 = self.backbone.encode(img1)

            flow_list: List[torch.Tensor] = []
            merged: List[Any] = []
            warped_img0 = img0
            warped_img1 = img1
            flow: Optional[torch.Tensor] = None
            mask_logit: Optional[torch.Tensor] = None
            feat: Optional[torch.Tensor] = None

            vis_logits: Dict[str, torch.Tensor] = {}
            vis_probs: Dict[str, torch.Tensor] = {}

            for i in range(5):
                if flow is None:
                    flow, mask_logit, feat = blocks[i](
                        torch.cat((img0, img1, f0, f1, t_map), dim=1),
                        None,
                        scale=scale_list[i],
                    )
                else:
                    wf0_in = warp(f0, flow[:, :2])
                    wf1_in = warp(f1, flow[:, 2:4])
                    fd, m0, feat = blocks[i](
                        torch.cat((warped_img0, warped_img1, wf0_in, wf1_in, t_map, mask_logit, feat), dim=1),
                        flow,
                        scale=scale_list[i],
                    )
                    mask_logit = m0
                    flow = flow + fd

                flow_list.append(flow)
                warped_img0 = warp(img0, flow[:, :2])
                warped_img1 = warp(img1, flow[:, 2:4])
                merged.append((warped_img0, warped_img1))

                if i in (2, 3, 4):
                    wf0_cur = warp(f0, flow[:, :2])
                    wf1_cur = warp(f1, flow[:, 2:4])
                    valid_0 = self._compute_in_bounds_valid(flow[:, :2], eff_orig_hw)
                    valid_1 = self._compute_in_bounds_valid(flow[:, 2:4], eff_orig_hw)
                    vis_in = self._build_vis_input(
                        feat, warped_img0, warped_img1, valid_0, valid_1, mask_logit, wf0_cur, wf1_cur
                    )
                    if i == 2:
                        v_log, v_prob = self.vis2(vis_in)
                        vis_logits["vis2"] = v_log
                        vis_probs["vis2"] = v_prob
                        feat = self._inject_vis_into_feat(feat, v_prob, self.inj_2to3)
                    elif i == 3:
                        v_log, v_prob = self.vis3(vis_in)
                        vis_logits["vis3"] = v_log
                        vis_probs["vis3"] = v_prob
                        feat = self._inject_vis_into_feat(feat, v_prob, self.inj_3to4)
                    else:
                        v_log, v_prob = self.vis4(vis_in)
                        vis_logits["vis4"] = v_log
                        vis_probs["vis4"] = v_prob

            v4 = vis_probs["vis4"]
            alpha_val = self.alpha.to(device=mask_logit.device, dtype=mask_logit.dtype)
            fused_mask_logit = mask_logit + alpha_val * (v4[:, 0:1] - v4[:, 1:2])
            final_mask = torch.sigmoid(fused_mask_logit)
            pred = warped_img0 * final_mask + warped_img1 * (1.0 - final_mask)
            merged[4] = pred

            if auto_padded:
                h_out, w_out = in_h, in_w
                flow_list = [fl[:, :, :h_out, :w_out] for fl in flow_list]
                merged = [
                    (m[0][:, :, :h_out, :w_out], m[1][:, :, :h_out, :w_out]) if isinstance(m, tuple) else m[:, :, :h_out, :w_out]
                    for m in merged
                ]
                fused_mask_logit = fused_mask_logit[:, :, :h_out, :w_out]
                mask_logit_base = mask_logit[:, :, :h_out, :w_out]
                final_mask = final_mask[:, :, :h_out, :w_out]
                warped_img0 = warped_img0[:, :, :h_out, :w_out]
                warped_img1 = warped_img1[:, :, :h_out, :w_out]
                vis_logits = {k: v[:, :, :h_out, :w_out] for k, v in vis_logits.items()}
                vis_probs = {k: v[:, :, :h_out, :w_out] for k, v in vis_probs.items()}
                pred = merged[4]
            else:
                mask_logit_base = mask_logit

            if return_aux:
                aux = {
                    "pred": pred,
                    "warped_img0": warped_img0,
                    "warped_img1": warped_img1,
                    "mask_logit_base": mask_logit_base,
                    "mask_logit_fused": fused_mask_logit,
                    "mask": final_mask,
                    "alpha_raw": self.alpha_raw,
                    "alpha": self.alpha,
                    "vis_logits": vis_logits,
                    "vis_probs": vis_probs,
                    "flow_list": flow_list,
                }
                return flow_list, fused_mask_logit, merged, aux

            return flow_list, fused_mask_logit, merged

        def _forward_h2(
            self,
            *,
            img0: torch.Tensor,
            img1: torch.Tensor,
            t_map: torch.Tensor,
            scale_list: Sequence[int],
            eff_orig_hw: Tuple[int, int],
            auto_padded: bool,
            in_h: int,
            in_w: int,
            return_aux: bool,
        ):
            """Forward full-frame 0-GT mode H2 (`enable_gated_residual_flow=True`), kompatibel `l2_guards.py`."""
            for bname in ALL_BACKBONE_BLOCKS:
                mod = getattr(self.backbone, bname)
                if any(p.requires_grad for p in mod.parameters()):
                    raise RuntimeError(
                        f"Mode H2 mewajibkan seluruh backbone beku, tetapi backbone.{bname} memiliki requires_grad=True."
                    )

            flow_list: List[torch.Tensor] = []
            merged: List[Any] = []

            with torch.no_grad():
                f0 = self.backbone.encode(img0)
                f1 = self.backbone.encode(img1)

                flow0, mask0, feat0 = self.backbone.block0(
                    torch.cat((img0, img1, f0, f1, t_map), dim=1),
                    None,
                    scale=scale_list[0],
                )
                flow_list.append(flow0)
                w0_0 = warp(img0, flow0[:, :2])
                w1_0 = warp(img1, flow0[:, 2:4])
                merged.append((w0_0, w1_0))

                wf0_b1 = warp(f0, flow0[:, :2])
                wf1_b1 = warp(f1, flow0[:, 2:4])
                fd1, mask1, feat1 = self.backbone.block1(
                    torch.cat((w0_0, w1_0, wf0_b1, wf1_b1, t_map, mask0, feat0), dim=1),
                    flow0,
                    scale=scale_list[1],
                )
                flow1 = flow0 + fd1
                flow_list.append(flow1)
                w0_1 = warp(img0, flow1[:, :2])
                w1_1 = warp(img1, flow1[:, 2:4])
                merged.append((w0_1, w1_1))

                flow_b = flow1
                mask_b = mask1
                feat_b = feat1
                w0_b = w0_1
                w1_b = w1_1
                for idx, blk_b in zip((2, 3, 4), (self.backbone.block2, self.backbone.block3, self.backbone.block4)):
                    wf0_b = warp(f0, flow_b[:, :2])
                    wf1_b = warp(f1, flow_b[:, 2:4])
                    fd_b, mask_b, feat_b = blk_b(
                        torch.cat((w0_b, w1_b, wf0_b, wf1_b, t_map, mask_b, feat_b), dim=1),
                        flow_b,
                        scale=scale_list[idx],
                    )
                    flow_b = flow_b + fd_b
                    w0_b = warp(img0, flow_b[:, :2])
                    w1_b = warp(img1, flow_b[:, 2:4])
                mask_prob_b = torch.sigmoid(mask_b)
                pred_b = w0_b * mask_prob_b + w1_b * (1.0 - mask_prob_b)
                gate_in_full, line_maps_full = self._build_gate_inputs(
                    img0,
                    img1,
                    w0_b,
                    w1_b,
                    pred_b,
                    mask_prob_b,
                    flow_b,
                    gate_arch_version=self.gate_arch_version,
                )

            use_twin_ckpt = self.twin_grad_ckpt and torch.is_grad_enabled()
            grad_checkpoint = None
            if use_twin_ckpt:
                from torch.utils.checkpoint import checkpoint as grad_checkpoint

            flow_t = flow1
            mask_t = mask1
            feat_t = feat1
            w0_t = w0_1
            w1_t = w1_1
            for idx, blk_t in zip((2, 3, 4), (self.res_block2, self.res_block3, self.res_block4)):
                wf0_t = warp(f0, flow_t[:, :2])
                wf1_t = warp(f1, flow_t[:, 2:4])
                twin_in = torch.cat((w0_t, w1_t, wf0_t, wf1_t, t_map, mask_t, feat_t), dim=1)
                if use_twin_ckpt and grad_checkpoint is not None:
                    sc_cur = scale_list[idx]
                    fd_t, mask_t, feat_t = grad_checkpoint(
                        lambda x_in, fl_in, _b=blk_t, _s=sc_cur: _b(x_in, fl_in, scale=_s),
                        twin_in,
                        flow_t,
                        use_reentrant=False,
                    )
                else:
                    fd_t, mask_t, feat_t = blk_t(twin_in, flow_t, scale=scale_list[idx])
                flow_t = flow_t + fd_t
                if idx in (2, 3):
                    flow_list.append(flow_t)
                    w0_t = warp(img0, flow_t[:, :2])
                    w1_t = warp(img1, flow_t[:, 2:4])
                    merged.append((w0_t, w1_t))

            gate_logits_half, gate_logits_full, gate_prob = self.damage_gate(gate_in_full, line_maps_full)
            flow_t_fp32 = flow_t.float()
            delta_flow = flow_t_fp32 - flow_b.float()
            gate_for_flow = gate_prob.detach().float() if self.detach_gate_in_flow else gate_prob.float()
            flow_final = flow_b.float() + gate_for_flow * delta_flow

            flow_list.append(flow_final)
            warped_img0 = _fullframe_warp(img0, flow_final[:, :2], 0, 0)
            warped_img1 = _fullframe_warp(img1, flow_final[:, 2:4], 0, 0)

            wf0_fin = _fullframe_warp(f0, flow_final[:, :2], 0, 0)
            wf1_fin = _fullframe_warp(f1, flow_final[:, 2:4], 0, 0)
            valid_0 = self._compute_in_bounds_valid(flow_final[:, :2], eff_orig_hw)
            valid_1 = self._compute_in_bounds_valid(flow_final[:, 2:4], eff_orig_hw)

            vis_logits: Dict[str, torch.Tensor] = {}
            vis_probs: Dict[str, torch.Tensor] = {}
            feat_v = feat_b
            v2_log, v2_prob = self.vis2(
                self._build_vis_input(feat_v, warped_img0, warped_img1, valid_0, valid_1, mask_b, wf0_fin, wf1_fin)
            )
            vis_logits["vis2"] = v2_log
            vis_probs["vis2"] = v2_prob
            feat_v = self._inject_vis_into_feat(feat_v, v2_prob, self.inj_2to3)

            v3_log, v3_prob = self.vis3(
                self._build_vis_input(feat_v, warped_img0, warped_img1, valid_0, valid_1, mask_b, wf0_fin, wf1_fin)
            )
            vis_logits["vis3"] = v3_log
            vis_probs["vis3"] = v3_prob
            feat_v = self._inject_vis_into_feat(feat_v, v3_prob, self.inj_3to4)

            v4_log, v4_prob = self.vis4(
                self._build_vis_input(feat_v, warped_img0, warped_img1, valid_0, valid_1, mask_b, wf0_fin, wf1_fin)
            )
            vis_logits["vis4"] = v4_log
            vis_probs["vis4"] = v4_prob

            v4 = vis_probs["vis4"]
            alpha_val = self.alpha.to(device=mask_b.device, dtype=mask_b.dtype)
            fused_mask_logit = mask_b + alpha_val * (v4[:, 0:1] - v4[:, 1:2])
            delta_mask_logit: Optional[torch.Tensor] = None
            if self.enable_gated_twin_mask:
                delta_mask_logit = mask_t.float() - mask_b.float()
                gate_for_mask = gate_for_flow
                fused_mask_logit = fused_mask_logit + (gate_for_mask * delta_mask_logit).to(
                    dtype=fused_mask_logit.dtype
                )
            final_mask = torch.sigmoid(fused_mask_logit)
            pred = warped_img0 * final_mask + warped_img1 * (1.0 - final_mask)
            merged.append(pred)

            if auto_padded:
                h_out, w_out = in_h, in_w
                hh_out, ww_out = max(1, h_out // 2), max(1, w_out // 2)
                flow_list = [fl[:, :, :h_out, :w_out] for fl in flow_list]
                merged = [
                    (m[0][:, :, :h_out, :w_out], m[1][:, :, :h_out, :w_out]) if isinstance(m, tuple) else m[:, :, :h_out, :w_out]
                    for m in merged
                ]
                fused_mask_logit = fused_mask_logit[:, :, :h_out, :w_out]
                mask_logit_base = mask_b[:, :, :h_out, :w_out]
                mask_base_out = mask_prob_b[:, :, :h_out, :w_out]
                final_mask = final_mask[:, :, :h_out, :w_out]
                warped_img0 = warped_img0[:, :, :h_out, :w_out]
                warped_img1 = warped_img1[:, :, :h_out, :w_out]
                vis_logits = {k: v[:, :, :h_out, :w_out] for k, v in vis_logits.items()}
                vis_probs = {k: v[:, :, :h_out, :w_out] for k, v in vis_probs.items()}
                flow_b_out = flow_b[:, :, :h_out, :w_out]
                flow_t_out = flow_t_fp32[:, :, :h_out, :w_out]
                delta_flow_out = delta_flow[:, :, :h_out, :w_out]
                gate_logits_half_out = gate_logits_half[:, :, :hh_out, :ww_out]
                gate_logits_full_out = gate_logits_full[:, :, :h_out, :w_out]
                gate_prob_out = gate_prob[:, :, :h_out, :w_out]
                pred_b_out = pred_b[:, :, :h_out, :w_out]
                delta_mask_logit_out = delta_mask_logit[:, :, :h_out, :w_out] if delta_mask_logit is not None else None
                pred = merged[4]
            else:
                mask_logit_base = mask_b
                mask_base_out = mask_prob_b
                flow_b_out = flow_b
                flow_t_out = flow_t_fp32
                delta_flow_out = delta_flow
                gate_logits_half_out = gate_logits_half
                gate_logits_full_out = gate_logits_full
                gate_prob_out = gate_prob
                pred_b_out = pred_b
                delta_mask_logit_out = delta_mask_logit

            if return_aux:
                aux = {
                    "pred": pred,
                    "warped_img0": warped_img0,
                    "warped_img1": warped_img1,
                    "mask_logit_base": mask_logit_base,
                    "mask_logit_fused": fused_mask_logit,
                    "mask": final_mask,
                    "alpha_raw": self.alpha_raw,
                    "alpha": self.alpha,
                    "vis_logits": vis_logits,
                    "vis_probs": vis_probs,
                    "flow_list": flow_list,
                    "flow_base": flow_b_out,
                    "flow_twin": flow_t_out,
                    "delta_flow": delta_flow_out,
                    "gate_logits_half": gate_logits_half_out,
                    "gate_logits_full": gate_logits_full_out,
                    "gate_prob": gate_prob_out,
                    "pred_base": pred_b_out,
                    "mask_base": mask_base_out,
                    "mask_final": final_mask,
                }
                if delta_mask_logit_out is not None:
                    aux["delta_mask_logit"] = delta_mask_logit_out
                return flow_list, fused_mask_logit, merged, aux

            return flow_list, fused_mask_logit, merged

    _NN_CLASSES_CACHE = (VisibilityHead, DamageGateNet, IFNetAnimeV3)
    return _NN_CLASSES_CACHE


def build_ifnet_anime_v3(
    *,
    backbone_ckpt_path: Optional[Path] = None,
    unfrozen_blocks: Sequence[str] = DEFAULT_UNFROZEN_BLOCKS,
    device: str = "cpu",
    enable_gated_residual_flow: bool = False,
    gate_base_ch: int = DEFAULT_GATE_BASE_CH,
    twin_grad_ckpt: bool = False,
    gate_arch_version: str = "v1",
    detach_gate_in_flow: Optional[bool] = None,
    gate_dropout: float = 0.0,
    enable_gated_twin_mask: bool = False,
) -> Any:
    """Bangun `IFNetAnimeV3`, opsional strict-load `flownet.pkl` (dan sinkronkan twin H2), lalu pindahkan ke `device`."""
    _, _, IFNetAnimeV3Cls = _build_nn_classes()
    model = IFNetAnimeV3Cls(
        unfrozen_blocks=unfrozen_blocks,
        enable_gated_residual_flow=enable_gated_residual_flow,
        gate_base_ch=gate_base_ch,
        twin_grad_ckpt=twin_grad_ckpt,
        gate_arch_version=gate_arch_version,
        detach_gate_in_flow=detach_gate_in_flow,
        gate_dropout=gate_dropout,
        enable_gated_twin_mask=enable_gated_twin_mask,
    )
    if backbone_ckpt_path is not None:
        load_backbone_weights_strict(model.backbone, Path(backbone_ckpt_path))
        if enable_gated_residual_flow:
            model.sync_twin_from_backbone()
    dev = _canonicalize_device(device)
    _sync_warplayer_device(dev)
    return model.to(dev)


def save_anime_v3_checkpoint(
    model: Any,
    ckpt_path: Path,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    ema_state_dict: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Simpan checkpoint `IFNetAnimeV3` aman `weights_only=True` secara atomik (kompatibel legacy, H2 v1 & H2 v2)."""
    import os
    import tempfile
    import torch

    dest = Path(ckpt_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta_clean = _validate_primitive_tree(dict(metadata or {}), path="metadata")
    is_h2 = bool(getattr(model, "enable_gated_residual_flow", False))
    gate_arch_version = _require_gate_arch_version(getattr(model, "gate_arch_version", "v1")) if is_h2 else "v1"
    if is_h2:
        schema_ver = SCHEMA_VERSION_H2_V2 if gate_arch_version == "v2" else SCHEMA_VERSION_H2
    else:
        schema_ver = SCHEMA_VERSION
    payload: Dict[str, Any] = {
        "schema_version": schema_ver,
        "arch": ARCH_NAME,
        "wf30_plan_digest_prefix": WF30_PLAN_DIGEST_PREFIX,
        "unfrozen_blocks": list(getattr(model, "unfrozen_blocks", DEFAULT_UNFROZEN_BLOCKS)),
        "alpha": float(model.alpha.detach().cpu().item()),
        "alpha_raw": float(model.alpha_raw.detach().cpu().item()),
        "metadata": meta_clean,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if is_h2:
        payload["enable_gated_residual_flow"] = True
        payload["gate_base_ch"] = int(getattr(model, "gate_base_ch", DEFAULT_GATE_BASE_CH))
        payload["twin_grad_ckpt"] = bool(getattr(model, "twin_grad_ckpt", False))
        payload["gate_arch_version"] = gate_arch_version
        payload["detach_gate_in_flow"] = bool(
            getattr(model, "detach_gate_in_flow", gate_arch_version == "v2")
        )
        payload["gate_dropout"] = _require_gate_dropout(getattr(model, "gate_dropout", 0.0))
        payload["enable_gated_twin_mask"] = bool(getattr(model, "enable_gated_twin_mask", False))
    if ema_state_dict is not None:
        payload["ema_state_dict"] = {k: v.detach().cpu() for k, v in ema_state_dict.items()}

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".pt", dir=str(dest.parent))
    tmp_p = Path(tmp_name)
    try:
        os.close(fd)
        torch.save(payload, str(tmp_p))
        os.replace(str(tmp_p), str(dest))
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise
    return dest


def load_anime_v3_checkpoint(
    ckpt_path: Path,
    *,
    device: str = "cpu",
    use_ema: bool = True,
    unfrozen_blocks: Optional[Sequence[str]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Muat checkpoint `IFNetAnimeV3` (legacy WF #30-32, H2 v1 WF #33, H2 v2 WF #34) dengan `weights_only=True` & `strict=True`."""
    import torch

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint IFNetAnimeV3 tidak ditemukan: {p}")
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Format checkpoint IFNetAnimeV3 tidak valid: {p}")
    sv = raw.get("schema_version")
    if sv not in SUPPORTED_SCHEMA_VERSIONS or raw.get("arch") != ARCH_NAME:
        raise ValueError(
            f"Metadata checkpoint tidak cocok: expected schema in {SUPPORTED_SCHEMA_VERSIONS!r} & arch={ARCH_NAME!r}, "
            f"got ({sv!r}, {raw.get('arch')!r})"
        )
    ub = unfrozen_blocks if unfrozen_blocks is not None else raw.get("unfrozen_blocks", DEFAULT_UNFROZEN_BLOCKS)
    raw_h2_flag = raw.get("enable_gated_residual_flow", False)
    if not isinstance(raw_h2_flag, bool):
        raise ValueError(f"enable_gated_residual_flow pada checkpoint wajib bool, diterima: {raw_h2_flag!r}")
    raw_gtm_flag = raw.get("enable_gated_twin_mask", False)
    if not isinstance(raw_gtm_flag, bool):
        raise ValueError(f"enable_gated_twin_mask pada checkpoint wajib bool, diterima: {raw_gtm_flag!r}")
    if sv == SCHEMA_VERSION and raw_h2_flag:
        raise ValueError(
            f"Ketidakcocokan schema checkpoint: schema_version={sv!r} tetapi enable_gated_residual_flow=True."
        )
    is_h2 = (sv in (SCHEMA_VERSION_H2, SCHEMA_VERSION_H2_V2)) or raw_h2_flag
    if raw_gtm_flag and not is_h2:
        raise ValueError(
            f"Ketidakcocokan schema checkpoint: enable_gated_twin_mask=True mewajibkan mode H2 (schema_version={sv!r})."
        )

    sd = raw.get("ema_state_dict") if (use_ema and isinstance(raw.get("ema_state_dict"), Mapping)) else raw.get("state_dict")
    if not isinstance(sd, Mapping):
        raise ValueError(f"Checkpoint IFNetAnimeV3 tidak memiliki state_dict valid: {p}")

    _, _, IFNetAnimeV3Cls = _build_nn_classes()
    if is_h2:
        raw_arch = raw.get("gate_arch_version")
        if sv == SCHEMA_VERSION_H2_V2:
            if raw_arch is not None and raw_arch != "v2":
                raise ValueError(
                    f"Ketidakcocokan schema/arsitektur checkpoint: schema_version={sv!r} "
                    f"tetapi gate_arch_version={raw_arch!r}"
                )
            gate_arch_version = "v2"
        else:
            if raw_arch is not None and raw_arch != "v1":
                raise ValueError(
                    f"Ketidakcocokan schema/arsitektur checkpoint: schema_version={sv!r} "
                    f"tetapi gate_arch_version={raw_arch!r}"
                )
            gate_arch_version = "v1"
        gate_arch_version = _require_gate_arch_version(gate_arch_version)
        gate_base_ch = _require_int(raw.get("gate_base_ch", DEFAULT_GATE_BASE_CH), "gate_base_ch")
        twin_grad_ckpt = bool(raw.get("twin_grad_ckpt", False))
        detach_gate_in_flow = _resolve_detach_gate_in_flow(
            raw.get("detach_gate_in_flow", None), gate_arch_version
        )
        gate_dropout = _require_gate_dropout(raw.get("gate_dropout", 0.0))
        model = IFNetAnimeV3Cls(
            unfrozen_blocks=ub,
            enable_gated_residual_flow=True,
            gate_base_ch=gate_base_ch,
            twin_grad_ckpt=twin_grad_ckpt,
            gate_arch_version=gate_arch_version,
            detach_gate_in_flow=detach_gate_in_flow,
            gate_dropout=gate_dropout,
            enable_gated_twin_mask=raw_gtm_flag,
        )
        expected_in_ch = GATE_V2_INPUT_CHANNELS if gate_arch_version == "v2" else GATE_INPUT_CHANNELS
        enc1_w = sd.get("damage_gate.enc1.0.weight")
        if enc1_w is None or getattr(enc1_w, "ndim", -1) != 4 or int(enc1_w.shape[1]) != expected_in_ch:
            got_shape = None if enc1_w is None else tuple(enc1_w.shape)
            raise ValueError(
                f"Ketidakcocokan kanal DamageGateNet ({gate_arch_version}): expected in_ch={expected_in_ch}, "
                f"got damage_gate.enc1.0.weight shape={got_shape}"
            )
        if gate_arch_version == "v2" and "damage_gate.d1_proj.weight" not in sd:
            raise ValueError("Checkpoint H2 v2 tidak memiliki parameter wajib damage_gate.d1_proj.weight.")
        if gate_arch_version == "v1" and "damage_gate.refine_conv1.weight" not in sd:
            raise ValueError("Checkpoint H2 v1 tidak memiliki parameter wajib damage_gate.refine_conv1.weight.")
    else:
        model = IFNetAnimeV3Cls(unfrozen_blocks=ub)
    model.load_state_dict(sd, strict=True)
    dev = _canonicalize_device(device)
    _sync_warplayer_device(dev)
    meta = dict(raw.get("metadata", {})) if isinstance(raw.get("metadata"), Mapping) else {}
    return model.to(dev), meta


def __getattr__(name: str) -> Any:
    if name in ("VisibilityHead", "DamageGateNet", "IFNetAnimeV3"):
        vis_cls, gate_cls, net_cls = _build_nn_classes()
        if name == "VisibilityHead":
            return vis_cls
        if name == "DamageGateNet":
            return gate_cls
        return net_cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SCHEMA_VERSION",
    "SCHEMA_VERSION_H2",
    "SCHEMA_VERSION_H2_V2",
    "SUPPORTED_SCHEMA_VERSIONS",
    "ARCH_NAME",
    "WF30_PLAN_DIGEST_PREFIX",
    "SCALE_10_LIST",
    "PAD_FACTOR_10",
    "VIS_INPUT_CHANNELS",
    "VIS_HIDDEN_CHANNELS",
    "VIS_OUT_CHANNELS",
    "FEAT_CHANNELS",
    "ALPHA_SCALE",
    "DEFAULT_GATE_BASE_CH",
    "GATE_INPUT_CHANNELS",
    "GATE_V2_INPUT_CHANNELS",
    "GATE_REFINE_LINE_CHANNELS",
    "GATE_V2_REFINE_CHANNELS",
    "GATE_V2_REFINE_EXTRA_CHANNELS",
    "SUPPORTED_GATE_ARCH_VERSIONS",
    "ALLOWED_BACKBONE_TRAINING_ONLY_PREFIXES",
    "DEFAULT_UNFROZEN_BLOCKS",
    "ALLOWED_UNFROZEN_BLOCKS",
    "ALL_BACKBONE_BLOCKS",
    "sha256_file",
    "compute_fullframe_crop_window",
    "load_backbone_weights_strict",
    "build_ifnet_anime_v3",
    "save_anime_v3_checkpoint",
    "load_anime_v3_checkpoint",
    "VisibilityHead",
    "DamageGateNet",
    "IFNetAnimeV3",
]
