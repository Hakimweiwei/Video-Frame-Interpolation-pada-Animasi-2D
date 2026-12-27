"""
scripts/stage_b_mhss/selector_and_loss.py — Paket 27B/28B/29B (WF #29 Rev 4, Leticia):
Model `MHSSSelector` dual-resolusi 0-GT (<500K parameter, tanpa `feat` block4,
Arm 2 `NoNorm + res_scale=0.1` + init Kaiming agar invarian crop-vs-full & bebas
kolaps gate), pembangun fitur 55 kanal bebas-GT dengan guard isolasi ketat, fungsi loss
pelindung area bersih (`M_clean = (damaged_mask_u8 == 0)`, `L_selector` dengan
pengaman batch kosong, dan `L_gate_aux` BCE-with-logits FP32 untuk `C3` & `C5`),
LPIPS spasial diferensiabel, dan uji kewarasan overfit <=16 crop.

Invarian kunci:
  - `0` edit berkas eksisting/beku (`precheck_v3/*`, `precheck_v4/*`, `model/*`).
  - Impor langsung `DAMAGED_LPIPS_THRESH` (0.35), `RECOVERED_REL_DROP` (0.20),
    dan `CLEAN_LPIPS_MAX` (0.001) tanpa hardcode ulang.
  - `torch_on_import == False`: tidak ada `import torch` di level modul.
  - `0` statement `assert` produksi (memakai `ValueError`/`RuntimeError`).
  - Isolasi GT keras + tolak `tau > 0` saat `model.training == True`.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.precheck_v3.metrics_g1_v3 import DAMAGED_LPIPS_THRESH, RECOVERED_REL_DROP
from scripts.precheck_v4.oracle_and_stats import CLEAN_LPIPS_MAX


# ----------------------------------------------------------------------------- Konstanta Publik Terkunci

PLAN_DIGEST_LOCKED: str = "afa6d523b0bfabdf969a88cba2745f96d398f1a850b4a873e2b9720db67645f2"
SELECTOR_ARCH_VERSION: str = "mhss_v4_nonorm_rs01"
SELECTOR_NORM_TYPE: str = "none_res_scale_0p1"
RES_BLOCK_SCALE: float = 0.1
AUX_GATE_BCE_W_POS: float = 0.05
AUX_GATE_BCE_W_NEG: float = 0.05
OVERFIT_16_LR: float = 3e-4
OVERFIT_16_WARMUP_STEPS: int = 60
GATE_SELECTIVE_MIN_G_SEL: float = 0.10
GATE_SELECTIVE_MIN_RATIO: float = 3.0

MAX_SELECTOR_PARAMS: int = 500_000
SELECTOR_TEMP_T: float = 0.05
LAMBDA_SPARSE_CLEAN: float = 0.01
DEFAULT_LOSS_MARGIN_PX: int = 32
DEFAULT_LAMBDA_CLEAN_GRID: Tuple[float, ...] = (1.0, 3.0)
DEFAULT_TAU_GRID: Tuple[float, ...] = (0.0, 0.02, 0.05, 0.10)
WARMUP_EPOCHS: int = 1
MAIN_EPOCHS: int = 5
BIAS_G_PRIMARY: float = -3.0
BIAS_G_FALLBACK: float = -4.0
STEP0_CLEAN_FALLBACK_THRESH: float = 0.0005
SELECTOR_IN_CHANNELS: int = 55

_SUPERVISION_KEYS: Tuple[str, ...] = (
    "gt",
    "lpips_base",
    "lpips_w0_s10",
    "lpips_w1_s10",
    "lpips_w0_c4b",
    "lpips_w1_c4b",
    "lpips_w0_flip",
    "lpips_w1_flip",
    "damaged_mask_u8",
    "selector_valid_c3_u8",
    "selector_valid_c5_u8",
)

FORBIDDEN_GT_KEYS: FrozenSet[str] = frozenset(
    _SUPERVISION_KEYS
    + (
        "supervision",
        "gt_img",
        "target",
        "lpips_map",
        "damaged_mask",
        "clean_mask",
    )
)

_FORBIDDEN_GT_KEYS_LOWER: FrozenSet[str] = frozenset(k.lower() for k in FORBIDDEN_GT_KEYS)
_FORBIDDEN_SUBSTRINGS: Tuple[str, ...] = (
    "lpips",
    "supervision",
    "damaged_mask",
    "selector_valid",
    "clean_mask",
)


# ----------------------------------------------------------------------------- 1. Guard Isolasi GT Keras

def _scan_mapping_for_gt_leakage(obj: Any, path_prefix: str) -> None:
    if isinstance(obj, Mapping):
        for raw_key, val in obj.items():
            key = str(raw_key)
            key_low = key.strip().lower()
            full_path = f"{path_prefix}.{key}" if path_prefix else key
            if key_low in _FORBIDDEN_GT_KEYS_LOWER or key_low.startswith("gt_") or key_low.endswith("_gt"):
                raise ValueError(
                    f"Kebocoran GT terdeteksi pada inputs di {full_path!r}: kunci terlarang {key!r}."
                )
            for sub in _FORBIDDEN_SUBSTRINGS:
                if sub in key_low:
                    raise ValueError(
                        f"Kebocoran GT terdeteksi pada inputs di {full_path!r}: mengandung pola terlarang {sub!r}."
                    )
            if isinstance(val, (Mapping, list, tuple)):
                _scan_mapping_for_gt_leakage(val, full_path)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            if isinstance(item, (Mapping, list, tuple)):
                _scan_mapping_for_gt_leakage(item, f"{path_prefix}[{idx}]")


def assert_no_gt_leakage_in_inputs(inputs: Mapping[str, Any]) -> None:
    """
    Fail-closed (`ValueError`) bila ada kunci turunan GT/supervisi pada level atas
    maupun nested mapping di `inputs`.
    """
    if not isinstance(inputs, Mapping):
        raise ValueError(f"inputs wajib berupa Mapping, diterima: {type(inputs).__name__}")
    _scan_mapping_for_gt_leakage(inputs, "")


# ----------------------------------------------------------------------------- Helper Tensor Lazy-Torch

def _validate_pool_name(pool_name: str) -> str:
    p = str(pool_name).strip().upper()
    if p not in ("C3", "C5"):
        raise ValueError(f"pool_name wajib 'C3' atau 'C5', diterima: {pool_name!r}")
    return p


def _to_tensor(val: Any, *, dtype: Any, device: Any) -> Any:
    import torch

    if isinstance(val, torch.Tensor):
        return val.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(val), dtype=dtype, device=device)


def _to_bchw_rgb(val: Any, name: str, *, device: Any) -> Any:
    import torch

    t = _to_tensor(val, dtype=torch.float32, device=device)
    if t.ndim == 3:
        if t.shape[2] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif t.shape[0] == 3:
            t = t.unsqueeze(0)
        else:
            raise ValueError(f"{name} 3D wajib berbentuk (H,W,3) atau (3,H,W), diterima: {tuple(t.shape)}")
    elif t.ndim == 4:
        if t.shape[1] == 3:
            pass
        elif t.shape[3] == 3:
            t = t.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"{name} 4D wajib berbentuk (B,3,H,W) atau (B,H,W,3), diterima: {tuple(t.shape)}")
    else:
        raise ValueError(f"{name} wajib 3D/4D RGB, diterima: {tuple(t.shape)}")
    return t.contiguous()


def _to_b1hw_scalar(val: Any, name: str, *, device: Any) -> Any:
    import torch

    t = _to_tensor(val, dtype=torch.float32, device=device)
    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(0)
    elif t.ndim == 3:
        if t.shape[0] == 1:
            t = t.unsqueeze(0)
        elif t.shape[2] == 1:
            t = t.permute(2, 0, 1).unsqueeze(0)
        else:
            t = t.unsqueeze(1)
    elif t.ndim == 4:
        if t.shape[1] == 1:
            pass
        elif t.shape[3] == 1:
            t = t.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"{name} 4D skalar wajib 1 kanal, diterima: {tuple(t.shape)}")
    else:
        raise ValueError(f"{name} wajib 2D/3D/4D peta skalar, diterima: {tuple(t.shape)}")
    return t.contiguous()


def _to_bhw_mask_u8(val: Any, name: str, *, device: Any) -> Any:
    import torch

    if isinstance(val, torch.Tensor):
        t = val.to(device=device)
        if t.dtype == torch.bool:
            t = t.to(dtype=torch.uint8)
        elif t.dtype != torch.uint8:
            t = (t > 0).to(dtype=torch.uint8)
    else:
        arr = np.asarray(val)
        if arr.dtype == np.bool_:
            arr_u8 = arr.astype(np.uint8)
        elif arr.dtype == np.uint8:
            arr_u8 = arr
        else:
            arr_u8 = (arr > 0).astype(np.uint8)
        t = torch.as_tensor(arr_u8, dtype=torch.uint8, device=device)

    if t.ndim == 2:
        t = t.unsqueeze(0)
    elif t.ndim == 3:
        if t.shape[0] == 1:
            pass
        elif t.shape[2] == 1:
            t = t[:, :, 0].unsqueeze(0)
        else:
            pass  # (B, H, W)
    elif t.ndim == 4:
        if t.shape[1] == 1:
            t = t[:, 0]
        elif t.shape[3] == 1:
            t = t[:, :, :, 0]
        else:
            raise ValueError(f"{name} 4D mask wajib 1 kanal, diterima: {tuple(t.shape)}")
    else:
        raise ValueError(f"{name} wajib 2D/3D/4D mask, diterima: {tuple(t.shape)}")
    return t.contiguous()


def _to_b4hw_flow(val: Any, name: str, *, device: Any) -> Any:
    import torch

    t = _to_tensor(val, dtype=torch.float32, device=device)
    if t.ndim == 3:
        if t.shape[0] == 4:
            t = t.unsqueeze(0)
        elif t.shape[2] == 4:
            t = t.permute(2, 0, 1).unsqueeze(0)
        else:
            raise ValueError(f"{name} 3D flow wajib (4,H,W) atau (H,W,4), diterima: {tuple(t.shape)}")
    elif t.ndim == 4:
        if t.shape[1] == 4:
            pass
        elif t.shape[3] == 4:
            t = t.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"{name} 4D flow wajib (B,4,H,W) atau (B,H,W,4), diterima: {tuple(t.shape)}")
    else:
        raise ValueError(f"{name} wajib 3D/4D flow, diterima: {tuple(t.shape)}")
    return t.contiguous()


def _sobel_mag_bchw(rgb_bchw: Any, *, eps: float = 1e-4) -> Any:
    """
    Magnitudo gradien Sobel dalam `float32` dengan `eps=1e-4` agar 0 underflow FP16
    dan gradien halus di piksel datar. Keluaran: `(B, 1, H, W)` float32.
    """
    import torch
    import torch.nn.functional as F

    x = rgb_bchw.float()
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).float()
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=x.device,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
        device=x.device,
    ).view(1, 1, 3, 3)
    g_pad = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(g_pad, kx)
    gy = F.conv2d(g_pad, ky)
    return torch.sqrt(gx * gx + gy * gy + float(eps)) * 0.25


def _signed_log_flow(flow_bchw: Any) -> Any:
    import torch

    f = flow_bchw.float()
    return torch.sign(f) * torch.log1p(torch.abs(f)) * 0.25


def _as_int_coord(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} tidak boleh bool, diterima: {val!r}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if (not math.isfinite(fv)) or (fv != math.trunc(fv)):
            raise ValueError(f"{name} wajib bilangan bulat finite, diterima: {val!r}")
        return int(fv)
    if hasattr(val, "ndim") and int(getattr(val, "ndim")) == 0 and hasattr(val, "item"):
        return _as_int_coord(val.item(), name)
    raise ValueError(f"{name} wajib bilangan bulat, diterima: {type(val).__name__} ({val!r})")


def _parse_pair_or_batch_pairs(raw: Any, b_sz: int, name: str) -> List[Tuple[int, int]]:
    """
    Terima pasangan tunggal `(a, b)` (di-broadcast ke `b_sz`) ATAU batch `[(a0, b0), ...]`
    sepanjang `b_sz` (termasuk ndarray/tensor 1D `(2,)` atau 2D `(B, 2)`).
    """
    if hasattr(raw, "ndim") and hasattr(raw, "tolist"):
        ndim = int(getattr(raw, "ndim"))
        if ndim == 1:
            seq = raw.tolist()
            if len(seq) != 2:
                raise ValueError(f"{name} 1D wajib panjang 2, diterima: {len(seq)}")
            pair = (_as_int_coord(seq[0], f"{name}[0]"), _as_int_coord(seq[1], f"{name}[1]"))
            return [pair for _ in range(b_sz)]
        if ndim == 2:
            rows = raw.tolist()
            if len(rows) != b_sz:
                raise ValueError(f"Panjang batch {name}={len(rows)} tidak cocok dengan B={b_sz}.")
            out: List[Tuple[int, int]] = []
            for idx, r in enumerate(rows):
                if (not isinstance(r, (list, tuple))) or len(r) != 2:
                    raise ValueError(f"{name}[{idx}] wajib berpasangan 2 elemen.")
                out.append((_as_int_coord(r[0], f"{name}[{idx}][0]"), _as_int_coord(r[1], f"{name}[{idx}][1]")))
            return out
        raise ValueError(f"{name} wajib 1D (2,) atau 2D (B,2), diterima ndim={ndim}")

    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"{name} wajib berupa pasangan (a, b) atau Sequence[(a, b)], diterima: {type(raw).__name__}")

    items = list(raw)
    if not items:
        raise ValueError(f"{name} tidak boleh kosong.")

    first = items[0]
    first_is_scalar = (
        isinstance(first, (int, float, np.integer, np.floating, bool))
        or (hasattr(first, "ndim") and int(getattr(first, "ndim")) == 0)
    )
    if first_is_scalar:
        if len(items) != 2:
            raise ValueError(f"{name} tunggal wajib tepat 2 elemen, diterima: {len(items)}")
        pair = (_as_int_coord(items[0], f"{name}[0]"), _as_int_coord(items[1], f"{name}[1]"))
        return [pair for _ in range(b_sz)]

    if len(items) != b_sz:
        raise ValueError(f"Panjang batch {name}={len(items)} tidak cocok dengan B={b_sz}.")
    out_seq: List[Tuple[int, int]] = []
    for idx, elem in enumerate(items):
        if hasattr(elem, "ndim") and hasattr(elem, "tolist"):
            e_list = elem.tolist()
        elif isinstance(elem, Sequence) and not isinstance(elem, (str, bytes)):
            e_list = list(elem)
        else:
            raise ValueError(f"{name}[{idx}] wajib berpasangan 2 elemen, diterima: {type(elem).__name__}")
        if len(e_list) != 2:
            raise ValueError(f"{name}[{idx}] wajib tepat 2 elemen, diterima: {len(e_list)}")
        out_seq.append((_as_int_coord(e_list[0], f"{name}[{idx}][0]"), _as_int_coord(e_list[1], f"{name}[{idx}][1]")))
    return out_seq


def _normalize_crop_geometry(
    b_sz: int,
    h: int,
    w: int,
    crop_origin_yx: Optional[Any],
    full_frame_hw: Optional[Any],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Validasi fail-closed `crop_origin_yx` dan `full_frame_hw` untuk batch `(B, H, W)`:
      - Keduanya `None`: inferensi frame penuh -> origin `(0, 0)`, full `(H, W)`.
      - Origin negatif, `y0 + H > full_h`, `x0 + W > full_w`, atau panjang batch != B -> `ValueError`.
    """
    if crop_origin_yx is None and full_frame_hw is None:
        return [(0, 0) for _ in range(b_sz)], [(int(h), int(w)) for _ in range(b_sz)]

    if crop_origin_yx is None:
        origins = [(0, 0) for _ in range(b_sz)]
        full_hws = _parse_pair_or_batch_pairs(full_frame_hw, b_sz, "full_frame_hw")
    elif full_frame_hw is None:
        origins = _parse_pair_or_batch_pairs(crop_origin_yx, b_sz, "crop_origin_yx")
        if any(o != (0, 0) for o in origins):
            raise ValueError("full_frame_hw wajib disediakan bila crop_origin_yx bukan (0, 0).")
        full_hws = [(int(h), int(w)) for _ in range(b_sz)]
    else:
        origins = _parse_pair_or_batch_pairs(crop_origin_yx, b_sz, "crop_origin_yx")
        full_hws = _parse_pair_or_batch_pairs(full_frame_hw, b_sz, "full_frame_hw")

    for idx, ((y0, x0), (fh, fw)) in enumerate(zip(origins, full_hws)):
        if y0 < 0 or x0 < 0:
            raise ValueError(f"crop_origin_yx[{idx}]={(y0, x0)} tidak boleh negatif.")
        if fh <= 0 or fw <= 0:
            raise ValueError(f"full_frame_hw[{idx}]={(fh, fw)} wajib > 0.")
        if y0 + int(h) > fh or x0 + int(w) > fw:
            raise ValueError(
                f"Crop [{idx}] origin={(y0, x0)} + size={(int(h), int(w))} "
                f"melewati batas full_frame_hw={(fh, fw)}."
            )
    return origins, full_hws


def _warp_inbounds_validity_b2hw(
    flow_b4hw: Any,
    *,
    origins_yx: Optional[Sequence[Tuple[int, int]]] = None,
    full_hws: Optional[Sequence[Tuple[int, int]]] = None,
) -> Any:
    """
    Hitung 2 peta validitas in-bounds koordinat warp `(B, 2, H, W)` float32 terhadap
    koordinat frame penuh `[0, full_w - 1]` x `[0, full_h - 1]`:
      - kanal 0 untuk `flow[:, 0:2]` (`f0`)
      - kanal 1 untuk `flow[:, 2:4]` (`f1`)
    """
    import torch

    f = flow_b4hw.float()
    b_sz, _, h, w = f.shape
    if origins_yx is None:
        origins_yx = [(0, 0) for _ in range(b_sz)]
    if full_hws is None:
        full_hws = [(int(h), int(w)) for _ in range(b_sz)]

    y0_t = torch.tensor([float(o[0]) for o in origins_yx], dtype=torch.float32, device=f.device).view(b_sz, 1, 1, 1)
    x0_t = torch.tensor([float(o[1]) for o in origins_yx], dtype=torch.float32, device=f.device).view(b_sz, 1, 1, 1)
    max_y_t = torch.tensor(
        [float(max(int(hw[0]) - 1, 0)) for hw in full_hws], dtype=torch.float32, device=f.device
    ).view(b_sz, 1, 1, 1)
    max_x_t = torch.tensor(
        [float(max(int(hw[1]) - 1, 0)) for hw in full_hws], dtype=torch.float32, device=f.device
    ).view(b_sz, 1, 1, 1)

    ys = torch.arange(h, dtype=torch.float32, device=f.device).view(1, 1, h, 1) + y0_t
    xs = torch.arange(w, dtype=torch.float32, device=f.device).view(1, 1, 1, w) + x0_t

    x0 = xs + f[:, 0:1]
    y0 = ys + f[:, 1:2]
    v0 = ((x0 >= 0.0) & (x0 <= max_x_t) & (y0 >= 0.0) & (y0 <= max_y_t)).to(torch.float32)

    x1 = xs + f[:, 2:3]
    y1 = ys + f[:, 3:4]
    v1 = ((x1 >= 0.0) & (x1 <= max_x_t) & (y1 >= 0.0) & (y1 <= max_y_t)).to(torch.float32)
    return torch.cat([v0, v1], dim=1)


# ----------------------------------------------------------------------------- 2. Pembangun Fitur 0-GT (55 Kanal)

def build_zero_gt_selector_features(
    inputs: Mapping[str, Any],
    *,
    pool_name: str,
    timestep: float = 0.5,
    device: Optional[Any] = None,
    crop_origin_yx: Optional[Any] = None,
    full_frame_hw: Optional[Any] = None,
) -> Tuple[Any, Any, Any]:
    """
    Bangun tensor fitur 0-GT `(B, 55, H, W)`, `base_s10 (B, 3, H, W)`, dan
    `sources_4 (B, 4, 3, H, W)` (`[w0_s10, w1_s10, w0_b, w1_b]`) dalam `float32`.
    Memanggil `assert_no_gt_leakage_in_inputs(inputs)` di baris pertama.
    Jika `crop_origin_yx` & `full_frame_hw` diberikan, peta validitas warp memakai
    koordinat frame penuh `(x0 + xs + dx, y0 + ys + dy)` terhadap `[0, full_w - 1]` x `[0, full_h - 1]`.
    """
    assert_no_gt_leakage_in_inputs(inputs)
    pool_norm = _validate_pool_name(pool_name)

    import torch

    dev = torch.device(device) if device is not None else torch.device("cpu")
    if pool_norm == "C3":
        b_keys = ("w0_c4b", "w1_c4b", "mask_c4b", "flow_c4b")
    else:
        b_keys = ("w0_flip", "w1_flip", "mask_flip", "flow_flip")

    req_keys = (
        "img_a",
        "img_c",
        "base_s10",
        "w0_s10",
        "w1_s10",
        "mask_s10",
        "flow_s10",
        *b_keys,
    )
    missing = [k for k in req_keys if k not in inputs]
    if missing:
        raise ValueError(f"inputs kekurangan kunci wajib untuk pool {pool_norm}: {missing}")

    img_a = _to_bchw_rgb(inputs["img_a"], "img_a", device=dev)
    img_c = _to_bchw_rgb(inputs["img_c"], "img_c", device=dev)
    base_s10 = _to_bchw_rgb(inputs["base_s10"], "base_s10", device=dev)
    w0_s10 = _to_bchw_rgb(inputs["w0_s10"], "w0_s10", device=dev)
    w1_s10 = _to_bchw_rgb(inputs["w1_s10"], "w1_s10", device=dev)
    w0_b = _to_bchw_rgb(inputs[b_keys[0]], b_keys[0], device=dev)
    w1_b = _to_bchw_rgb(inputs[b_keys[1]], b_keys[1], device=dev)

    mask_s10 = _to_b1hw_scalar(inputs["mask_s10"], "mask_s10", device=dev)
    mask_b = _to_b1hw_scalar(inputs[b_keys[2]], b_keys[2], device=dev)

    flow_s10 = _to_b4hw_flow(inputs["flow_s10"], "flow_s10", device=dev)
    flow_b = _to_b4hw_flow(inputs[b_keys[3]], b_keys[3], device=dev)

    b_sz, _, h, w = base_s10.shape
    for nm, tens in (
        ("img_a", img_a),
        ("img_c", img_c),
        ("w0_s10", w0_s10),
        ("w1_s10", w1_s10),
        (b_keys[0], w0_b),
        (b_keys[1], w1_b),
        ("mask_s10", mask_s10),
        (b_keys[2], mask_b),
        ("flow_s10", flow_s10),
        (b_keys[3], flow_b),
    ):
        if (int(tens.shape[0]), int(tens.shape[2]), int(tens.shape[3])) != (int(b_sz), int(h), int(w)):
            raise ValueError(
                f"Dimensi (B,H,W) {nm}={(int(tens.shape[0]), int(tens.shape[2]), int(tens.shape[3]))} "
                f"tidak cocok dengan base_s10={(int(b_sz), int(h), int(w))}."
            )

    # 1) 7 RGB = 21 ch
    # 2) 2 mask = 2 ch
    # 3) 4 photometric abs diff = 12 ch
    diff_s10 = (w0_s10 - w1_s10).abs()
    diff_b = (w0_b - w1_b).abs()
    diff_base_w0b = (base_s10 - w0_b).abs()
    diff_base_w1b = (base_s10 - w1_b).abs()

    # 4) Flow features = 16 ch (4 + 4 + 4 + 2 + 2)
    origins_yx, full_hws = _normalize_crop_geometry(
        int(b_sz), int(h), int(w), crop_origin_yx, full_frame_hw
    )
    f_s10_log = _signed_log_flow(flow_s10)
    f_b_log = _signed_log_flow(flow_b)
    f_diff_log = _signed_log_flow(flow_b - flow_s10)
    v_s10 = _warp_inbounds_validity_b2hw(flow_s10, origins_yx=origins_yx, full_hws=full_hws)
    v_b = _warp_inbounds_validity_b2hw(flow_b, origins_yx=origins_yx, full_hws=full_hws)

    # 5) Sobel edge magnitude = 3 ch (float32, eps=1e-4)
    e_base = _sobel_mag_bchw(base_s10, eps=1e-4)
    e_a = _sobel_mag_bchw(img_a, eps=1e-4)
    e_c = _sobel_mag_bchw(img_c, eps=1e-4)

    # 6) Timestep konstan = 1 ch
    t_ch = torch.full((b_sz, 1, h, w), float(timestep), dtype=torch.float32, device=dev)

    features = torch.cat(
        [
            img_a,
            img_c,
            base_s10,
            w0_s10,
            w1_s10,
            w0_b,
            w1_b,
            mask_s10,
            mask_b,
            diff_s10,
            diff_b,
            diff_base_w0b,
            diff_base_w1b,
            f_s10_log,
            f_b_log,
            f_diff_log,
            v_s10,
            v_b,
            e_base,
            e_a,
            e_c,
            t_ch,
        ],
        dim=1,
    )
    if int(features.shape[1]) != SELECTOR_IN_CHANNELS:
        raise RuntimeError(
            f"Jumlah kanal fitur internal tidak sesuai kontrak: {int(features.shape[1])} != {SELECTOR_IN_CHANNELS}"
        )

    sources_b43hw = torch.stack([w0_s10, w1_s10, w0_b, w1_b], dim=1)
    return features, base_s10, sources_b43hw


# ----------------------------------------------------------------------------- 3. Model MHSSSelector Dual-Res (<500K)

def count_selector_parameters(model: Any) -> int:
    """Hitung total parameter model selector."""
    return int(sum(int(p.numel()) for p in model.parameters()))


def build_mhss_selector(
    *,
    in_channels: int = SELECTOR_IN_CHANNELS,
    full_ch: int = 24,
    half_ch: int = 48,
    bias_g: float = BIAS_G_PRIMARY,
    res_scale: float = RES_BLOCK_SCALE,
) -> Any:
    """
    Bangun `MHSSSelector` (`nn.Module`) dual-resolusi tanpa `feat` `block4` (WF #29 Rev 4 — Arm 2):
      - Jalur full-res (`full_ch=24`, 3 blok conv NoNorm + LeakyReLU, Kaiming init) menjaga garis 1-2 px.
      - Jalur half-res (stride-2 -> `half_ch=48`, 4 residual dilated conv dilasi `(1,2,4,8)` dengan
        `x + res_scale * h`, `res_scale=0.1` -> RF >= 65 px).
      - Fusi (`full_ch + half_ch -> 32 -> source_head(4) + gate_head(1)`).
      - Inisialisasi output weight=0, `source_head.bias=0`, `gate_head.bias=bias_g`.
      - Total parameter wajib `< MAX_SELECTOR_PARAMS` (`500_000`; default tepat `242_581`).
    """
    in_ch = int(in_channels)
    f_ch = int(full_ch)
    h_ch = int(half_ch)
    if in_ch <= 0 or f_ch <= 0 or h_ch <= 0:
        raise ValueError(f"Kanal wajib > 0: in_channels={in_ch}, full_ch={f_ch}, half_ch={h_ch}")
    if isinstance(bias_g, bool) or (not math.isfinite(float(bias_g))):
        raise ValueError(f"bias_g wajib finite, diterima: {bias_g}")
    if isinstance(res_scale, bool) or (not math.isfinite(float(res_scale))) or float(res_scale) <= 0.0:
        raise ValueError(f"res_scale wajib finite > 0.0, diterima: {res_scale}")
    res_scale_f = float(res_scale)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _ConvActNoNorm(nn.Module):
        def __init__(self, c_in: int, c_out: int, stride: int = 1, dilation: int = 1) -> None:
            super().__init__()
            self.conv = nn.Conv2d(
                c_in,
                c_out,
                kernel_size=3,
                stride=stride,
                padding=dilation,
                dilation=dilation,
                bias=True,
            )
            nn.init.kaiming_normal_(self.conv.weight, a=0.1, mode="fan_in", nonlinearity="leaky_relu")
            nn.init.zeros_(self.conv.bias)
            self.act = nn.LeakyReLU(0.1, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.conv(x))

    class _ResDilatedBlock(nn.Module):
        def __init__(self, ch: int, dilation: int, block_res_scale: float) -> None:
            super().__init__()
            self.res_scale = float(block_res_scale)
            self.conv1 = nn.Conv2d(
                ch, ch, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=True
            )
            self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, dilation=1, bias=True)
            nn.init.kaiming_normal_(self.conv1.weight, a=0.1, mode="fan_in", nonlinearity="leaky_relu")
            nn.init.zeros_(self.conv1.bias)
            nn.init.kaiming_normal_(self.conv2.weight, a=0.1, mode="fan_in", nonlinearity="leaky_relu")
            nn.init.zeros_(self.conv2.bias)
            self.act = nn.LeakyReLU(0.1, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h_feat = self.act(self.conv1(x))
            h_feat = self.conv2(h_feat)
            return self.act(x + self.res_scale * h_feat)

    class MHSSSelector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_channels = in_ch
            self.full_ch = f_ch
            self.half_ch = h_ch
            self.init_bias_g = float(bias_g)
            self.arch_version = SELECTOR_ARCH_VERSION
            self.norm_type = SELECTOR_NORM_TYPE
            self.res_scale = res_scale_f

            # Jalur full-res (3 blok conv NoNorm + LeakyReLU)
            self.full_branch = nn.Sequential(
                _ConvActNoNorm(in_ch, f_ch, stride=1, dilation=1),
                _ConvActNoNorm(f_ch, f_ch, stride=1, dilation=1),
                _ConvActNoNorm(f_ch, f_ch, stride=1, dilation=1),
            )

            # Jalur half-res (stride-2 + 4 residual dilated conv dilasi 1,2,4,8 -> RF efektif 79 px >= 65 px)
            self.half_down = _ConvActNoNorm(in_ch, h_ch, stride=2, dilation=1)
            self.half_blocks = nn.Sequential(
                _ResDilatedBlock(h_ch, dilation=1, block_res_scale=res_scale_f),
                _ResDilatedBlock(h_ch, dilation=2, block_res_scale=res_scale_f),
                _ResDilatedBlock(h_ch, dilation=4, block_res_scale=res_scale_f),
                _ResDilatedBlock(h_ch, dilation=8, block_res_scale=res_scale_f),
            )

            # Fusi full + half -> 32 -> 4 source logits + 1 gate logit
            fuse_ch = 32
            self.fuse = nn.Sequential(
                _ConvActNoNorm(f_ch + h_ch, fuse_ch, stride=1, dilation=1),
                _ConvActNoNorm(fuse_ch, fuse_ch, stride=1, dilation=1),
            )
            self.source_head = nn.Conv2d(fuse_ch, 4, kernel_size=1, stride=1, padding=0, bias=True)
            self.gate_head = nn.Conv2d(fuse_ch, 1, kernel_size=1, stride=1, padding=0, bias=True)

            # Inisialisasi wajib aman
            nn.init.zeros_(self.source_head.weight)
            nn.init.zeros_(self.source_head.bias)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.constant_(self.gate_head.bias, float(bias_g))

        def set_gate_trainable(self, trainable: bool) -> None:
            flag = bool(trainable)
            for param in self.gate_head.parameters():
                param.requires_grad = flag

        def forward(
            self,
            features: torch.Tensor,
            base_s10: torch.Tensor,
            sources_4: torch.Tensor,
            *,
            tau: float = 0.0,
        ) -> Dict[str, torch.Tensor]:
            tau_f = float(tau)
            if (not math.isfinite(tau_f)) or tau_f < 0.0 or tau_f >= 1.0:
                raise ValueError(f"tau wajib finite dalam [0.0, 1.0), diterima: {tau}")
            if self.training and tau_f > 0.0:
                raise ValueError(
                    f"Dead-zone tau={tau_f} dilarang saat training (self.training=True); "
                    "kalibrasikan tau hanya saat eval/inferensi."
                )

            if features.ndim != 4 or int(features.shape[1]) != self.in_channels:
                raise ValueError(
                    f"features wajib berbentuk (B, {self.in_channels}, H, W), diterima: {tuple(features.shape)}"
                )
            b_sz, _, h, w = features.shape
            if base_s10.shape != (b_sz, 3, h, w):
                raise ValueError(
                    f"base_s10 wajib berbentuk {(b_sz, 3, h, w)}, diterima: {tuple(base_s10.shape)}"
                )
            if sources_4.shape != (b_sz, 4, 3, h, w):
                raise ValueError(
                    f"sources_4 wajib berbentuk {(b_sz, 4, 3, h, w)}, diterima: {tuple(sources_4.shape)}"
                )

            feat_full = self.full_branch(features)
            feat_half = self.half_blocks(self.half_down(features))
            feat_half_up = F.interpolate(feat_half, size=(h, w), mode="bilinear", align_corners=False)
            fused = self.fuse(torch.cat([feat_full, feat_half_up], dim=1))

            source_logits = self.source_head(fused)
            gate_logit = self.gate_head(fused)

            # Hitung kombinasi konveks & gerbang dalam float32 agar presisi aman di AMP FP16
            p = F.softmax(source_logits.float(), dim=1)
            g_raw = torch.sigmoid(gate_logit.float())
            if (not self.training) and tau_f > 0.0:
                g_eff = ((g_raw - tau_f) / (1.0 - tau_f)).clamp(0.0, 1.0)
            else:
                g_eff = g_raw

            base_f = base_s10.float()
            src_f = sources_4.float()
            mixed = (p.unsqueeze(2) * src_f).sum(dim=1)
            pred = (base_f + g_eff * (mixed - base_f)).clamp(0.0, 1.0)

            return {
                "pred": pred,
                "source_logits": source_logits,
                "gate_logit": gate_logit,
                "p": p,
                "g_raw": g_raw,
                "g_eff": g_eff,
            }

    model = MHSSSelector()
    n_params = count_selector_parameters(model)
    if n_params >= MAX_SELECTOR_PARAMS:
        raise ValueError(
            f"Jumlah parameter MHSSSelector={n_params} melampaui batas keras < {MAX_SELECTOR_PARAMS}."
        )
    return model


# ----------------------------------------------------------------------------- 4. Fungsi Loss Tahap B

def _crop_center(t: Any, margin_px: int) -> Any:
    if margin_px <= 0:
        return t
    h = int(t.shape[-2])
    w = int(t.shape[-1])
    return t[..., margin_px : h - margin_px, margin_px : w - margin_px]


def _normalize_lpips_pred_bhw(lpips_out: Any, expected_bhw: Tuple[int, int, int]) -> Any:
    t = lpips_out.float()
    if t.ndim == 4 and int(t.shape[1]) == 1:
        t = t[:, 0]
    elif t.ndim == 4 and int(t.shape[3]) == 1:
        t = t[:, :, :, 0]
    if tuple(int(d) for d in t.shape) != expected_bhw:
        raise ValueError(
            f"lpips_spatial_tensor_fn wajib mengembalikan shape {expected_bhw} (atau B,1,H,W), "
            f"diterima: {tuple(t.shape)}"
        )
    return t


def _multiscale_sobel_edge_l1(pred_bchw: Any, gt_bchw: Any, *, eps: float = 1e-4) -> Any:
    import torch.nn.functional as F

    p = pred_bchw.float()
    g = gt_bchw.float()
    loss_s1 = (_sobel_mag_bchw(p, eps=eps) - _sobel_mag_bchw(g, eps=eps)).abs().mean()
    if int(p.shape[-2]) >= 4 and int(p.shape[-1]) >= 4:
        p_half = F.avg_pool2d(p, kernel_size=2, stride=2)
        g_half = F.avg_pool2d(g, kernel_size=2, stride=2)
        loss_s2 = (_sobel_mag_bchw(p_half, eps=eps) - _sobel_mag_bchw(g_half, eps=eps)).abs().mean()
        return 0.5 * (loss_s1 + loss_s2)
    return loss_s1


def compute_stage_b_losses(
    out_dict: Mapping[str, Any],
    base_s10: Any,
    supervision: Mapping[str, Any],
    *,
    pool_name: str,
    lpips_spatial_tensor_fn: Callable[[Any, Any], Any],
    lambda_clean: float = 1.0,
    warmup_p_only: bool = False,
    margin_px: int = DEFAULT_LOSS_MARGIN_PX,
    temp_t: float = SELECTOR_TEMP_T,
    lambda_sparse: float = LAMBDA_SPARSE_CLEAN,
    aux_gate_bce_w_pos: float = AUX_GATE_BCE_W_POS,
    aux_gate_bce_w_neg: float = AUX_GATE_BCE_W_NEG,
) -> Dict[str, Any]:
    """
    Hitung loss Tahap B pada kotak pusat `[margin_px:H-margin_px, margin_px:W-margin_px]`:
      - Konversi boolean aman anti-bug `~uint8`: `damaged_bool = (damaged_mask_u8 > 0)`,
        `clean_bool = (damaged_mask_u8 == 0)`.
      - `L_selector` pada `selector_valid_{pool}_u8 > 0` dengan pengaman batch kosong
        (`source_logits.float().sum() * 0.0` saat `n_sel_px == 0` agar `.backward()` sukses).
      - `L_gate_aux` (WF #29 Rev 4): BCE-with-logits FP32 (`autocast=False`) langsung pada
        `gate_logit` pada Fase 2 saja (`sel_valid -> 1`, `clean -> 0`, `damaged_other` diabaikan;
        berlaku untuk `C3` & `C5`, aman pada mask kosong & terhubung ke graf autograd).
      - Fail-closed `ValueError` jika `gate_logit` hilang atau tensor/loss non-finite (`NaN`/`Inf`).
    """
    import torch
    import torch.nn.functional as F

    pool_norm = _validate_pool_name(pool_name)
    m = int(margin_px)
    if m < 0:
        raise ValueError(f"margin_px wajib >= 0, diterima: {margin_px}")
    if (not math.isfinite(float(temp_t))) or float(temp_t) <= 0.0:
        raise ValueError(f"temp_t wajib > 0 dan finite, diterima: {temp_t}")
    if (not math.isfinite(float(lambda_clean))) or float(lambda_clean) < 0.0:
        raise ValueError(f"lambda_clean wajib >= 0 dan finite, diterima: {lambda_clean}")
    if (not math.isfinite(float(lambda_sparse))) or float(lambda_sparse) < 0.0:
        raise ValueError(f"lambda_sparse wajib >= 0 dan finite, diterima: {lambda_sparse}")
    if (
        isinstance(aux_gate_bce_w_pos, bool)
        or (not math.isfinite(float(aux_gate_bce_w_pos)))
        or float(aux_gate_bce_w_pos) < 0.0
    ):
        raise ValueError(f"aux_gate_bce_w_pos wajib finite >= 0.0, diterima: {aux_gate_bce_w_pos}")
    if (
        isinstance(aux_gate_bce_w_neg, bool)
        or (not math.isfinite(float(aux_gate_bce_w_neg)))
        or float(aux_gate_bce_w_neg) < 0.0
    ):
        raise ValueError(f"aux_gate_bce_w_neg wajib finite >= 0.0, diterima: {aux_gate_bce_w_neg}")
    if ("gate_logit" not in out_dict) or (out_dict["gate_logit"] is None):
        raise ValueError("out_dict wajib memuat kunci 'gate_logit' pada compute_stage_b_losses.")

    pred = out_dict["pred"].float()
    source_logits = out_dict["source_logits"].float()
    g_raw = out_dict["g_raw"].float()
    gate_logit = out_dict["gate_logit"].float()
    dev = pred.device
    base_t = _to_bchw_rgb(base_s10, "base_s10", device=dev)

    b_sz, _, full_h, full_w = pred.shape
    if m > 0 and (full_h <= 2 * m or full_w <= 2 * m):
        raise ValueError(
            f"Dimensi citra ({full_h}, {full_w}) terlalu kecil untuk margin_px={m} (wajib > {2 * m})."
        )
    if tuple(int(d) for d in gate_logit.shape) != (int(b_sz), 1, int(full_h), int(full_w)):
        raise ValueError(
            f"gate_logit wajib berbentuk {(int(b_sz), 1, int(full_h), int(full_w))}, "
            f"diterima: {tuple(int(d) for d in gate_logit.shape)}"
        )

    sel_key = f"selector_valid_{pool_norm.lower()}_u8"
    if pool_norm == "C3":
        cand_lp_keys = ("lpips_w0_s10", "lpips_w1_s10", "lpips_w0_c4b", "lpips_w1_c4b")
    else:
        cand_lp_keys = ("lpips_w0_s10", "lpips_w1_s10", "lpips_w0_flip", "lpips_w1_flip")

    req_sup = ("gt", "lpips_base", "damaged_mask_u8", sel_key, *cand_lp_keys)
    missing = [k for k in req_sup if k not in supervision]
    if missing:
        raise ValueError(f"supervision kekurangan kunci wajib untuk pool {pool_norm}: {missing}")

    gt_t = _to_bchw_rgb(supervision["gt"], "gt", device=dev)
    lpips_base_t = _to_b1hw_scalar(supervision["lpips_base"], "lpips_base", device=dev)[:, 0]
    damaged_u8 = _to_bhw_mask_u8(supervision["damaged_mask_u8"], "damaged_mask_u8", device=dev)
    sel_valid_u8 = _to_bhw_mask_u8(supervision[sel_key], sel_key, device=dev)
    cand_lp_list = [_to_b1hw_scalar(supervision[k], k, device=dev)[:, 0] for k in cand_lp_keys]
    cand_lp_t = torch.stack(cand_lp_list, dim=1)  # (B, 4, H, W)

    # Potong pusat [m:H-m, m:W-m]
    pred_c = _crop_center(pred, m)
    base_c = _crop_center(base_t, m)
    gt_c = _crop_center(gt_t, m)
    source_logits_c = _crop_center(source_logits, m)
    g_raw_c = _crop_center(g_raw, m)
    gate_logit_c = _crop_center(gate_logit, m)[:, 0]  # (B, ch, cw)
    lpips_base_c = _crop_center(lpips_base_t, m)
    damaged_u8_c = _crop_center(damaged_u8, m)
    sel_valid_u8_c = _crop_center(sel_valid_u8, m)
    cand_lp_c = _crop_center(cand_lp_t, m)

    # Fail-closed cek finiteness seluruh tensor masukan penuh (konteks 448^2) & supervisi pusat
    for nm_t, tens_t in (
        ("pred", pred),
        ("base_s10", base_t),
        ("gt", gt_t),
        ("source_logits", source_logits_c),
        ("g_raw", g_raw_c),
        ("gate_logit", gate_logit_c),
        ("lpips_base", lpips_base_c),
        ("cand_lpips", cand_lp_c),
    ):
        if not bool(torch.isfinite(tens_t).all().item()):
            raise ValueError(f"Tensor {nm_t} mengandung NaN/Inf pada compute_stage_b_losses.")

    # Konversi boolean eksplisit anti-bug `~uint8`
    damaged_bool = damaged_u8_c > 0
    clean_bool = damaged_u8_c == 0
    sel_valid_bool = sel_valid_u8_c > 0
    _ = damaged_bool  # eksplisit terjaga konsistensinya dengan clean_bool

    n_sel_px = int(sel_valid_bool.sum().item())
    n_clean_px = int(clean_bool.sum().item())

    # L_selector dengan pengaman batch kosong terhubung ke graf autograd
    q_target = F.softmax(-cand_lp_c.float() / float(temp_t), dim=1).detach()
    ce_map = -(q_target * F.log_softmax(source_logits_c.float(), dim=1)).sum(dim=1)
    if n_sel_px == 0:
        loss_selector = source_logits_c.float().sum() * 0.0
    else:
        loss_selector = ce_map[sel_valid_bool].mean()

    if bool(warmup_p_only):
        zero_diag = torch.tensor(0.0, dtype=torch.float32, device=dev)
        total_loss = loss_selector
        if not bool(torch.isfinite(total_loss).item()):
            raise ValueError("total_loss (warmup_p_only) non-finite (NaN/Inf).")
        return {
            "total_loss": total_loss,
            "loss_charb": zero_diag,
            "loss_lpips": zero_diag,
            "loss_edge": zero_diag,
            "loss_selector": loss_selector,
            "loss_clean": zero_diag,
            "loss_sparse": zero_diag,
            "loss_gate_aux": zero_diag,
            "loss_gate_aux_pos": zero_diag,
            "loss_gate_aux_neg": zero_diag,
            "n_selector_supervised_px": n_sel_px,
            "n_clean_px": n_clean_px,
        }

    # Mode pelatihan utama (p + g):
    # Hitung LPIPS spasial pred & base (torch.no_grad) pada crop utuh (mis. 448^2) terlebih dulu
    # agar margin 32 px menjadi konteks VGG identik, lalu potong keduanya ke kotak pusat [m:H-m, m:W-m].
    loss_charb = torch.sqrt((pred_c - gt_c).pow(2) + 1e-6).mean()
    lpips_pred_full = _normalize_lpips_pred_bhw(
        lpips_spatial_tensor_fn(pred, gt_t), (int(b_sz), int(full_h), int(full_w))
    )
    with torch.no_grad():
        lpips_base_full = _normalize_lpips_pred_bhw(
            lpips_spatial_tensor_fn(base_t, gt_t), (int(b_sz), int(full_h), int(full_w))
        )
    lpips_pred_map = _crop_center(lpips_pred_full, m)
    lpips_base_ref = _crop_center(lpips_base_full, m)
    loss_lpips = lpips_pred_map.mean()
    loss_edge = _multiscale_sobel_edge_l1(pred_c, gt_c, eps=1e-4)

    if n_clean_px == 0:
        loss_clean = pred_c.sum() * 0.0
        loss_sparse = g_raw_c.sum() * 0.0
    else:
        lpips_worse = torch.relu(lpips_pred_map - lpips_base_ref)[clean_bool].mean()
        rgb_shift = (pred_c - base_c).abs().mean(dim=1)[clean_bool].mean()
        loss_clean = lpips_worse + 0.5 * rgb_shift
        loss_sparse = g_raw_c[:, 0][clean_bool].mean()

    # L_gate_aux (FP32 murni di dalam autocast=False; sel_valid -> 1, clean -> 0, damaged_other diabaikan)
    dev_type = "cuda" if dev.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        gl_fp32 = gate_logit_c.float()
        if n_sel_px > 0:
            pos_logits = gl_fp32[sel_valid_bool]
            loss_gate_aux_pos = F.binary_cross_entropy_with_logits(
                pos_logits, torch.ones_like(pos_logits)
            )
        else:
            loss_gate_aux_pos = gl_fp32.sum() * 0.0
        if n_clean_px > 0:
            neg_logits = gl_fp32[clean_bool]
            loss_gate_aux_neg = F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits)
            )
        else:
            loss_gate_aux_neg = gl_fp32.sum() * 0.0
        loss_gate_aux = (
            float(aux_gate_bce_w_pos) * loss_gate_aux_pos
            + float(aux_gate_bce_w_neg) * loss_gate_aux_neg
        )

    total_loss = (
        loss_charb
        + 0.10 * loss_lpips
        + 0.20 * loss_edge
        + 0.10 * loss_selector
        + float(lambda_clean) * loss_clean
        + float(lambda_sparse) * loss_sparse
        + loss_gate_aux
    )

    for nm_l, val_l in (
        ("loss_charb", loss_charb),
        ("loss_lpips", loss_lpips),
        ("loss_edge", loss_edge),
        ("loss_selector", loss_selector),
        ("loss_clean", loss_clean),
        ("loss_sparse", loss_sparse),
        ("loss_gate_aux_pos", loss_gate_aux_pos),
        ("loss_gate_aux_neg", loss_gate_aux_neg),
        ("loss_gate_aux", loss_gate_aux),
        ("total_loss", total_loss),
    ):
        if not bool(torch.isfinite(val_l).item()):
            raise ValueError(f"{nm_l} non-finite (NaN/Inf) pada compute_stage_b_losses.")

    return {
        "total_loss": total_loss,
        "loss_charb": loss_charb,
        "loss_lpips": loss_lpips,
        "loss_edge": loss_edge,
        "loss_selector": loss_selector,
        "loss_clean": loss_clean,
        "loss_sparse": loss_sparse,
        "loss_gate_aux": loss_gate_aux,
        "loss_gate_aux_pos": loss_gate_aux_pos,
        "loss_gate_aux_neg": loss_gate_aux_neg,
        "n_selector_supervised_px": n_sel_px,
        "n_clean_px": n_clean_px,
    }


# ----------------------------------------------------------------------------- 5. LPIPS Spasial Diferensiabel

def build_differentiable_lpips_spatial_fn(
    device: str = "cpu",
    *,
    dry_run_mock: bool = False,
) -> Callable[[Any, Any], Any]:
    """
    Kembalikan fungsi spasial LPIPS diferensiabel `(B,3,H,W) x (B,3,H,W) -> (B,1,H,W)`:
      - `dry_run_mock=False`: VGG spatial LPIPS beku (`requires_grad=False`, `eval()`),
        input `[0,1] -> [-1,1]` dalam `float32` sehingga gradien mengalir ke `pred`.
      - `dry_run_mock=True`: proksi spasial diferensiabel ringan berbasis `avg_pool2d`
        + gradien Sobel `float32` untuk uji CPU cepat.
    """
    import torch
    import torch.nn.functional as F

    dev = torch.device(device)

    if bool(dry_run_mock):
        def _mock_lpips_spatial(pred_bchw: torch.Tensor, gt_bchw: torch.Tensor) -> torch.Tensor:
            p = pred_bchw.float()
            g = gt_bchw.float()
            diff_sq = (p - g).pow(2).mean(dim=1, keepdim=True)
            ms_rgb = F.avg_pool2d(diff_sq, kernel_size=5, stride=1, padding=2)
            edge_diff = (_sobel_mag_bchw(p, eps=1e-4) - _sobel_mag_bchw(g, eps=1e-4)).abs()
            ms_edge = F.avg_pool2d(edge_diff, kernel_size=5, stride=1, padding=2)
            return 1.25 * ms_rgb + 0.85 * ms_edge

        return _mock_lpips_spatial

    try:
        import lpips  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError(f"Paket 'lpips' tidak tersedia untuk mode non-mock: {exc}") from exc

    lpips_net = lpips.LPIPS(net="vgg", spatial=True).to(dev)
    lpips_net.eval()
    for param in lpips_net.parameters():
        param.requires_grad = False

    def _vgg_lpips_spatial(pred_bchw: torch.Tensor, gt_bchw: torch.Tensor) -> torch.Tensor:
        # Matikan autocast lokal agar komputasi VGG LPIPS selalu stabil dalam float32
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            p_m11 = pred_bchw.float().clamp(0.0, 1.0) * 2.0 - 1.0
            g_m11 = gt_bchw.float().clamp(0.0, 1.0) * 2.0 - 1.0
            out = lpips_net(p_m11, g_m11)
            return out.float()

    return _vgg_lpips_spatial


# ----------------------------------------------------------------------------- 6. Uji Kewarasan Overfit <=16 Crop

def _infer_rgb_hw(val: Any) -> Tuple[int, int]:
    shape = tuple(int(d) for d in np.asarray(val).shape) if not hasattr(val, "shape") else tuple(int(d) for d in val.shape)
    if len(shape) == 3:
        if shape[2] == 3:
            return shape[0], shape[1]
        if shape[0] == 3:
            return shape[1], shape[2]
    elif len(shape) == 4:
        if shape[1] == 3:
            return shape[2], shape[3]
        if shape[3] == 3:
            return shape[1], shape[2]
    raise ValueError(f"Tidak dapat menentukan (H, W) dari tensor RGB berbentuk {shape}.")


def _center_crop_array(val: Any, sample_h: int, sample_w: int, off_y: int, off_x: int, cs: int) -> Any:
    if off_y == 0 and off_x == 0 and cs == sample_h and cs == sample_w:
        return val
    if not hasattr(val, "ndim"):
        return val
    nd = int(val.ndim)
    sh = tuple(int(d) for d in val.shape)
    if nd == 2 and sh == (sample_h, sample_w):
        return val[off_y : off_y + cs, off_x : off_x + cs]
    if nd == 3:
        if sh[0] == sample_h and sh[1] == sample_w:
            return val[off_y : off_y + cs, off_x : off_x + cs, :]
        if sh[1] == sample_h and sh[2] == sample_w:
            return val[:, off_y : off_y + cs, off_x : off_x + cs]
    if nd == 4:
        if sh[1] == sample_h and sh[2] == sample_w:
            return val[:, off_y : off_y + cs, off_x : off_x + cs, :]
        if sh[2] == sample_h and sh[3] == sample_w:
            return val[:, :, off_y : off_y + cs, off_x : off_x + cs]
    raise ValueError(
        f"Bentuk tensor {sh} tidak cocok dengan dimensi sampel ({sample_h}, {sample_w}) saat center-crop ke {cs}."
    )


def _atomic_save_payload(payload: Mapping[str, Any], save_path: Path) -> str:
    import torch

    dest = Path(save_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dest.parent),
            prefix=dest.name + ".",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        torch.save(dict(payload), str(tmp_path))
        os.replace(str(tmp_path), str(dest))
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return str(dest)


def _build_amp_grad_scaler(amp_enabled: bool) -> Any:
    """Bangun `GradScaler` CUDA hanya saat AMP aktif (terpisah agar dapat diuji di CPU)."""
    if not bool(amp_enabled):
        return None
    import torch

    return torch.amp.GradScaler("cuda", enabled=True)


def run_overfit_16_crops_sanity(
    cache_items: Sequence[Mapping[str, Any]],
    *,
    pool_name: str = "C3",
    device: str = "cpu",
    dry_run_mock: bool = False,
    bias_g: float = BIAS_G_PRIMARY,
    lambda_clean: float = 1.0,
    margin_px: int = DEFAULT_LOSS_MARGIN_PX,
    n_warmup_steps: Optional[int] = None,
    n_main_steps: Optional[int] = None,
    min_recovery_damaged: float = 0.03,
    lr: float = OVERFIT_16_LR,
    seed: int = 42,
    microbatch_size: int = 2,
    crop_size: Optional[int] = None,
    use_amp: Optional[bool] = None,
    save_state_path: Optional[Any] = None,
    aux_gate_bce_w_pos: float = AUX_GATE_BCE_W_POS,
    aux_gate_bce_w_neg: float = AUX_GATE_BCE_W_NEG,
) -> Dict[str, Any]:
    """
    Latih `MHSSSelector` pada `<= 16` crop memakai generator microbatch 1-per-waktu
    (aman VRAM 8 GB) untuk memverifikasi implementasi sebelum LOSO (WF #29 Rev 4):
      - Default `lr = OVERFIT_16_LR` (`3e-4`), `n_warmup_steps=None` -> `60` non-mock / `10` mock,
        `n_main_steps=None` -> `300` non-mock / `40` mock.
      - Meneruskan `crop_origin_yx` & `full_frame_hw` dari `meta` (+ pergeseran `+off` bila `crop_size < sample_h`).
      - Mendukung `use_amp` (default aktif pada CUDA non-mock), `L_gate_aux` pada Fase 2,
        pelacakan `max_abs_conv_act` pada eval final, dan `save_state_path` atomik bermetadata lengkap.
      - Melaporkan metrik diagnostik per area (`final_recovery_damaged`, `mean_g_sel_valid`,
        `mean_g_damaged_other`, `mean_g_clean`, `p_acc_sel_valid`; `None` bila 0 px agar JSON-safe).
      - Pada non-mock mewajibkan pula `recovery_ok` (`>= min_recovery_damaged`) dan
        `gate_selective_ok` ketat (`mean_g_sel_valid >= 0.10` & `>= 3.0 * mean_g_clean`).
        Mengembalikan dict 100% JSON-serializable.
    """
    pool_norm = _validate_pool_name(pool_name)
    items = list(cache_items)[:16]
    if not items:
        raise ValueError("cache_items tidak boleh kosong untuk run_overfit_16_crops_sanity.")
    mb = max(1, int(microbatch_size))
    min_rec = float(min_recovery_damaged)
    if (not math.isfinite(min_rec)) or min_rec < 0.0:
        raise ValueError(f"min_recovery_damaged wajib finite >= 0.0, diterima: {min_recovery_damaged}")
    if isinstance(lr, bool) or (not math.isfinite(float(lr))) or float(lr) <= 0.0:
        raise ValueError(f"lr wajib finite > 0.0, diterima: {lr}")
    lr_f = float(lr)
    if (
        isinstance(aux_gate_bce_w_pos, bool)
        or (not math.isfinite(float(aux_gate_bce_w_pos)))
        or float(aux_gate_bce_w_pos) < 0.0
    ):
        raise ValueError(f"aux_gate_bce_w_pos wajib finite >= 0.0, diterima: {aux_gate_bce_w_pos}")
    if (
        isinstance(aux_gate_bce_w_neg, bool)
        or (not math.isfinite(float(aux_gate_bce_w_neg)))
        or float(aux_gate_bce_w_neg) < 0.0
    ):
        raise ValueError(f"aux_gate_bce_w_neg wajib finite >= 0.0, diterima: {aux_gate_bce_w_neg}")
    aux_w_pos = float(aux_gate_bce_w_pos)
    aux_w_neg = float(aux_gate_bce_w_neg)

    if n_warmup_steps is None:
        eff_warmup_steps = 10 if bool(dry_run_mock) else int(OVERFIT_16_WARMUP_STEPS)
    else:
        eff_warmup_steps = max(0, int(n_warmup_steps))
    if n_main_steps is None:
        eff_main_steps = 40 if bool(dry_run_mock) else 300
    else:
        eff_main_steps = max(0, int(n_main_steps))

    import torch

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if use_amp is None:
        amp_enabled = bool((dev.type == "cuda") and (not bool(dry_run_mock)))
    else:
        amp_enabled = bool(use_amp) and (dev.type == "cuda")

    model = build_mhss_selector(bias_g=float(bias_g)).to(dev)
    lpips_fn = build_differentiable_lpips_spatial_fn(device=str(device), dry_run_mock=bool(dry_run_mock))
    m = int(margin_px)

    # Siapkan paket sampel di CPU (dengan dukungan center-crop fallback & geometri frame penuh)
    prepared: List[Tuple[Any, Any, Any, Dict[str, Any]]] = []
    effective_crop_size: Optional[int] = None
    for it in items:
        if "inputs" not in it or "supervision" not in it:
            raise ValueError("Setiap cache_item wajib memuat 'inputs' dan 'supervision'.")
        raw_inputs = it["inputs"]
        raw_sup = it["supervision"]
        sample_h, sample_w = _infer_rgb_hw(raw_inputs["base_s10"])

        if crop_size is not None:
            cs = int(crop_size)
            if cs <= 0 or cs > sample_h or cs > sample_w:
                raise ValueError(
                    f"crop_size={cs} tidak valid untuk dimensi sampel ({sample_h}, {sample_w})."
                )
            off_y = (sample_h - cs) // 2
            off_x = (sample_w - cs) // 2
            eff_h = cs
            eff_w = cs
        else:
            cs = sample_h
            off_y = 0
            off_x = 0
            eff_h = sample_h
            eff_w = sample_w

        if effective_crop_size is None:
            effective_crop_size = int(eff_h)

        if off_y > 0 or off_x > 0 or eff_h != sample_h or eff_w != sample_w:
            use_inputs = {
                k: _center_crop_array(v, sample_h, sample_w, off_y, off_x, cs)
                for k, v in raw_inputs.items()
            }
            use_sup = {
                k: _center_crop_array(v, sample_h, sample_w, off_y, off_x, cs)
                for k, v in raw_sup.items()
            }
        else:
            use_inputs = dict(raw_inputs)
            use_sup = dict(raw_sup)

        meta = it.get("meta")
        origin_yx: Optional[Tuple[int, int]] = None
        full_hw: Optional[Tuple[int, int]] = None
        if (
            isinstance(meta, Mapping)
            and ("y0" in meta)
            and ("x0" in meta)
            and ("full_h" in meta)
            and ("full_w" in meta)
        ):
            origin_yx = (int(meta["y0"]) + off_y, int(meta["x0"]) + off_x)
            full_hw = (int(meta["full_h"]), int(meta["full_w"]))
        elif off_y > 0 or off_x > 0:
            origin_yx = (off_y, off_x)
            full_hw = (sample_h, sample_w)

        feats_cpu, base_cpu, src_cpu = build_zero_gt_selector_features(
            use_inputs,
            pool_name=pool_norm,
            device="cpu",
            crop_origin_yx=origin_yx,
            full_frame_hw=full_hw,
        )
        prepared.append((feats_cpu, base_cpu, src_cpu, use_sup))

    def _iter_microbatches() -> Iterator[Tuple[Any, Any, Any, Dict[str, Any]]]:
        """Generator: hanya memindahkan tepat 1 microbatch ke `dev` pada satu waktu."""
        for start in range(0, len(prepared), mb):
            sl = prepared[start : start + mb]
            f_b = torch.cat([x[0] for x in sl], dim=0).to(dev)
            b_b = torch.cat([x[1] for x in sl], dim=0).to(dev)
            s_b = torch.cat([x[2] for x in sl], dim=0).to(dev)
            sup_keys = list(sl[0][3].keys())
            sup_b: Dict[str, Any] = {}
            for sk in sup_keys:
                parts: List[Any] = []
                for x in sl:
                    raw = x[3][sk]
                    if sk == "gt":
                        parts.append(_to_bchw_rgb(raw, sk, device=dev))
                    elif sk.endswith("_u8"):
                        parts.append(_to_bhw_mask_u8(raw, sk, device=dev))
                    else:
                        parts.append(_to_b1hw_scalar(raw, sk, device=dev)[:, 0])
                sup_b[sk] = torch.cat(parts, dim=0)
            yield f_b, b_b, s_b, sup_b

    sel_key = f"selector_valid_{pool_norm.lower()}_u8"
    if pool_norm == "C3":
        cand_lp_keys = ("lpips_w0_s10", "lpips_w1_s10", "lpips_w0_c4b", "lpips_w1_c4b")
    else:
        cand_lp_keys = ("lpips_w0_s10", "lpips_w1_s10", "lpips_w0_flip", "lpips_w1_flip")

    def _eval_snapshot(*, track_max_conv_act: bool = False) -> Dict[str, Any]:
        import torch.nn as nn

        model.eval()
        tot_base_lp = 0.0
        tot_pred_lp = 0.0
        tot_px = 0
        tot_clean_diff = 0.0
        tot_clean_px = 0
        tot_g = 0.0
        tot_dmg_px = 0
        tot_rec_dmg_px = 0
        tot_g_sel = 0.0
        tot_sel_px = 0
        tot_g_dmg_other = 0.0
        tot_dmg_other_px = 0
        tot_g_clean = 0.0
        tot_p_correct = 0

        max_box: List[float] = [0.0]
        saw_conv_act = [False]
        saw_nonfinite = [False]
        hooks: List[Any] = []
        if track_max_conv_act:
            def _conv_hook(_mod: Any, _inp: Any, output: Any) -> None:
                if isinstance(output, torch.Tensor) and output.numel() > 0:
                    saw_conv_act[0] = True
                    if not bool(torch.isfinite(output).all().item()):
                        saw_nonfinite[0] = True
                        max_box[0] = float("inf")
                    else:
                        cur = float(output.detach().float().abs().max().item())
                        if not math.isfinite(cur):
                            saw_nonfinite[0] = True
                            max_box[0] = float("inf")
                        elif cur > max_box[0]:
                            max_box[0] = cur

            for mod in model.modules():
                if isinstance(mod, nn.Conv2d):
                    hooks.append(mod.register_forward_hook(_conv_hook))

        try:
            with torch.no_grad():
                for f_b, b_b, s_b, sup_b in _iter_microbatches():
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp_enabled):
                        out = model(f_b, b_b, s_b, tau=0.0)
                    pred_full = out["pred"].float()
                    base_full = b_b.float()
                    gt_full = sup_b["gt"].float()
                    g_c = _crop_center(out["g_eff"].float(), m)[:, 0]  # (B, ch, cw)
                    p_c = _crop_center(out["p"].float(), m)  # (B, 4, ch, cw)
                    dmg_u8_c = _crop_center(sup_b["damaged_mask_u8"], m)
                    dmg_bool = dmg_u8_c > 0
                    clean_bool = dmg_u8_c == 0
                    sel_bool = (
                        _crop_center(sup_b[sel_key], m) > 0
                        if sel_key in sup_b
                        else torch.zeros_like(dmg_bool)
                    )
                    dmg_other_bool = dmg_bool & (~sel_bool)

                    b_sz_f, _, fh, fw = pred_full.shape
                    base_lp_full = _normalize_lpips_pred_bhw(lpips_fn(base_full, gt_full), (b_sz_f, fh, fw))
                    pred_lp_full = _normalize_lpips_pred_bhw(lpips_fn(pred_full, gt_full), (b_sz_f, fh, fw))
                    base_lp = _crop_center(base_lp_full, m)
                    pred_lp = _crop_center(pred_lp_full, m)

                    n_all = int(base_lp.numel())
                    tot_base_lp += float(base_lp.sum().item())
                    tot_pred_lp += float(pred_lp.sum().item())
                    tot_px += n_all
                    tot_g += float(g_c.sum().item())

                    n_dmg = int(dmg_bool.sum().item())
                    if n_dmg > 0:
                        denom = torch.clamp(base_lp, min=1e-6)
                        rel_drop = (base_lp - pred_lp) / denom
                        rec_mask = dmg_bool & (rel_drop >= float(RECOVERED_REL_DROP))
                        tot_dmg_px += n_dmg
                        tot_rec_dmg_px += int(rec_mask.sum().item())

                    n_cl = int(clean_bool.sum().item())
                    if n_cl > 0:
                        tot_clean_diff += float((pred_lp - base_lp)[clean_bool].sum().item())
                        tot_g_clean += float(g_c[clean_bool].sum().item())
                        tot_clean_px += n_cl

                    n_sel = int(sel_bool.sum().item())
                    if n_sel > 0:
                        tot_g_sel += float(g_c[sel_bool].sum().item())
                        tot_sel_px += n_sel
                        if all(k in sup_b for k in cand_lp_keys):
                            cand_lp_c = torch.stack(
                                [_crop_center(sup_b[k].float(), m) for k in cand_lp_keys], dim=1
                            )
                            best_idx = torch.argmin(cand_lp_c, dim=1)
                            pred_idx = torch.argmax(p_c, dim=1)
                            tot_p_correct += int(((pred_idx == best_idx) & sel_bool).sum().item())

                    n_do = int(dmg_other_bool.sum().item())
                    if n_do > 0:
                        tot_g_dmg_other += float(g_c[dmg_other_bool].sum().item())
                        tot_dmg_other_px += n_do

                    del f_b, b_b, s_b, sup_b, out
        finally:
            for hk in hooks:
                hk.remove()

        max_conv_act_nonfinite = bool(track_max_conv_act and saw_nonfinite[0])
        max_conv_act_out: Optional[float] = None
        if (
            track_max_conv_act
            and saw_conv_act[0]
            and (not max_conv_act_nonfinite)
            and math.isfinite(max_box[0])
        ):
            max_conv_act_out = float(max_box[0])

        return {
            "base_lpips_all": float(tot_base_lp / float(tot_px)) if tot_px > 0 else None,
            "pred_lpips_all": float(tot_pred_lp / float(tot_px)) if tot_px > 0 else None,
            "delta_clean": float(tot_clean_diff / float(tot_clean_px)) if tot_clean_px > 0 else 0.0,
            "mean_g": float(tot_g / float(tot_px)) if tot_px > 0 else None,
            "recovery_damaged": float(tot_rec_dmg_px / float(tot_dmg_px)) if tot_dmg_px > 0 else None,
            "mean_g_sel_valid": float(tot_g_sel / float(tot_sel_px)) if tot_sel_px > 0 else None,
            "mean_g_damaged_other": float(tot_g_dmg_other / float(tot_dmg_other_px)) if tot_dmg_other_px > 0 else None,
            "mean_g_clean": float(tot_g_clean / float(tot_clean_px)) if tot_clean_px > 0 else None,
            "p_acc_sel_valid": float(tot_p_correct / float(tot_sel_px)) if tot_sel_px > 0 else None,
            "max_abs_conv_act": max_conv_act_out,
            "max_abs_conv_act_nonfinite": max_conv_act_nonfinite,
        }

    snap0 = _eval_snapshot(track_max_conv_act=False)
    base_lpips_all = snap0["base_lpips_all"]
    step0_lpips_all = snap0["pred_lpips_all"]
    step0_delta_clean = snap0["delta_clean"]

    scaler = _build_amp_grad_scaler(amp_enabled)

    # Fase 1: Warm-up p saja (gate_head beku; L_gate_aux nonaktif)
    model.train()
    model.set_gate_trainable(False)
    trainable_w = [p for p in model.parameters() if p.requires_grad]
    opt_w = torch.optim.AdamW(trainable_w, lr=lr_f)
    actual_opt_steps_warmup_box: List[int] = [0]

    def _on_opt_w_step(_opt: Any, _args: Any, _kwargs: Any) -> None:
        actual_opt_steps_warmup_box[0] += 1

    opt_w_hook = opt_w.register_step_post_hook(_on_opt_w_step)
    total_warmup_supervised_px = 0
    warmup_losses: List[float] = []
    n_chunks = max(1, (len(prepared) + mb - 1) // mb)

    try:
        for _step in range(eff_warmup_steps):
            opt_w.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            for f_b, b_b, s_b, sup_b in _iter_microbatches():
                with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp_enabled):
                    out = model(f_b, b_b, s_b, tau=0.0)
                    ld = compute_stage_b_losses(
                        out,
                        b_b,
                        sup_b,
                        pool_name=pool_norm,
                        lpips_spatial_tensor_fn=lpips_fn,
                        lambda_clean=float(lambda_clean),
                        warmup_p_only=True,
                        margin_px=m,
                        aux_gate_bce_w_pos=aux_w_pos,
                        aux_gate_bce_w_neg=aux_w_neg,
                    )
                total_warmup_supervised_px += int(ld["n_selector_supervised_px"])
                scaled = ld["total_loss"] / float(n_chunks)
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                step_loss_val += float(ld["total_loss"].detach().item()) / float(n_chunks)
                del f_b, b_b, s_b, sup_b, out, ld, scaled
            if scaler is not None:
                scaler.unscale_(opt_w)
                torch.nn.utils.clip_grad_norm_(trainable_w, max_norm=1.0)
                scaler.step(opt_w)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(trainable_w, max_norm=1.0)
                opt_w.step()
            warmup_losses.append(step_loss_val)
    finally:
        opt_w_hook.remove()

    actual_opt_steps_warmup = int(actual_opt_steps_warmup_box[0])
    amp_skipped_steps_warmup = max(0, int(eff_warmup_steps) - actual_opt_steps_warmup)

    # Fase 2: Latih bersama (p + g + L_gate_aux)
    model.set_gate_trainable(True)
    opt_m = torch.optim.AdamW(model.parameters(), lr=lr_f)
    actual_opt_steps_main_box: List[int] = [0]

    def _on_opt_m_step(_opt: Any, _args: Any, _kwargs: Any) -> None:
        actual_opt_steps_main_box[0] += 1

    opt_m_hook = opt_m.register_step_post_hook(_on_opt_m_step)
    main_losses: List[float] = []

    try:
        for _step in range(eff_main_steps):
            opt_m.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            for f_b, b_b, s_b, sup_b in _iter_microbatches():
                with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp_enabled):
                    out = model(f_b, b_b, s_b, tau=0.0)
                    ld = compute_stage_b_losses(
                        out,
                        b_b,
                        sup_b,
                        pool_name=pool_norm,
                        lpips_spatial_tensor_fn=lpips_fn,
                        lambda_clean=float(lambda_clean),
                        warmup_p_only=False,
                        margin_px=m,
                        aux_gate_bce_w_pos=aux_w_pos,
                        aux_gate_bce_w_neg=aux_w_neg,
                    )
                scaled = ld["total_loss"] / float(n_chunks)
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                step_loss_val += float(ld["total_loss"].detach().item()) / float(n_chunks)
                del f_b, b_b, s_b, sup_b, out, ld, scaled
            if scaler is not None:
                scaler.unscale_(opt_m)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt_m)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt_m.step()
            main_losses.append(step_loss_val)
    finally:
        opt_m_hook.remove()

    actual_opt_steps_main = int(actual_opt_steps_main_box[0])
    amp_skipped_steps_main = max(0, int(eff_main_steps) - actual_opt_steps_main)
    amp_skipped_steps = int(amp_skipped_steps_warmup + amp_skipped_steps_main)

    snap_final = _eval_snapshot(track_max_conv_act=True)
    final_lpips_all = snap_final["pred_lpips_all"]
    final_delta_clean = snap_final["delta_clean"]
    mean_g = snap_final["mean_g"]
    final_recovery_damaged = snap_final["recovery_damaged"]
    mean_g_sel_valid = snap_final["mean_g_sel_valid"]
    mean_g_damaged_other = snap_final["mean_g_damaged_other"]
    mean_g_clean = snap_final["mean_g_clean"]
    p_acc_sel_valid = snap_final["p_acc_sel_valid"]
    max_abs_conv_act = snap_final["max_abs_conv_act"]
    max_abs_conv_act_nonfinite = bool(snap_final["max_abs_conv_act_nonfinite"])

    eff_crop = int(effective_crop_size) if effective_crop_size is not None else 0
    aux_weights_meta = {"pos": aux_w_pos, "neg": aux_w_neg}
    saved_state_str: Optional[str] = None
    if save_state_path is not None:
        save_payload = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "selector_arch_version": SELECTOR_ARCH_VERSION,
            "selector_norm_type": SELECTOR_NORM_TYPE,
            "res_block_scale": float(model.res_scale),
            "aux_gate_bce_weights": dict(aux_weights_meta),
            "lr": lr_f,
            "n_warmup_steps": int(eff_warmup_steps),
            "n_main_steps": int(eff_main_steps),
            "actual_opt_steps_warmup": actual_opt_steps_warmup,
            "actual_opt_steps_main": actual_opt_steps_main,
            "amp_skipped_steps_warmup": amp_skipped_steps_warmup,
            "amp_skipped_steps_main": amp_skipped_steps_main,
            "amp_skipped_steps": amp_skipped_steps,
            "max_abs_conv_act": max_abs_conv_act,
            "max_abs_conv_act_nonfinite": max_abs_conv_act_nonfinite,
            "pool_name": pool_norm,
            "bias_g": float(bias_g),
            "crop_size": eff_crop,
            "model_state_dict": {str(k): v.detach().cpu() for k, v in model.state_dict().items()},
        }
        saved_state_str = _atomic_save_payload(save_payload, Path(save_state_path))

    warmup_loss_start: Optional[float] = float(warmup_losses[0]) if warmup_losses else None
    warmup_loss_end: Optional[float] = float(warmup_losses[-1]) if warmup_losses else None
    main_loss_start: Optional[float] = float(main_losses[0]) if main_losses else None
    main_loss_end: Optional[float] = float(main_losses[-1]) if main_losses else None

    clean_tol = 0.005 if bool(dry_run_mock) else float(CLEAN_LPIPS_MAX)
    warmup_ok = bool(total_warmup_supervised_px > 0)
    loss_decreased = bool(
        (main_loss_start is not None)
        and (main_loss_end is not None)
        and math.isfinite(main_loss_start)
        and math.isfinite(main_loss_end)
        and (main_loss_end < main_loss_start)
    )
    lpips_improved = bool(
        (final_lpips_all is not None)
        and (base_lpips_all is not None)
        and math.isfinite(final_lpips_all)
        and math.isfinite(base_lpips_all)
        and (final_lpips_all < base_lpips_all)
    )
    clean_ok = bool(
        (final_delta_clean is not None)
        and math.isfinite(final_delta_clean)
        and (final_delta_clean <= clean_tol)
    )
    recovery_ok = bool(
        (final_recovery_damaged is not None)
        and math.isfinite(final_recovery_damaged)
        and (final_recovery_damaged >= min_rec)
    )
    gate_selective_ok = bool(
        (mean_g_sel_valid is not None)
        and (mean_g_clean is not None)
        and math.isfinite(mean_g_sel_valid)
        and math.isfinite(mean_g_clean)
        and (mean_g_sel_valid >= float(GATE_SELECTIVE_MIN_G_SEL))
        and (mean_g_sel_valid >= float(GATE_SELECTIVE_MIN_RATIO) * mean_g_clean)
    )
    conv_act_finite_ok = bool(not max_abs_conv_act_nonfinite)
    opt_steps_ok = bool(
        (actual_opt_steps_warmup > 0 if eff_warmup_steps > 0 else True)
        and (actual_opt_steps_main > 0 if eff_main_steps > 0 else True)
    )
    base_passed = bool(
        warmup_ok
        and loss_decreased
        and lpips_improved
        and clean_ok
        and conv_act_finite_ok
        and opt_steps_ok
    )
    passed = base_passed if bool(dry_run_mock) else bool(base_passed and recovery_ok and gate_selective_ok)

    return {
        "passed": passed,
        "pool_name": pool_norm,
        "selector_arch_version": SELECTOR_ARCH_VERSION,
        "selector_norm_type": SELECTOR_NORM_TYPE,
        "res_block_scale": float(model.res_scale),
        "aux_gate_bce_weights": dict(aux_weights_meta),
        "lr": lr_f,
        "n_crops": len(items),
        "n_warmup_steps_executed": int(eff_warmup_steps),
        "n_main_steps_executed": int(eff_main_steps),
        "actual_opt_steps_warmup": actual_opt_steps_warmup,
        "actual_opt_steps_main": actual_opt_steps_main,
        "amp_skipped_steps_warmup": amp_skipped_steps_warmup,
        "amp_skipped_steps_main": amp_skipped_steps_main,
        "amp_skipped_steps": amp_skipped_steps,
        "min_recovery_damaged": float(min_rec),
        "effective_crop_size": eff_crop,
        "microbatch_size": mb,
        "use_amp": bool(amp_enabled),
        "saved_state_path": saved_state_str,
        "param_count": count_selector_parameters(model),
        "max_abs_conv_act": max_abs_conv_act,
        "max_abs_conv_act_nonfinite": max_abs_conv_act_nonfinite,
        "gate_selective_min_g_sel": float(GATE_SELECTIVE_MIN_G_SEL),
        "gate_selective_min_ratio": float(GATE_SELECTIVE_MIN_RATIO),
        "total_warmup_supervised_px": int(total_warmup_supervised_px),
        "warmup_loss_start": warmup_loss_start,
        "warmup_loss_end": warmup_loss_end,
        "main_loss_start": main_loss_start,
        "main_loss_end": main_loss_end,
        "base_lpips_all": base_lpips_all,
        "step0_lpips_all": step0_lpips_all,
        "step0_delta_clean": step0_delta_clean,
        "final_lpips_all": final_lpips_all,
        "final_delta_clean": final_delta_clean,
        "final_recovery_damaged": final_recovery_damaged,
        "mean_g": mean_g,
        "mean_g_sel_valid": mean_g_sel_valid,
        "mean_g_damaged_other": mean_g_damaged_other,
        "mean_g_clean": mean_g_clean,
        "p_acc_sel_valid": p_acc_sel_valid,
        "clean_tol": float(clean_tol),
        "checks": {
            "warmup_supervised_gt_0": warmup_ok,
            "loss_decreased": loss_decreased,
            "lpips_improved": lpips_improved,
            "clean_ok": clean_ok,
            "recovery_ok": recovery_ok,
            "gate_selective_ok": gate_selective_ok,
            "conv_act_finite_ok": conv_act_finite_ok,
            "opt_steps_ok": opt_steps_ok,
        },
    }
