"""WF #37 Paket C (#521 / Rev 2 #525): Sequential JJK screening inference/render & evaluation CLI.

Strict screening protocol:
- Only allowed clips: CLIP_2646, CLIP_2834, CLIP_2901 (fail-closed pre-decode allowlist).
- Zero training, zero fresh-JJK / dev_unseen decoding, zero backbone edits.
- Pre-render mandatory GPU/CPU parity check across ALL clips before any render (`verify_zero_selector_parity`
  plus production-path `run_wf37_pair` empty-selector check, max_abs <= 1e-6, no bypass).
- Identical FP32 deterministic settings (`TF32=off, cudnn.deterministic=True, benchmark=False`) and identical hard-cut decisions for L0 vs L3.
- Blind randomized A/B 1x and 0.25x videos with OS-random default seed stored ONLY in `keys/` + max-diff >16px blind crop on p99 > 1/255.
- Separate control & diagnostic panels (L3 raw vs L3_clamp, L2/L4, 2x2 composites, fixed-scale heatmap |L3 raw - L0|).

Zero torch/lpips imported at module import time; zero AST asserts.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.anime_v3.wf37_metrics import (
    ALLOWED_WF37_CLIPS,
    WF37_CLAMP_DILATE_PX,
    WF37_CLAMP_FEATHER_PX,
    WF37_DOUBLE_EDGE_CONFIG,
    WF37_HEATMAP_VMAX,
    WF37_LEAKAGE_P99_ALERT_THRESH,
    WF37_LINE_F1_AGGREGATION,
    WF37DoubleEdgeConfig,
    WF37LeakageAccumulator,
    aggregate_clip_gt_metrics,
    aggregate_pullback_records,
    aggregate_state_fracs,
    compute_double_edge_map,
    compute_residual_motion_coverage,
    compute_selector_distance_bands_np,
    compute_state_fracs_from_map,
    evaluate_clamp_belts_metrics,
    evaluate_gt_triplet_metrics,
    evaluate_wf37_screening,
    render_fixed_scale_diff_heatmap_u8,
    validate_allowed_clip_id,
)

WF37_SCHEMA_VERSION: str = "wf37_raft_rife_jjk_v1"
WF37_PARITY_TOL: float = 1e-6
WF37_DEFAULT_TIMESTEP: float = 0.5
WF37_DEFAULT_SPLITS_DIR: Path = REPO_ROOT / "09_WORK_WF30" / "data_v3"
WF37_DEFAULT_OUT_DIR: Path = REPO_ROOT / "07_EVAL_RESULTS" / "wf37_raft_rife_jjk"
WF37_DEFAULT_FLOWNET_CKPT: Path = REPO_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
WF37_DEFAULT_RAFT_CKPT: Path = (
    REPO_ROOT / "06_CHECKPOINTS" / "flow_teachers" / "20000_raft-animerun-v2-ft_again.safetensors"
)
WF37_FROZEN_CODE_FILES: Tuple[str, ...] = (
    "model/IFNet_HDv3.py",
    "model/warplayer.py",
    "scripts/anime_v3/wf37_flow.py",
    "scripts/anime_v3/wf37_rife.py",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _validate_safe_out_dir(out_dir: Path, data_root: Path) -> Path:
    out_r = Path(out_dir).resolve()
    root_r = Path(data_root).resolve()
    forbidden_roots = (
        (root_r / "09_WORK_WF30").resolve(),
        (root_r / "06_CHECKPOINTS").resolve(),
        (root_r / "01_CLIPS_CANDIDATE").resolve(),
        (root_r / "model").resolve(),
        (root_r / "scripts").resolve(),
    )
    for fr in forbidden_roots:
        if out_r == fr or fr in out_r.parents:
            raise ValueError(f"--out-dir tidak boleh berada di folder terlarang: {out_r} (konflik {fr})")
    return out_r


def _validate_no_stale_wf37_artifacts(out_dir: Path) -> None:
    """Fail closed if `--out-dir` already holds WF37 output/render artifacts (allow `wf37_sources_check.json`)."""
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise FileExistsError(f"--out-dir bukan direktori: {out_dir}")
    conflicts: List[str] = []
    for name in (
        "blind_ab",
        "diagnostics",
        "diagnostics_after_review",
        "keys",
        "wf37_screening_summary.json",
        "WF37_SCREENING_REPORT.md",
    ):
        if (out_dir / name).exists():
            conflicts.append(name)
    for clip_f in sorted(out_dir.glob("clip_*.json")):
        conflicts.append(clip_f.name)
    if conflicts:
        raise FileExistsError(
            f"--out-dir sudah berisi artefak WF37 lama {conflicts}; gunakan direktori baru "
            f"(wf37_sources_check.json tetap diizinkan)."
        )


def _is_nonfinite_value_error(exc: ValueError) -> bool:
    msg = str(exc).lower()
    return ("non-finite" in msg) or ("nonfinite" in msg) or ("nan/inf" in msg)


def _finite_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _all_finite_tensors(obj: Any) -> bool:
    import torch

    if torch.is_tensor(obj):
        return bool(torch.isfinite(obj).all().item())
    if isinstance(obj, (list, tuple)) and len(obj) > 0:
        return all(torch.is_tensor(item) and bool(torch.isfinite(item).all().item()) for item in obj)
    return False


def _validate_clip_list(clips: Sequence[str]) -> Tuple[str, ...]:
    if not clips:
        raise ValueError("Daftar --clips tidak boleh kosong.")
    out: List[str] = []
    for c in clips:
        cid = validate_allowed_clip_id(c)
        if cid not in out:
            out.append(cid)
    return tuple(out)


def _normalize_gt_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    for k in ("idx_A", "idx_B", "idx_C"):
        out[k] = int(row[k])
    return out


def verify_wf37_sources(
    *,
    clips: Sequence[str] = ALLOWED_WF37_CLIPS,
    data_root: Path | str = REPO_ROOT,
    splits_dir: Optional[Path | str] = None,
    flownet_ckpt: Optional[Path | str] = None,
    raft_ckpt: Optional[Path | str] = None,
    dry_run_mock: bool = False,
) -> Dict[str, Any]:
    """Validate clip allowlist, checkpoints, frozen code hashes, and video/GT source bounds pre-inference."""
    from scripts.anime_v3.splits_and_teacher import load_and_verify_prebuilt_wf30_splits

    valid_clips = _validate_clip_list(clips)
    root_p = Path(data_root)
    frozen_hashes: Dict[str, str] = {}
    for rel in WF37_FROZEN_CODE_FILES:
        fp = root_p / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Berkas kode beku tidak ditemukan: {fp}")
        frozen_hashes[rel] = _sha256_file(fp)

    if dry_run_mock:
        return {
            "dry_run_mock": True,
            "clips": list(valid_clips),
            "frozen_code_sha256": frozen_hashes,
            "dev_unseen_frames_decoded": 0,
            "clip_sources": {cid: {"clip_id": cid, "dry_run_mock": True} for cid in valid_clips},
            "verified": True,
        }

    eff_splits = Path(splits_dir) if splits_dir is not None else (root_p / "09_WORK_WF30" / "data_v3")
    eff_flownet = Path(flownet_ckpt) if flownet_ckpt is not None else (root_p / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl")
    eff_raft = (
        Path(raft_ckpt)
        if raft_ckpt is not None
        else (root_p / "06_CHECKPOINTS" / "flow_teachers" / "20000_raft-animerun-v2-ft_again.safetensors")
    )

    for label, p in (("flownet_ckpt", eff_flownet), ("raft_ckpt", eff_raft)):
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint {label} tidak ditemukan: {p}")

    sp = load_and_verify_prebuilt_wf30_splits(
        eff_splits,
        enforce_exact_counts=True,
        require_frame_hashes_checked=True,
    )
    train_rows = sp["train_rows"]
    dev_unseen_cids = {str(r.get("clip_id", "")).strip() for r in sp.get("dev_unseen_rows", [])}
    for cid in valid_clips:
        if cid in dev_unseen_cids:
            raise ValueError(f"Clip {cid!r} terdeteksi di dev_unseen; ditolak fail-closed.")

    import cv2

    clip_meta: Dict[str, Any] = {}
    for cid in valid_clips:
        rows = [_normalize_gt_row(r) for r in train_rows if str(r.get("clip_id", "")).strip() == cid]
        if not rows:
            raise ValueError(f"Tidak ada baris GT di train_rows untuk {cid!r}.")
        rel_videos = {str(r.get("original_path", "")).strip() for r in rows}
        if len(rel_videos) != 1 or not next(iter(rel_videos)):
            raise ValueError(f"original_path tidak tunggal/valid untuk {cid!r}: {rel_videos!r}")
        vid_rel = next(iter(rel_videos))
        vid_abs = root_p / vid_rel
        if not vid_abs.is_file():
            raise FileNotFoundError(f"Video sumber {cid} tidak ditemukan: {vid_abs}")

        cap = cv2.VideoCapture(str(vid_abs))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Gagal membuka video sumber {cid}: {vid_abs}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if fps <= 0.0 or n_frames < 3 or width <= 0 or height <= 0:
            raise RuntimeError(f"Metadata video tidak valid untuk {cid}: fps={fps}, n={n_frames}, hw=({height},{width})")

        for r in rows:
            ia, ib, ic = int(r["idx_A"]), int(r["idx_B"]), int(r["idx_C"])
            if not (0 <= ia < ib < ic < n_frames and (ia + ic) == 2 * ib):
                raise ValueError(
                    f"Indeks triplet GT tidak valid untuk {cid} ({r['triplet_id']}): {(ia, ib, ic)} vs n_frames={n_frames}"
                )

        clip_meta[cid] = {
            "clip_id": cid,
            "video_relpath": vid_rel,
            "fps": fps,
            "n_frames": n_frames,
            "hw": [height, width],
            "gt_count": len(rows),
            "gt_rows": rows,
        }

    return {
        "dry_run_mock": False,
        "clips": list(valid_clips),
        "frozen_code_sha256": frozen_hashes,
        "flownet_ckpt": str(eff_flownet),
        "flownet_sha256": _sha256_file(eff_flownet),
        "raft_ckpt": str(eff_raft),
        "raft_sha256": _sha256_file(eff_raft),
        "dev_unseen_frames_decoded": 0,
        "clip_sources": clip_meta,
        "verified": True,
    }


def _build_synthetic_mock_clip(clip_id: str) -> Dict[str, Any]:
    """Deterministic lightweight 6-frame 64x64 synthetic clip for CPU `--dry-run-mock` CLI E2E."""
    frames: List[np.ndarray] = []
    for k in range(6):
        fr = np.full((64, 64, 3), 0.85, dtype=np.float32)
        fr[:, :32, 0] = 0.78
        fr[32, :, :] = 0.10
        if k >= 4:
            fr[:, :, :] = 0.20
            fr[10:20, :, :] = 0.90
        else:
            xp = 12 + k * 6
            fr[8:24, xp : xp + 8, :] = 0.15
        frames.append(fr)
    gt_rows = [{"triplet_id": f"{clip_id}_mock_t0", "clip_id": clip_id, "idx_A": 0, "idx_B": 1, "idx_C": 2}]
    return {"clip_id": clip_id, "fps": 24.0, "frames_f32": frames, "gt_rows": gt_rows}


def _decode_real_clip_and_rows(
    clip_id: str,
    *,
    source_meta: Mapping[str, Any],
    data_root: Path,
) -> Dict[str, Any]:
    """Decode all RGB frames of a single verified allowlisted MP4 clip sequentially."""
    validate_allowed_clip_id(clip_id)
    if bool(source_meta.get("dry_run_mock", False)):
        return _build_synthetic_mock_clip(clip_id)
    import cv2

    vid_abs = Path(data_root) / str(source_meta["video_relpath"])
    cap = cv2.VideoCapture(str(vid_abs))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Gagal membuka video {clip_id}: {vid_abs}")
    frames_f32: List[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames_f32.append((rgb_u8.astype(np.float32) / 255.0).clip(0.0, 1.0))
    finally:
        cap.release()

    if len(frames_f32) < 3:
        raise RuntimeError(f"Video {clip_id} hanya memiliki {len(frames_f32)} frame terbaca.")
    return {
        "clip_id": clip_id,
        "fps": float(source_meta["fps"]),
        "frames_f32": frames_f32,
        "gt_rows": list(source_meta["gt_rows"]),
    }


def _f32_to_u8(img_hw3: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(img_hw3, dtype=np.float32) * 255.0), 0.0, 255.0).astype(np.uint8)


def _hw3_f32_to_tensor(img_hw3: np.ndarray, device: Any) -> Any:
    import torch

    arr = np.ascontiguousarray(np.asarray(img_hw3, dtype=np.float32).transpose(2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0).to(device=device, dtype=torch.float32)


def _tensor_to_hw3_f32(t: Any) -> np.ndarray:
    return t[0].detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy().astype(np.float32)


def _tensor_to_hw_bool(t: Any) -> np.ndarray:
    return t[0, 0].detach().bool().cpu().numpy()


def _tensor_to_hw_i64(t: Any) -> np.ndarray:
    return t[0, 0].detach().cpu().numpy().astype(np.int64)


def _resolve_blind_seed(seed: Optional[int]) -> Tuple[int, str]:
    if seed is None:
        return int.from_bytes(os.urandom(8), "little") & ((1 << 63) - 1), "os_urandom"
    if isinstance(seed, bool) or int(seed) < 0:
        raise ValueError(f"--seed wajib bilangan bulat >= 0 atau None, diterima: {seed!r}")
    return int(seed), "explicit"


def _read_first_non_cut_pair_mp4(vid_abs: Path) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """Stream minimal frames from a video until finding the first non-hard-cut pair."""
    import cv2
    from scripts.diag_rife_anime_anatomy import _eval_hard_cut_pair, _get_p0_hard_cut_detector

    det = _get_p0_hard_cut_detector()
    cap = cv2.VideoCapture(str(vid_abs))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Gagal membuka video untuk pre-check paritas: {vid_abs}")

    buf_u8: List[np.ndarray] = []
    try:
        while len(buf_u8) < 3:
            ok, bgr = cap.read()
            if not ok:
                break
            buf_u8.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        k = 0
        while (k + 1) < len(buf_u8):
            prev_u8 = buf_u8[k - 1] if k > 0 else None
            next_u8 = buf_u8[k + 2] if (k + 2) < len(buf_u8) else None
            dec = _eval_hard_cut_pair(det, buf_u8[k], buf_u8[k + 1], prev_u8=prev_u8, next_u8=next_u8)
            if not bool(dec.is_hard_cut):
                a_f32 = (buf_u8[k].astype(np.float32) / 255.0).clip(0.0, 1.0)
                c_f32 = (buf_u8[k + 1].astype(np.float32) / 255.0).clip(0.0, 1.0)
                return a_f32, c_f32, k
            k += 1
            while len(buf_u8) <= k + 2:
                ok, bgr = cap.read()
                if not ok:
                    break
                buf_u8.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return None
    finally:
        cap.release()


def _summarize_fb_and_pullback(
    stats_list: Sequence[Mapping[str, Any]],
    state_whole_list: Sequence[Mapping[str, Any]],
    state_sel_list: Sequence[Mapping[str, Any]],
    pb_l2_list: Sequence[Mapping[str, Any]],
    pb_l3_list: Sequence[Mapping[str, Any]],
    *,
    count_key: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    fb_summary = {
        count_key: len(stats_list),
        "mean_fb_valid_0_frac": float(np.mean([x["fb_valid_0_frac"] for x in stats_list])) if stats_list else None,
        "mean_fb_valid_1_frac": float(np.mean([x["fb_valid_1_frac"] for x in stats_list])) if stats_list else None,
        "mean_valid_raft_frac": float(np.mean([x["valid_raft_frac"] for x in stats_list])) if stats_list else None,
        "mean_selector_active_frac": (
            float(np.mean([x["selector_active_frac"] for x in stats_list])) if stats_list else None
        ),
        "mean_conflict_frac": float(np.mean([x["conflict_frac"] for x in stats_list])) if stats_list else None,
        "state_fracs_whole_frame": aggregate_state_fracs(state_whole_list),
        "state_fracs_selector_active": aggregate_state_fracs(state_sel_list),
    }
    pullback_summary = {
        "L2": aggregate_pullback_records(pb_l2_list),
        "L3": aggregate_pullback_records(pb_l3_list),
    }
    return fb_summary, pullback_summary


def _run_clip_prerender_parity(
    eff_bb: Any,
    img0_t: Any,
    img1_t: Any,
    *,
    wf37_rife: Any,
    wf37_flow_cfg_cls: Any,
) -> Dict[str, Any]:
    """Run legacy zero-selector wrapper parity AND production-path run_wf37_pair parity check."""
    import torch

    try:
        base_par = wf37_rife.verify_zero_selector_parity(
            eff_bb,
            img0_t,
            img1_t,
            t=WF37_DEFAULT_TIMESTEP,
            tol=WF37_PARITY_TOL,
            raise_on_fail=False,
        )
    except ValueError as exc:
        if not _is_nonfinite_value_error(exc):
            raise
        base_par = {
            "passed": False,
            "status": "TECHNICAL_INVALID",
            "reason": "nonfinite_output",
            "detail": str(exc),
            "max_abs": None,
            "mean_abs": None,
            "tol": WF37_PARITY_TOL,
        }

    _, _, hh, ww = img0_t.shape
    f01_syn = torch.full((1, 2, int(hh), int(ww)), 12.5, device=img0_t.device, dtype=torch.float32)
    f10_syn = torch.full((1, 2, int(hh), int(ww)), -12.5, device=img0_t.device, dtype=torch.float32)

    prod_finite = False
    prod_reason = "ok"
    prod_detail: Optional[str] = None
    sel_cnt = -1
    prod_max_abs: Optional[float] = None
    prod_mean_abs: Optional[float] = None
    l0_l3_max_abs: Optional[float] = None

    try:
        with torch.no_grad():
            prod_out = wf37_rife.run_wf37_pair(
                eff_bb,
                img0_t,
                img1_t,
                f_01_native=f01_syn,
                f_10_native=f10_syn,
                arms=("L0", "L3"),
                t=WF37_DEFAULT_TIMESTEP,
                flow_config=wf37_flow_cfg_cls(diff_thresh_px=1e9),
                include_l2_composites=False,
                include_l3_clamp=False,
                include_pullback=False,
            )
            pad = wf37_rife.pad_rife_pair(img0_t, img1_t)
            direct_flow_list, direct_mask, direct_merged = eff_bb(
                torch.cat((pad["img0_pad"], pad["img1_pad"]), dim=1),
                timestep=WF37_DEFAULT_TIMESTEP,
                scale_list=list(wf37_rife.WF37_SCALE_LIST),
            )
            ref_flow_ok = _all_finite_tensors(direct_flow_list)
            ref_mask_ok = _all_finite_tensors(direct_mask)
            ref_merged_ok = (
                isinstance(direct_merged, (list, tuple))
                and len(direct_merged) >= 5
                and _all_finite_tensors(direct_merged[4])
            )
            sel_cnt = int(prod_out["raft_init"]["selector_native"].sum().item())
            l3_nat = prod_out["arms"]["L3"]["merged_raw"]
            l0_nat = prod_out["arms"]["L0"]["merged_raw"]
            arms_ok = _all_finite_tensors(l3_nat) and _all_finite_tensors(l0_nat)
            if ref_flow_ok and ref_mask_ok and ref_merged_ok and arms_ok:
                direct_nat = wf37_rife.crop_from_rife_pad(direct_merged[4], pad["orig_hw"])
                if _all_finite_tensors(direct_nat):
                    prod_max_abs = _finite_float_or_none((l3_nat - direct_nat).abs().max().item())
                    prod_mean_abs = _finite_float_or_none((l3_nat - direct_nat).abs().mean().item())
                    l0_l3_max_abs = _finite_float_or_none((l3_nat - l0_nat).abs().max().item())
                    prod_finite = (
                        prod_max_abs is not None
                        and prod_mean_abs is not None
                        and l0_l3_max_abs is not None
                    )
                else:
                    prod_reason = "nonfinite_output"
                    prod_detail = "direct_nat_nonfinite"
            else:
                prod_reason = "nonfinite_output"
                bad_parts = []
                if not ref_flow_ok:
                    bad_parts.append("direct_flow_list")
                if not ref_mask_ok:
                    bad_parts.append("direct_mask")
                if not ref_merged_ok:
                    bad_parts.append("direct_merged[4]")
                if not arms_ok:
                    bad_parts.append("prod_arms")
                prod_detail = f"nonfinite_or_missing:{','.join(bad_parts)}"
    except ValueError as exc:
        if not _is_nonfinite_value_error(exc):
            raise
        prod_finite = False
        prod_reason = "nonfinite_output"
        prod_detail = f"prod_value_error:{exc}"

    prod_passed = bool(
        sel_cnt == 0
        and prod_finite
        and prod_max_abs is not None
        and prod_max_abs <= WF37_PARITY_TOL
    )
    if prod_finite and not prod_passed and prod_reason == "ok":
        prod_reason = "selector_nonzero_or_max_abs_exceeded"

    base_passed = bool(base_par.get("passed", False))
    base_max = _finite_float_or_none(base_par.get("max_abs"))
    base_mean = _finite_float_or_none(base_par.get("mean_abs"))
    passed = bool(base_passed and prod_passed)
    comb_max = max(base_max, prod_max_abs) if (base_max is not None and prod_max_abs is not None) else None

    result = dict(base_par)
    result["passed"] = passed
    result["status"] = "VALID" if passed else "TECHNICAL_INVALID"
    if not passed and (base_par.get("reason") == "nonfinite_output" or prod_reason == "nonfinite_output"):
        result["reason"] = "nonfinite_output"
    result["max_abs"] = comb_max
    result["mean_abs"] = base_mean
    result["wrapper_max_abs"] = base_max
    result["prod_path_parity"] = {
        "passed": prod_passed,
        "reason": prod_reason,
        "detail": prod_detail,
        "selector_count": sel_cnt,
        "diff_thresh_px": 1e9,
        "max_abs": prod_max_abs,
        "mean_abs": prod_mean_abs,
        "l0_vs_l3_max_abs": l0_l3_max_abs,
        "tol": WF37_PARITY_TOL,
    }
    return result


def _make_mock_raft_flow_pair(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    f01 = np.full((1, 2, h, w), 10.0, dtype=np.float32)
    f10 = np.full((1, 2, h, w), -10.0, dtype=np.float32)
    return f01, f10


class _MockBlock:
    def __init__(self, idx: int, flow_bias: float = 0.0, mask_bias: float = 0.0) -> None:
        self.idx = idx
        self.flow_bias = float(flow_bias)
        self.mask_bias = float(mask_bias)

    def __call__(self, x: Any, flow: Any = None, scale: int = 1) -> Tuple[Any, Any, Any]:
        import torch

        b, _, h, w = x.shape
        dev, dt = x.device, x.dtype
        if flow is None:
            return (
                torch.full((b, 4, h, w), self.flow_bias, device=dev, dtype=dt),
                torch.full((b, 1, h, w), self.mask_bias, device=dev, dtype=dt),
                torch.full((b, 8, h, w), 0.1, device=dev, dtype=dt),
            )
        w0, w1 = x[:, 0:3], x[:, 3:6]
        diff = (w0 - w1).mean(dim=1, keepdim=True)
        fd = torch.cat([diff * 0.2 + self.flow_bias] * 4, dim=1)
        m_out = x[:, -9:-8] + self.mask_bias
        return fd, m_out, x[:, -8:]


class _MockIFNet:
    def __init__(self) -> None:
        self.block0 = _MockBlock(0, 0.5, 0.1)
        self.block1 = _MockBlock(1, -0.1, 0.05)
        self.block2 = _MockBlock(2, 0.05, -0.02)
        self.block3 = _MockBlock(3, 0.02, 0.01)
        self.block4 = _MockBlock(4, 0.01, 0.01)

    def encode(self, img: Any) -> Any:
        import torch

        return torch.cat([img, img[:, :1]], dim=1) * 0.5

    def __call__(self, x: Any, timestep: float = 0.5, scale_list: Any = (16, 8, 4, 2, 1)) -> Tuple[Any, Any, Any]:
        import torch
        from model.warplayer import warp

        img0, img1 = x[:, :3], x[:, 3:6]
        t_map = (x[:, :1].clone() * 0 + 1) * float(timestep)
        f0, f1 = self.encode(img0), self.encode(img1)
        blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
        flow, mask, feat = None, None, None
        flow_list: List[Any] = []
        merged = []
        for i, blk in enumerate(blocks):
            if flow is None:
                flow, mask, feat = blk(torch.cat((img0, img1, f0, f1, t_map), 1), None, scale=int(scale_list[i]))
            else:
                w0_p, w1_p = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
                wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
                fd, m0, feat = blk(torch.cat((w0_p, w1_p, wf0, wf1, t_map, mask, feat), 1), flow, scale=int(scale_list[i]))
                flow = flow + fd
                mask = m0
            flow_list.append(flow)
            w0_n, w1_n = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
            mp = torch.sigmoid(mask)
            merged.append(w0_n * mp + w1_n * (1.0 - mp))
        return flow_list, mask, merged


def _detect_hard_cuts_for_frames(frames_u8: Sequence[np.ndarray]) -> Tuple[List[bool], List[Dict[str, Any]]]:
    """Run identical P0 HardCutDetector across consecutive frame pairs (shared by L0 & L3)."""
    from scripts.diag_rife_anime_anatomy import _eval_hard_cut_pair, _get_p0_hard_cut_detector

    det = _get_p0_hard_cut_detector()
    cuts: List[bool] = []
    details: List[Dict[str, Any]] = []
    n = len(frames_u8)
    for k in range(n - 1):
        prev_u8 = frames_u8[k - 1] if k > 0 else None
        next_u8 = frames_u8[k + 2] if (k + 2) < n else None
        dec = _eval_hard_cut_pair(det, frames_u8[k], frames_u8[k + 1], prev_u8=prev_u8, next_u8=next_u8)
        is_cut = bool(dec.is_hard_cut)
        cuts.append(is_cut)
        details.append({"pair_idx": k, "is_hard_cut": is_cut, "is_flash": bool(dec.is_flash), "reason": str(dec.reason)})
    return cuts, details


def _resize_rgb_u8(img_u8: np.ndarray, tw: int, th: int) -> np.ndarray:
    from PIL import Image

    if img_u8.shape[0] == th and img_u8.shape[1] == tw:
        return img_u8
    return np.asarray(Image.fromarray(img_u8).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)


def _draw_labeled_tile(img_u8: np.ndarray, tile_w: int, tile_h: int, label: str, header_h: int = 24) -> np.ndarray:
    from PIL import Image, ImageDraw

    body = _resize_rgb_u8(img_u8, tile_w, max(1, tile_h - header_h))
    canvas = Image.new("RGB", (tile_w, tile_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, tile_w, header_h], fill=(28, 30, 36))
    draw.text((8, 5), label, fill=(240, 240, 245))
    canvas.paste(Image.fromarray(body), (0, header_h))
    return np.asarray(canvas, dtype=np.uint8)


def _write_video_side_by_side(frames_rgb_u8: Sequence[np.ndarray], out_path: Path, fps: float) -> Tuple[Path, str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2

        h, w = frames_rgb_u8[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
        if writer.isOpened():
            for fr in frames_rgb_u8:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            writer.release()
            if out_path.is_file() and out_path.stat().st_size > 0:
                return out_path, "mp4"
        else:
            writer.release()
    except Exception:
        pass

    if out_path.exists():
        try:
            out_path.unlink()
        except OSError:
            pass

    gif_path = out_path.with_suffix(".gif")
    import imageio.v2 as imageio

    imageio.mimsave(str(gif_path), list(frames_rgb_u8), duration=1000.0 / max(1.0, float(fps)), loop=0)
    return gif_path, "gif"


def _render_blind_ab_assets(
    *,
    clip_id: str,
    side_a_frames_u8: Sequence[np.ndarray],
    side_b_frames_u8: Sequence[np.ndarray],
    src_fps: float,
    out_dir: Path,
    maxdiff_crop: Optional[Mapping[str, Any]],
    side_a_mid_map: Mapping[int, np.ndarray],
    side_b_mid_map: Mapping[int, np.ndarray],
) -> Dict[str, Any]:
    """Render randomized blind Side A vs Side B videos (1x and 0.25x) and max-diff blind crop if flagged."""
    from PIL import Image

    h, w = side_a_frames_u8[0].shape[:2]
    tile_w = min(w, 960)
    body_h = max(16, int(round(h * (tile_w / float(w)))))
    header_h = 26
    tile_h = body_h + header_h
    if tile_h % 2 == 1:
        tile_h += 1

    ab_frames: List[np.ndarray] = []
    for fa, fb in zip(side_a_frames_u8, side_b_frames_u8):
        ta = _draw_labeled_tile(fa, tile_w, tile_h, "Side A (Blind)", header_h=header_h)
        tb = _draw_labeled_tile(fb, tile_w, tile_h, "Side B (Blind)", header_h=header_h)
        ab_frames.append(np.concatenate([ta, tb], axis=1))

    fps_1x = 2.0 * float(src_fps)
    fps_025x = 0.5 * float(src_fps)
    ab_dir = out_dir / "blind_ab"
    p_1x, fmt_1x = _write_video_side_by_side(ab_frames, ab_dir / f"{clip_id}_ab_1x.mp4", fps=fps_1x)
    p_025x, fmt_025x = _write_video_side_by_side(ab_frames, ab_dir / f"{clip_id}_ab_025x.mp4", fps=fps_025x)

    crop_path: Optional[str] = None
    if maxdiff_crop is not None:
        mid_k = int(maxdiff_crop["midpoint_idx"])
        y0, x0 = int(maxdiff_crop["y0"]), int(maxdiff_crop["x0"])
        ch, cw = int(maxdiff_crop["crop_h"]), int(maxdiff_crop["crop_w"])
        ca_u8 = side_a_mid_map[mid_k][y0 : y0 + ch, x0 : x0 + cw]
        cb_u8 = side_b_mid_map[mid_k][y0 : y0 + ch, x0 : x0 + cw]
        c_size = max(256, cw)
        ta = _draw_labeled_tile(ca_u8, c_size, c_size + 26, f"Side A crop mid={mid_k}", header_h=26)
        tb = _draw_labeled_tile(cb_u8, c_size, c_size + 26, f"Side B crop mid={mid_k}", header_h=26)
        panel = np.concatenate([ta, tb], axis=1)
        out_cp = ab_dir / f"{clip_id}_ab_maxdiff_gt16_crop.png"
        out_cp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(panel).save(out_cp)
        crop_path = str(out_cp)

    return {
        "video_1x": str(p_1x),
        "video_1x_format": fmt_1x,
        "video_025x": str(p_025x),
        "video_025x_format": fmt_025x,
        "fps_1x": fps_1x,
        "fps_025x": fps_025x,
        "maxdiff_gt16_blind_crop": crop_path,
    }


def _render_diagnostic_panels(
    *,
    clip_id: str,
    tag: str,
    out_dir: Path,
    tiles: Sequence[Tuple[str, np.ndarray]],
    l3_raw: np.ndarray,
    l3_clamp: np.ndarray,
    l0: np.ndarray,
    selector_hw: np.ndarray,
    diag_subdir: str = "diagnostics",
) -> Dict[str, str]:
    """Render separate diagnostic control panel + L3 raw vs L3_clamp + fixed-scale heatmap."""
    from PIL import Image

    if diag_subdir not in ("diagnostics", "diagnostics_after_review"):
        raise ValueError(f"diag_subdir tidak valid: {diag_subdir!r}")
    diag_dir = out_dir / diag_subdir
    diag_dir.mkdir(parents=True, exist_ok=True)
    h, w = l0.shape[:2]
    tw = min(w, 640)
    th = max(24, int(round(h * (tw / float(w))))) + 24

    # 1) Control & arms panel (3 columns)
    ncols = 3
    nrows = (len(tiles) + ncols - 1) // ncols
    ctrl_canvas = np.zeros((nrows * th, ncols * tw, 3), dtype=np.uint8)
    for idx, (label, img_f32) in enumerate(tiles):
        r, c = divmod(idx, ncols)
        t_img = _draw_labeled_tile(_f32_to_u8(img_f32), tw, th, label, header_h=24)
        ctrl_canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = t_img
    ctrl_p = diag_dir / f"{clip_id}_{tag}_diag_control_panel.png"
    Image.fromarray(ctrl_canvas).save(ctrl_p)

    # 2) L3 raw vs L3_clamp + fixed-scale |L3 raw - L0| heatmap + selector/ring overlay
    hm_u8 = render_fixed_scale_diff_heatmap_u8(l3_raw, l0, vmax=WF37_HEATMAP_VMAX)
    bands = compute_selector_distance_bands_np(selector_hw)
    ring_vis = np.zeros((h, w, 3), dtype=np.uint8)
    ring_vis[selector_hw] = np.array([255, 60, 60], dtype=np.uint8)
    ring_vis[bands["ring_0_8"]] = np.array([255, 210, 40], dtype=np.uint8)
    ring_vis[bands["ring_8_32"]] = np.array([60, 200, 255], dtype=np.uint8)

    diag_tiles = [
        _draw_labeled_tile(_f32_to_u8(l3_raw), tw, th, "L3 Raw", header_h=24),
        _draw_labeled_tile(_f32_to_u8(l3_clamp), tw, th, "L3 Clamp (16px/4px)", header_h=24),
        _draw_labeled_tile(hm_u8, tw, th, f"|L3 Raw - L0| (0..{WF37_HEATMAP_VMAX:.2f})", header_h=24),
        _draw_labeled_tile(ring_vis, tw, th, "Sel (red) / 0-8 (yel) / 8-32 (cyan)", header_h=24),
    ]
    row1 = np.concatenate(diag_tiles[:2], axis=1)
    row2 = np.concatenate(diag_tiles[2:], axis=1)
    diag_canvas = np.concatenate([row1, row2], axis=0)
    clamp_hm_p = diag_dir / f"{clip_id}_{tag}_diag_clamp_and_heatmap.png"
    Image.fromarray(diag_canvas).save(clamp_hm_p)

    return {
        "control_panel": str(ctrl_p),
        "clamp_and_heatmap": str(clamp_hm_p),
    }


def _build_powershell_commands(
    *,
    out_dir: Path,
    splits_dir: Path,
    flownet_ckpt: Path,
    raft_ckpt: Path,
) -> Dict[str, str]:
    py_exe = sys.executable
    script = str(REPO_ROOT / "scripts" / "eval_wf37_raft_rife_jjk.py")
    verify_cmd = (
        f'Set-Location "{REPO_ROOT}"; '
        f'& "{py_exe}" -B "{script}" --verify-sources-only '
        f'--splits-dir "{splits_dir}" --flownet-ckpt "{flownet_ckpt}" '
        f'--raft-ckpt "{raft_ckpt}" --out-dir "{out_dir}"'
    )
    run_cmd = (
        f'Set-Location "{REPO_ROOT}"; '
        f'& "{py_exe}" -B "{script}" --device cuda '
        f'--splits-dir "{splits_dir}" --flownet-ckpt "{flownet_ckpt}" '
        f'--raft-ckpt "{raft_ckpt}" --out-dir "{out_dir}"'
    )
    return {"verify_sources_only": verify_cmd, "run_gpu_inference": run_cmd}


def run_wf37_eval_and_render(
    *,
    clips: Sequence[str] = ALLOWED_WF37_CLIPS,
    out_dir: Path | str = WF37_DEFAULT_OUT_DIR,
    data_root: Path | str = REPO_ROOT,
    splits_dir: Optional[Path | str] = None,
    flownet_ckpt: Optional[Path | str] = None,
    raft_ckpt: Optional[Path | str] = None,
    device: str = "cpu",
    seed: Optional[int] = None,
    dry_run_mock: bool = False,
    verify_sources_only: bool = False,
    raise_on_technical_invalid: bool = True,
    backbone: Optional[Any] = None,
    raft_model: Optional[Any] = None,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    decode_clip_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    cfg_double_edge: WF37DoubleEdgeConfig = WF37_DOUBLE_EDGE_CONFIG,
) -> Dict[str, Any]:
    """Execute WF #37 pre-decode validation, all-clip parity gate, sequential inference/render, and metrics."""
    import torch
    from scripts.anime_v3.wf37_flow import WF37FlowConfig
    import scripts.anime_v3.wf37_rife as wf37_rife

    valid_clips = _validate_clip_list(clips)
    root_p = Path(data_root)
    safe_out = _validate_safe_out_dir(Path(out_dir), root_p)
    if not verify_sources_only:
        _validate_no_stale_wf37_artifacts(safe_out)

    eff_splits = Path(splits_dir) if splits_dir is not None else (root_p / "09_WORK_WF30" / "data_v3")
    eff_flownet = Path(flownet_ckpt) if flownet_ckpt is not None else (root_p / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl")
    eff_raft = (
        Path(raft_ckpt)
        if raft_ckpt is not None
        else (root_p / "06_CHECKPOINTS" / "flow_teachers" / "20000_raft-animerun-v2-ft_again.safetensors")
    )

    src_info = verify_wf37_sources(
        clips=valid_clips,
        data_root=root_p,
        splits_dir=eff_splits,
        flownet_ckpt=eff_flownet,
        raft_ckpt=eff_raft,
        dry_run_mock=dry_run_mock,
    )
    ps_cmds = _build_powershell_commands(
        out_dir=safe_out, splits_dir=eff_splits, flownet_ckpt=eff_flownet, raft_ckpt=eff_raft
    )

    if verify_sources_only:
        payload = {
            "schema_version": WF37_SCHEMA_VERSION,
            "mode": "verify_sources_only",
            "status": "SOURCES_VERIFIED",
            "sources": src_info,
            "powershell_commands": ps_cmds,
            "dev_unseen_frames_decoded": 0,
        }
        _atomic_write_json(safe_out / "wf37_sources_check.json", payload)
        return payload

    det_cfg = wf37_rife.configure_wf37_deterministic_fp32()
    eff_dev = "cpu" if dry_run_mock else str(device)
    dev_obj = torch.device(eff_dev)
    eff_seed, seed_source = _resolve_blind_seed(seed)

    owned_refs: List[Any] = []
    eff_bb: Any = None
    eff_raft_mdl: Any = None
    eff_lpips: Any = None

    try:
        if backbone is not None:
            eff_bb = backbone
            flownet_sha = src_info.get("flownet_sha256", "injected_mock")
        elif dry_run_mock:
            eff_bb = _MockIFNet()
            flownet_sha = "dry_run_mock"
        else:
            eff_bb, flownet_sha = wf37_rife.load_frozen_rife_v426(eff_flownet, device=eff_dev)
            owned_refs.append(eff_bb)

        # Phase 1: Pre-render parity gate across ALL clips before loading RAFT/LPIPS or writing any render/JSON
        parity_records: Dict[str, Any] = {}
        for cid in valid_clips:
            pair_a_f32: Optional[np.ndarray] = None
            pair_c_f32: Optional[np.ndarray] = None
            pk_idx: Optional[int] = None

            if decode_clip_fn is not None:
                c_tmp = decode_clip_fn(cid)
                f_f32 = [np.asarray(fr, dtype=np.float32) for fr in c_tmp["frames_f32"]]
                f_u8 = [_f32_to_u8(fr) for fr in f_f32]
                cuts_tmp, _ = _detect_hard_cuts_for_frames(f_u8)
                non_cut_tmp = [k for k, is_c in enumerate(cuts_tmp) if not is_c]
                if non_cut_tmp:
                    pk_idx = int(non_cut_tmp[0])
                    pair_a_f32 = f_f32[pk_idx]
                    pair_c_f32 = f_f32[pk_idx + 1]
                del c_tmp, f_f32, f_u8
            elif dry_run_mock:
                c_tmp = _build_synthetic_mock_clip(cid)
                f_f32 = [np.asarray(fr, dtype=np.float32) for fr in c_tmp["frames_f32"]]
                f_u8 = [_f32_to_u8(fr) for fr in f_f32]
                cuts_tmp, _ = _detect_hard_cuts_for_frames(f_u8)
                non_cut_tmp = [k for k, is_c in enumerate(cuts_tmp) if not is_c]
                if non_cut_tmp:
                    pk_idx = int(non_cut_tmp[0])
                    pair_a_f32 = f_f32[pk_idx]
                    pair_c_f32 = f_f32[pk_idx + 1]
                del c_tmp, f_f32, f_u8
            else:
                vid_abs = root_p / str(src_info["clip_sources"][cid]["video_relpath"])
                found_pair = _read_first_non_cut_pair_mp4(vid_abs)
                if found_pair is not None:
                    pair_a_f32, pair_c_f32, pk_idx = found_pair

            if pair_a_f32 is None or pair_c_f32 is None:
                parity_res: Dict[str, Any] = {
                    "passed": False,
                    "status": "TECHNICAL_INVALID",
                    "reason": "no_non_cut_pair",
                }
            else:
                t0_par = _hw3_f32_to_tensor(pair_a_f32, dev_obj)
                t1_par = _hw3_f32_to_tensor(pair_c_f32, dev_obj)
                parity_res = _run_clip_prerender_parity(
                    eff_bb,
                    t0_par,
                    t1_par,
                    wf37_rife=wf37_rife,
                    wf37_flow_cfg_cls=WF37FlowConfig,
                )
                parity_res["pair_idx"] = pk_idx
                del t0_par, t1_par
            del pair_a_f32, pair_c_f32
            parity_records[cid] = parity_res

            if not bool(parity_res.get("passed", False)):
                fail_payload = {
                    "schema_version": WF37_SCHEMA_VERSION,
                    "status": "TECHNICAL_INVALID",
                    "parity_status": "TECHNICAL_INVALID",
                    "failed_clip_id": cid,
                    "parity_records": parity_records,
                    "determinism": det_cfg,
                    "dev_unseen_frames_decoded": 0,
                }
                _atomic_write_json(safe_out / "wf37_screening_summary.json", fail_payload)
                if raise_on_technical_invalid:
                    raise RuntimeError(f"Pre-render parity gagal ({cid}): {parity_res}")
                return fail_payload

        if raft_model is not None:
            eff_raft_mdl = raft_model
        elif dry_run_mock:
            eff_raft_mdl = None
        else:
            from scripts.anime_v3.wf37_flow import load_raft_animerun_fp32

            eff_raft_mdl = load_raft_animerun_fp32(eff_raft, device=eff_dev)
            owned_refs.append(eff_raft_mdl)

        if lpips_spatial_fn is not None:
            eff_lpips = lpips_spatial_fn
        elif dry_run_mock:
            eff_lpips = lambda p, g: (np.mean(np.abs(p - g), axis=2) * 1.5).astype(np.float32)
        else:
            from scripts.diag_rife_anime_anatomy import _default_lpips_spatial_fn

            eff_lpips, lpips_refs = _default_lpips_spatial_fn(dev_obj)
            owned_refs.extend(lpips_refs)

        def _infer_pair(img0_t: Any, img1_t: Any, *, include_l2_composites: bool = True, **kwargs: Any) -> Dict[str, Any]:
            if dry_run_mock and eff_raft_mdl is None:
                _, _, hh, ww = img0_t.shape
                f01_np, f10_np = _make_mock_raft_flow_pair(int(hh), int(ww))
                return wf37_rife.run_wf37_pair(
                    eff_bb,
                    img0_t,
                    img1_t,
                    f_01_native=torch.from_numpy(f01_np).to(device=dev_obj, dtype=torch.float32),
                    f_10_native=torch.from_numpy(f10_np).to(device=dev_obj, dtype=torch.float32),
                    t=WF37_DEFAULT_TIMESTEP,
                    include_l3_clamp=True,
                    include_l2_composites=include_l2_composites,
                    include_pullback=True,
                    **kwargs,
                )
            return wf37_rife.run_wf37_pair(
                eff_bb,
                img0_t,
                img1_t,
                raft_model=eff_raft_mdl,
                t=WF37_DEFAULT_TIMESTEP,
                include_l3_clamp=True,
                include_l2_composites=include_l2_composites,
                include_pullback=True,
                **kwargs,
            )

        rng = np.random.default_rng(eff_seed)
        blind_flips: Dict[str, int] = {}
        blind_keys: Dict[str, Any] = {}
        for cid in valid_clips:
            flip_c = int(rng.integers(0, 2))
            blind_flips[cid] = flip_c
            if flip_c == 0:
                blind_keys[cid] = {"Side A": "L0", "Side B": "L3"}
            else:
                blind_keys[cid] = {"Side A": "L3", "Side B": "L0"}
        _atomic_write_json(
            safe_out / "keys" / "blind_ab_key.json",
            {
                "schema_version": WF37_SCHEMA_VERSION,
                "warning": "KUNCI RAHASIA BLIND A/B — JANGAN BUKA SEBELUM TINJAUAN VISUAL WEIWEI SELESAI",
                "seed": int(eff_seed),
                "seed_source": seed_source,
                "clips": blind_keys,
            },
        )
        clip_reports: List[Dict[str, Any]] = []

        for cid in valid_clips:
            t0_clip = time.perf_counter()
            if eff_dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(dev_obj)

            if decode_clip_fn is not None:
                clip_data = decode_clip_fn(cid)
            else:
                clip_data = _decode_real_clip_and_rows(
                    cid, source_meta=src_info["clip_sources"][cid], data_root=root_p
                )

            frames_f32: List[np.ndarray] = [np.asarray(fr, dtype=np.float32) for fr in clip_data["frames_f32"]]
            frames_u8: List[np.ndarray] = [_f32_to_u8(fr) for fr in frames_f32]
            src_fps = float(clip_data["fps"])
            gt_rows = [_normalize_gt_row(r) for r in clip_data.get("gt_rows", [])]

            cuts, cut_details = _detect_hard_cuts_for_frames(frames_u8)

            flip = blind_flips[cid]

            side_a_seq_u8: List[np.ndarray] = []
            side_b_seq_u8: List[np.ndarray] = []
            side_a_mid_map: Dict[int, np.ndarray] = {}
            side_b_mid_map: Dict[int, np.ndarray] = {}

            leak_acc = WF37LeakageAccumulator()
            res_cov_list: List[Dict[str, Any]] = []
            fb_stats_list: List[Dict[str, Any]] = []
            mid_state_whole_list: List[Dict[str, Any]] = []
            mid_state_sel_list: List[Dict[str, Any]] = []
            pb_l2_mid_list: List[Dict[str, Any]] = []
            pb_l3_mid_list: List[Dict[str, Any]] = []
            clamp_out_max_list: List[float] = []
            seam_8px_deltas: List[int] = []
            rep_mid_for_diag: Optional[Dict[str, Any]] = None
            best_sel_frac = -1.0

            for k in range(len(frames_f32) - 1):
                fa_u8 = frames_u8[k]
                side_a_seq_u8.append(fa_u8)
                side_b_seq_u8.append(fa_u8)
                if cuts[k]:
                    side_a_seq_u8.append(fa_u8)
                    side_b_seq_u8.append(fa_u8)
                    continue

                out = _infer_pair(
                    _hw3_f32_to_tensor(frames_f32[k], dev_obj),
                    _hw3_f32_to_tensor(frames_f32[k + 1], dev_obj),
                    include_l2_composites=False,
                )
                l0_hw3 = _tensor_to_hw3_f32(out["arms"]["L0"]["rgb"])
                l3_raw_hw3 = _tensor_to_hw3_f32(out["arms"]["L3"]["rgb"])
                l3_clmp_hw3 = _tensor_to_hw3_f32(out["l3_clamp"]["rgb_clamp"])
                sel_hw = _tensor_to_hw_bool(out["raft_init"]["selector_native"])
                state_hw = _tensor_to_hw_i64(out["raft_init"]["state_map_native"])
                flow_l0 = out["arms"]["L0"]["flow_final"].detach().cpu().numpy()

                l0_u8 = _f32_to_u8(l0_hw3)
                l3_u8 = _f32_to_u8(l3_raw_hw3)
                if flip == 0:
                    side_a_seq_u8.append(l0_u8)
                    side_b_seq_u8.append(l3_u8)
                    side_a_mid_map[k] = l0_u8
                    side_b_mid_map[k] = l3_u8
                else:
                    side_a_seq_u8.append(l3_u8)
                    side_b_seq_u8.append(l0_u8)
                    side_a_mid_map[k] = l3_u8
                    side_b_mid_map[k] = l0_u8

                bands = compute_selector_distance_bands_np(sel_hw)
                outside = bands["dist_px"] >= WF37_CLAMP_DILATE_PX
                if bool(np.any(outside)):
                    clamp_out_max_list.append(float(np.max(np.abs(l3_clmp_hw3[outside] - l0_hw3[outside]))))

                seam_map = compute_double_edge_map(l3_raw_hw3, l0_hw3, cfg=cfg_double_edge)
                seam_8px_deltas.append(int((seam_map & bands["ring_0_8"]).sum()))

                diff_max = np.max(np.abs(l3_raw_hw3 - l0_hw3), axis=2).astype(np.float32)
                leak_acc.update(k, diff_max, bands)
                del bands, outside, seam_map, diff_max

                res_cov_list.append(compute_residual_motion_coverage(flow_l0, sel_hw, thresh_px=16.0))
                st = dict(out["raft_init"]["stats"])
                fb_stats_list.append(st)
                mid_state_whole_list.append(compute_state_fracs_from_map(state_hw))
                mid_state_sel_list.append(compute_state_fracs_from_map(state_hw, region_mask_hw=sel_hw))
                pb_mid = out.get("pullback") or {}
                if "L2" in pb_mid:
                    pb_l2_mid_list.append(dict(pb_mid["L2"]))
                if "L3" in pb_mid:
                    pb_l3_mid_list.append(dict(pb_mid["L3"]))

                s_frac = float(st["selector_active_frac"])
                if s_frac > best_sel_frac:
                    best_sel_frac = s_frac
                    rep_mid_for_diag = {
                        "tag": f"mid{k:04d}",
                        "tiles": [
                            ("Frame A", frames_f32[k]),
                            ("L0 (RIFE)", l0_hw3),
                            ("L2 (RAFT+ref)", _tensor_to_hw3_f32(out["arms"]["L2"]["rgb"])),
                            ("L4 (No-ref)", _tensor_to_hw3_f32(out["arms"]["L4"]["rgb"])),
                            ("L3 Raw", l3_raw_hw3),
                            ("L3 Clamp", l3_clmp_hw3),
                            ("Frame C", frames_f32[k + 1]),
                        ],
                        "l3_raw": l3_raw_hw3,
                        "l3_clamp": l3_clmp_hw3,
                        "l0": l0_hw3,
                        "selector_hw": sel_hw,
                    }
                del out

            side_a_seq_u8.append(frames_u8[-1])
            side_b_seq_u8.append(frames_u8[-1])

            leakage = leak_acc.finalize(clear=True)

            ab_assets = _render_blind_ab_assets(
                clip_id=cid,
                side_a_frames_u8=side_a_seq_u8,
                side_b_frames_u8=side_b_seq_u8,
                src_fps=src_fps,
                out_dir=safe_out,
                maxdiff_crop=(leakage["max_diff_gt16_crop"] if leakage["raw_p99_gt16_alert"] else None),
                side_a_mid_map=side_a_mid_map,
                side_b_mid_map=side_b_mid_map,
            )

            # Evaluate GT triplets belonging to this clip (STRICTLY post-inference, never leaked to blind A/B)
            from scripts.diag_rife_anime_anatomy import detect_hard_cut_or_held

            frames_u8_dict = {idx: fr for idx, fr in enumerate(frames_u8)}
            gt_triplet_results: List[Dict[str, Any]] = []
            gt_clamp_belts: List[Dict[str, Any]] = []
            gt_diag_panels: List[Dict[str, str]] = []
            after_review_diag_panels: List[Dict[str, str]] = []
            skipped_gt_cuts: List[str] = []
            gt_stats_list: List[Dict[str, Any]] = []
            gt_state_whole_list: List[Dict[str, Any]] = []
            gt_state_sel_list: List[Dict[str, Any]] = []
            gt_pb_l2_list: List[Dict[str, Any]] = []
            gt_pb_l3_list: List[Dict[str, Any]] = []

            for grow in gt_rows:
                ia, ib, ic = int(grow["idx_A"]), int(grow["idx_B"]), int(grow["idx_C"])
                tid = str(grow["triplet_id"])
                hc_info = detect_hard_cut_or_held(
                    frames_f32[ia],
                    frames_f32[ib],
                    frames_f32[ic],
                    adjacent_frames_u8=frames_u8_dict,
                    idx_a=ia,
                    idx_c=ic,
                )
                if bool(hc_info.get("is_hard_cut_or_held", False)):
                    skipped_gt_cuts.append(tid)
                    continue

                out_gt = _infer_pair(_hw3_f32_to_tensor(frames_f32[ia], dev_obj), _hw3_f32_to_tensor(frames_f32[ic], dev_obj))
                l0_g = _tensor_to_hw3_f32(out_gt["arms"]["L0"]["rgb"])
                l2_g = _tensor_to_hw3_f32(out_gt["arms"]["L2"]["rgb"])
                l3_g = _tensor_to_hw3_f32(out_gt["arms"]["L3"]["rgb"])
                l4_g = _tensor_to_hw3_f32(out_gt["arms"]["L4"]["rgb"])
                l3c_g = _tensor_to_hw3_f32(out_gt["l3_clamp"]["rgb_clamp"])
                sel_g = _tensor_to_hw_bool(out_gt["raft_init"]["selector_native"])
                state_g = _tensor_to_hw_i64(out_gt["raft_init"]["state_map_native"])
                gt_g = frames_f32[ib]

                gt_st = dict(out_gt["raft_init"]["stats"])
                gt_sw = compute_state_fracs_from_map(state_g)
                gt_ss = compute_state_fracs_from_map(state_g, region_mask_hw=sel_g)
                gt_pb = {k_arm: dict(v_pb) for k_arm, v_pb in (out_gt.get("pullback") or {}).items()}
                gt_stats_list.append(gt_st)
                gt_state_whole_list.append(gt_sw)
                gt_state_sel_list.append(gt_ss)
                if "L2" in gt_pb:
                    gt_pb_l2_list.append(gt_pb["L2"])
                if "L3" in gt_pb:
                    gt_pb_l3_list.append(gt_pb["L3"])

                t_m = evaluate_gt_triplet_metrics(l0_g, l3_g, gt_g, sel_g, eff_lpips, cfg=cfg_double_edge)
                t_m["triplet_id"] = tid
                t_m["fb_raft_stats"] = {
                    "fb_valid_0_frac": float(gt_st["fb_valid_0_frac"]),
                    "fb_valid_1_frac": float(gt_st["fb_valid_1_frac"]),
                    "valid_raft_frac": float(gt_st["valid_raft_frac"]),
                    "selector_active_frac": float(gt_st["selector_active_frac"]),
                    "conflict_frac": float(gt_st["conflict_frac"]),
                    "state_fracs_whole_frame": gt_sw,
                    "state_fracs_selector_active": gt_ss,
                }
                t_m["pullback"] = gt_pb
                gt_triplet_results.append(t_m)

                cb_m = evaluate_clamp_belts_metrics(
                    l0_g, l3_g, l3c_g, gt_g, sel_g, eff_lpips, dilate_px=WF37_CLAMP_DILATE_PX, cfg=cfg_double_edge
                )
                cb_m["triplet_id"] = tid
                gt_clamp_belts.append(cb_m)

                l2c = out_gt.get("l2_composites") or {}
                tiles_gt: List[Tuple[str, np.ndarray]] = [
                    ("GT", gt_g),
                    ("L0 (RIFE)", l0_g),
                    ("L3 Raw", l3_g),
                    ("L3 Clamp", l3c_g),
                    ("L2 (RAFT+ref)", l2_g),
                    ("L4 (No-ref)", l4_g),
                ]
                for ck in ("flow_init_mask_init", "flow_init_mask_final", "flow_final_mask_init"):
                    if ck in l2c:
                        tiles_gt.append((f"L2:{ck}", _tensor_to_hw3_f32(l2c[ck])))
                gt_diag_panels.append(
                    _render_diagnostic_panels(
                        clip_id=cid,
                        tag=tid,
                        out_dir=safe_out,
                        tiles=tiles_gt,
                        l3_raw=l3_g,
                        l3_clamp=l3c_g,
                        l0=l0_g,
                        selector_hw=sel_g,
                    )
                )
                del out_gt

            if not gt_diag_panels and rep_mid_for_diag is not None:
                after_review_diag_panels.append(
                    _render_diagnostic_panels(
                        clip_id=cid,
                        tag=rep_mid_for_diag["tag"],
                        out_dir=safe_out,
                        tiles=rep_mid_for_diag["tiles"],
                        l3_raw=rep_mid_for_diag["l3_raw"],
                        l3_clamp=rep_mid_for_diag["l3_clamp"],
                        l0=rep_mid_for_diag["l0"],
                        selector_hw=rep_mid_for_diag["selector_hw"],
                        diag_subdir="diagnostics_after_review",
                    )
                )

            gt_agg = aggregate_clip_gt_metrics(gt_triplet_results)
            res_den = sum(int(rc["denom"]) for rc in res_cov_list)
            res_num = sum(int(rc["numer"]) for rc in res_cov_list)
            res_cov_agg = float(res_num / res_den) if res_den > 0 else None

            mid_fb_summary, mid_pullback = _summarize_fb_and_pullback(
                fb_stats_list,
                mid_state_whole_list,
                mid_state_sel_list,
                pb_l2_mid_list,
                pb_l3_mid_list,
                count_key="n_non_cut_midpoints",
            )
            gt_fb_summary, gt_pullback = _summarize_fb_and_pullback(
                gt_stats_list,
                gt_state_whole_list,
                gt_state_sel_list,
                gt_pb_l2_list,
                gt_pb_l3_list,
                count_key="n_evaluable_gt_triplets",
            )

            peak_vram_mib = (
                float(torch.cuda.max_memory_reserved(dev_obj) / (1024.0 * 1024.0))
                if eff_dev.startswith("cuda") and torch.cuda.is_available()
                else 0.0
            )
            elapsed_sec = float(time.perf_counter() - t0_clip)

            clamp_identity_ok = all(x <= 1e-6 for x in clamp_out_max_list) and all(
                c["clamp_outside_identity_ok"] for c in gt_clamp_belts
            )
            clamp_safe_raw_alert = bool(leakage["raw_p99_gt16_alert"] and clamp_identity_ok)

            clip_report: Dict[str, Any] = {
                "schema_version": WF37_SCHEMA_VERSION,
                "clip_id": cid,
                "source_fps": src_fps,
                "fps_1x": ab_assets["fps_1x"],
                "fps_025x": ab_assets["fps_025x"],
                "n_frames": len(frames_f32),
                "hard_cut_boundaries": [k for k, c in enumerate(cuts) if c],
                "hard_cut_details": cut_details,
                "elapsed_sec": elapsed_sec,
                "peak_vram_mib": peak_vram_mib,
                "fb_raft_summary": mid_fb_summary,
                "pullback": mid_pullback,
                "gt_fb_raft_summary": gt_fb_summary,
                "gt_pullback": gt_pullback,
                "residual_motion_ge16px": {
                    "numer": res_num,
                    "denom": res_den,
                    "coverage": res_cov_agg,
                    "low_coverage": bool(res_cov_agg is not None and res_cov_agg < 0.05),
                    "limitation_note": res_cov_list[0]["limitation_note"] if res_cov_list else "",
                },
                "midpoint_seam_8px_spurious_edge_sum": int(sum(seam_8px_deltas)),
                "clamp_outside_max_abs_diff": float(max(clamp_out_max_list)) if clamp_out_max_list else 0.0,
                "clamp_outside_identity_ok": clamp_identity_ok,
                "raw_p99_warning_even_if_clamp_safe": clamp_safe_raw_alert,
                "leakage": leakage,
                "evaluable_gt_count": gt_agg["evaluable_gt_count"],
                "skipped_gt_cut_or_held": skipped_gt_cuts,
                "nonzero_damaged_strict_inj": gt_agg["nonzero_damaged_strict_inj"],
                "damaged_strict": gt_agg["damaged_strict"],
                "guards": gt_agg["guards"],
                "gt_triplets": gt_triplet_results,
                "clamp_belts_gt": gt_clamp_belts,
                "blind_ab_assets": ab_assets,
                "diagnostic_panels": gt_diag_panels,
                "diagnostic_panels_after_review": after_review_diag_panels,
            }
            _atomic_write_json(safe_out / f"clip_{cid}.json", clip_report)
            clip_reports.append(clip_report)
            del clip_data, frames_f32, frames_u8, side_a_seq_u8, side_b_seq_u8, side_a_mid_map, side_b_mid_map
            if eff_dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

        screening = evaluate_wf37_screening(clip_reports, parity_ok=True)
        summary = {
            "schema_version": WF37_SCHEMA_VERSION,
            "status": screening["decision"],
            "parity_status": "VALID",
            "parity_records": parity_records,
            "determinism": det_cfg,
            "double_edge_config": cfg_double_edge.to_dict(),
            "line_f1_aggregation": WF37_LINE_F1_AGGREGATION,
            "flownet_sha256": flownet_sha,
            "frozen_code_sha256": src_info["frozen_code_sha256"],
            "dev_unseen_frames_decoded": 0,
            "screening": screening,
            "clips": {
                r["clip_id"]: {
                    "evaluable_gt_count": r["evaluable_gt_count"],
                    "nonzero_damaged_strict_inj": r["nonzero_damaged_strict_inj"],
                    "guards": r["guards"],
                    "damaged_strict": r["damaged_strict"],
                    "fb_raft_summary": r["fb_raft_summary"],
                    "pullback": r["pullback"],
                    "gt_pullback": r["gt_pullback"],
                    "p99_gt16": r["leakage"]["p99_gt16"],
                    "raw_p99_gt16_alert": r["leakage"]["raw_p99_gt16_alert"],
                    "raw_p99_warning_even_if_clamp_safe": r["raw_p99_warning_even_if_clamp_safe"],
                    "elapsed_sec": r["elapsed_sec"],
                    "peak_vram_mib": r["peak_vram_mib"],
                }
                for r in clip_reports
            },
            "powershell_commands": ps_cmds,
        }
        _atomic_write_json(safe_out / "wf37_screening_summary.json", summary)

        md_lines = [
            "# WF #37 Screening Report (L0 RIFE vs L3 RAFT+RIFE)",
            f"- Decision: **{screening['decision']}**",
            f"- Parity status: **VALID** (`max_abs <= 1e-6`, `dev_unseen_frames_decoded=0`)",
            f"- Double-edge config: `{cfg_double_edge.to_dict()}`",
            f"- LineF1 aggregation: `{WF37_LINE_F1_AGGREGATION}`",
            "",
            "## Perintah PowerShell Weiwei",
            f"- Cek sumber sebelum inferensi:\n```powershell\n{ps_cmds['verify_sources_only']}\n```",
            f"- Jalankan inferensi & render GPU:\n```powershell\n{ps_cmds['run_gpu_inference']}\n```",
        ]
        _atomic_write_text(safe_out / "WF37_SCREENING_REPORT.md", "\n".join(md_lines) + "\n")
        return summary
    finally:
        owned_refs.clear()
        eff_lpips = None
        eff_raft_mdl = None
        if backbone is None:
            eff_bb = None
        gc.collect()
        if eff_dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="WF #37 JJK screening inference, blind A/B render, diagnostics, and per-ring guard evaluation."
    )
    ap.add_argument("--clips", nargs="+", default=list(ALLOWED_WF37_CLIPS))
    ap.add_argument("--out-dir", type=str, default=str(WF37_DEFAULT_OUT_DIR))
    ap.add_argument("--data-root", type=str, default=str(REPO_ROOT))
    ap.add_argument("--splits-dir", type=str, default=str(WF37_DEFAULT_SPLITS_DIR))
    ap.add_argument("--flownet-ckpt", type=str, default=str(WF37_DEFAULT_FLOWNET_CKPT))
    ap.add_argument("--raft-ckpt", type=str, default=str(WF37_DEFAULT_RAFT_CKPT))
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--verify-sources-only", action="store_true")
    ap.add_argument("--dry-run-mock", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    res = run_wf37_eval_and_render(
        clips=args.clips,
        out_dir=args.out_dir,
        data_root=args.data_root,
        splits_dir=args.splits_dir,
        flownet_ckpt=args.flownet_ckpt,
        raft_ckpt=args.raft_ckpt,
        device=args.device,
        seed=(int(args.seed) if args.seed is not None else None),
        dry_run_mock=bool(args.dry_run_mock),
        verify_sources_only=bool(args.verify_sources_only),
        raise_on_technical_invalid=True,
    )
    print(json.dumps({"status": res["status"], "dev_unseen_frames_decoded": res["dev_unseen_frames_decoded"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
