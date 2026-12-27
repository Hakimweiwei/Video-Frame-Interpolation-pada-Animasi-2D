"""Skrip visualisasi read-only WF #26 Rev 3: panel 3x3 (1920x1080), zoom 512x512 area rusak terpadat, video ping-pong 2x2, & frame 1080p.

Aturan wajib:
- 0 edit pada berkas produksi/beku/hasil WF #26 eksisting.
- Lazy import `torch` (`torch_on_import = False`).
- 0 statement `assert` di kode produksi.
- Guard keras menolak output ke `wf26_precheck_multiscale_v4*` / direktori beku serta menolak klip G2/Val/Test.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.precheck_v3.data_and_models import (
    DEFAULT_DATA_ROOT,
    _write_json_atomic,
    assert_sterile_dev_rows,
)
from scripts.precheck_v4.multiscale_arms import (
    build_precheck_v4_models,
    run_multiscale_arms_on_sample,
)
from scripts.precheck_v4.oracle_and_stats import (
    ORACLE_DECISION_BLOCK_SIZE,
    ORACLE_ROLLBACK_MAX_ROUNDS,
    build_standard_oracle_pools,
    evaluate_multiway_oracle_proxy,
)

# --------------------------------------------------------------------------- Konstanta Publik

DEFAULT_CLIPS: Tuple[str, ...] = (
    "CLIP_4414",
    "CLIP_4359",
    "CLIP_5299",
    "CLIP_3559",
    "CLIP_4230",
)
DEFAULT_MANIFEST_REL: Path = Path("07_EVAL_RESULTS/wf26_precheck_multiscale_v4/dev56_locked_manifest.csv")
DEFAULT_METRICS_CSV_REL: Path = Path("07_EVAL_RESULTS/wf26_precheck_multiscale_v4/precheck_v4_per_sample.csv")
DEFAULT_OUT_DIR_REL: Path = Path("07_EVAL_RESULTS/wf26_visual_panels")

PANEL_3X3_ORDER: Tuple[Tuple[str, str], ...] = (
    ("img_a", "Img A"),
    ("img_c", "Img C"),
    ("gt", "GT"),
    ("base_s10", "base_s10"),
    ("C4b", "C4b"),
    ("s05", "s05"),
    ("C5_b17", "C5_b17"),
    ("C3_C4b_b17", "C3_C4b_b17"),
    ("D_onesided", "D_onesided"),
)

ZOOM_2X3_ORDER: Tuple[Tuple[str, str], ...] = (
    ("gt", "GT"),
    ("base_s10", "base_s10"),
    ("C4b", "C4b"),
    ("C5_b17", "C5_b17"),
    ("C3_C4b_b17", "C3_C4b_b17"),
    ("D_onesided", "D_onesided"),
)

MOTION_2X2_ORDER: Tuple[Tuple[str, str], ...] = (
    ("gt", "GT"),
    ("base_s10", "base_s10"),
    ("C4b", "C4b"),
    ("C3_C4b_b17", "C3_C4b_b17"),
)

_FORBIDDEN_OUT_PREFIXES: Tuple[str, ...] = (
    "wf26_precheck_multiscale_v4",
    "wf25_precheck_flow_corr_v3",
    "m1_diag_anatomy_80",
    "stage_c2_rife_ablation",
    "02_",
    "05_",
    "06_",
)
_FORBIDDEN_OUT_EXACT: Tuple[str, ...] = (
    "model",
    "scripts",
    "tests",
    "val",
    "test",
    "val_1080p",
    "test_1080p",
    "val_v3_clean",
    "test_v3_clean",
)


# --------------------------------------------------------------------------- Guard Keamanan & Loader Manifest/Metrik


def assert_safe_visual_output_dir(out_dir: Path, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
    """Tolak keras output ke `wf26_precheck_multiscale_v4*`, direktori beku/produksi, atau path traversal `..`."""
    raw_str = str(out_dir)
    if ".." in Path(raw_str).parts:
        raise ValueError(f"Path traversal '..' terlarang pada --out-dir: {out_dir}")

    out_p = Path(out_dir)
    if not out_p.is_absolute():
        out_p = Path(data_root) / out_p
    resolved = out_p.resolve()
    root_resolved = Path(data_root).resolve()

    if resolved == root_resolved:
        raise ValueError(f"--out-dir tidak boleh sama dengan data_root: {resolved}")

    # Cek seluruh komponen path (terutama di bawah data_root)
    try:
        rel_parts = [p.lower() for p in resolved.relative_to(root_resolved).parts]
    except ValueError:
        rel_parts = [p.lower() for p in resolved.parts]

    for part in rel_parts:
        if part in _FORBIDDEN_OUT_EXACT:
            raise ValueError(f"--out-dir mengarah ke direktori terlarang/beku ({part!r}): {resolved}")
        for pref in _FORBIDDEN_OUT_PREFIXES:
            if part.startswith(pref):
                raise ValueError(f"--out-dir mengarah ke direktori hasil/beku ({pref!r}): {resolved}")

    return resolved


def load_manifest_rows_for_clips(
    manifest_csv: Path,
    clip_ids: Sequence[str],
) -> List[Dict[str, str]]:
    """Muat baris manifest untuk `clip_ids` yang diminta, validasi sterilitas (tolak G2/Val/Test)."""
    p = Path(manifest_csv)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest tidak ditemukan: {p}")

    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        all_rows = [{str(k).lstrip("\ufeff"): ("" if v is None else str(v)) for k, v in r.items() if k is not None} for r in reader]

    by_clip: Dict[str, Dict[str, str]] = {}
    for row in all_rows:
        cid = str(row.get("clip_id", "")).strip()
        if cid and cid not in by_clip:
            by_clip[cid] = row

    want = [str(c).strip() for c in clip_ids if str(c).strip()]
    if not want:
        raise ValueError("Daftar --clips tidak boleh kosong.")

    selected: List[Dict[str, str]] = []
    missing: List[str] = []
    for cid in want:
        if cid not in by_clip:
            missing.append(cid)
        else:
            selected.append(dict(by_clip[cid]))

    if missing:
        raise ValueError(f"clip_id tidak ditemukan di manifest {p}: {missing}")

    # Tolak keras G2 (FATE_GROUP/GOD_OF_HIGH_SCHOOL/VIVY), Val, Test, traversal
    assert_sterile_dev_rows(selected, strict_reject_g2=True)
    return selected


def load_metrics_overlay_lookup(metrics_csv: Optional[Path]) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Muat lookup opsional `(clip_id, variant) -> {recovery_all_damaged, delta_lpips_clean, line_f1_1px}`."""
    if metrics_csv is None:
        return {}
    p = Path(metrics_csv)
    if not p.is_file():
        return {}

    lookup: Dict[Tuple[str, str], Dict[str, float]] = {}
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cid = str(row.get("clip_id", "")).strip()
            var = str(row.get("variant", "")).strip()
            if not cid or not var:
                continue
            entry: Dict[str, float] = {}
            for key in ("recovery_all_damaged", "delta_lpips_clean", "line_f1_1px"):
                raw = str(row.get(key, "")).strip()
                if raw:
                    try:
                        val = float(raw)
                        if math.isfinite(val):
                            entry[key] = val
                    except ValueError:
                        pass
            lookup[(cid, var)] = entry
    return lookup


# --------------------------------------------------------------------------- Utilitas Citra, Zoom Terpadat, & Video


def _f32_to_u8(img_hw3: np.ndarray) -> np.ndarray:
    arr = np.asarray(img_hw3, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)


def find_densest_damaged_crop_box(
    damaged_mask: np.ndarray,
    crop_size: int = 512,
) -> Tuple[int, int, int]:
    """Temukan kotak persegi `(x0, y0, size)` dengan jumlah piksel `damaged_mask == True` terbanyak via integral image."""
    mask = np.asarray(damaged_mask, dtype=bool)
    h, w = mask.shape
    size = max(1, min(int(crop_size), h, w))
    if size == h and size == w:
        return 0, 0, size

    if not np.any(mask):
        return max(0, (w - size) // 2), max(0, (h - size) // 2), size

    integ = np.pad(mask.astype(np.int32), ((1, 0), (1, 0)), mode="constant", constant_values=0)
    integ = np.cumsum(np.cumsum(integ, axis=0), axis=1)
    win_sums = (
        integ[size : h + 1, size : w + 1]
        - integ[0 : h - size + 1, size : w + 1]
        - integ[size : h + 1, 0 : w - size + 1]
        + integ[0 : h - size + 1, 0 : w - size + 1]
    )
    flat_idx = int(np.argmax(win_sums))
    best_y, best_x = divmod(flat_idx, win_sums.shape[1])
    return int(best_x), int(best_y), int(size)


def _format_tile_label(
    base_title: str,
    clip_id: str,
    variant_key: str,
    metrics_lookup: Mapping[Tuple[str, str], Mapping[str, float]],
) -> str:
    m = metrics_lookup.get((clip_id, variant_key))
    if not m:
        return base_title
    parts: List[str] = [base_title]
    if "recovery_all_damaged" in m and variant_key != "base_s10":
        parts.append(f"Rec {m['recovery_all_damaged'] * 100.0:.1f}%")
    if "delta_lpips_clean" in m and variant_key != "base_s10":
        parts.append(f"dCln {m['delta_lpips_clean']:+.4f}")
    if "line_f1_1px" in m:
        parts.append(f"F1 {m['line_f1_1px']:.3f}")
    return " | ".join(parts)


def _draw_labeled_tile(
    img_u8: np.ndarray,
    tile_w: int,
    tile_h: int,
    label: str,
    header_h: int = 26,
) -> Image.Image:
    pil_src = Image.fromarray(img_u8, mode="RGB")
    if pil_src.size != (tile_w, tile_h):
        pil_src = pil_src.resize((tile_w, tile_h), Image.BILINEAR)
    draw = ImageDraw.Draw(pil_src)
    draw.rectangle([0, 0, tile_w, header_h], fill=(16, 16, 20))
    draw.text((8, 6), label, fill=(245, 245, 245))
    return pil_src


def render_panel_3x3_1080p(
    images_by_key: Mapping[str, np.ndarray],
    clip_id: str,
    metrics_lookup: Mapping[Tuple[str, str], Mapping[str, float]],
    out_path: Path,
) -> Path:
    """Render panel 3x3 tepat berukuran 1920x1080 (ubin 640x360) dengan label metrik."""
    tile_w, tile_h = 640, 360
    canvas = Image.new("RGB", (tile_w * 3, tile_h * 3), (10, 10, 12))
    for idx, (key, title) in enumerate(PANEL_3X3_ORDER):
        r, c = divmod(idx, 3)
        label = _format_tile_label(title, clip_id, key, metrics_lookup)
        tile = _draw_labeled_tile(_f32_to_u8(images_by_key[key]), tile_w, tile_h, label, header_h=26)
        canvas.paste(tile, (c * tile_w, r * tile_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))
    return out_path


def render_zoom512_2x3(
    images_by_key: Mapping[str, np.ndarray],
    crop_box: Tuple[int, int, int],
    clip_id: str,
    metrics_lookup: Mapping[Tuple[str, str], Mapping[str, float]],
    out_path: Path,
) -> Path:
    """Render crop 1:1 512x512 (2x3) di pusat area rusak terpadat."""
    x0, y0, size = crop_box
    header_h = 28
    tile_w = size
    tile_h = size + header_h
    canvas = Image.new("RGB", (tile_w * 3, tile_h * 2), (10, 10, 12))
    for idx, (key, title) in enumerate(ZOOM_2X3_ORDER):
        r, c = divmod(idx, 3)
        img_u8 = _f32_to_u8(images_by_key[key])
        crop_u8 = img_u8[y0 : y0 + size, x0 : x0 + size]
        tile = Image.new("RGB", (tile_w, tile_h), (16, 16, 20))
        draw = ImageDraw.Draw(tile)
        lbl = _format_tile_label(title, clip_id, key, metrics_lookup)
        if idx == 0:
            lbl = f"{lbl} [{x0},{y0} {size}px]"
        draw.text((8, 6), lbl, fill=(245, 245, 245))
        tile.paste(Image.fromarray(crop_u8, mode="RGB"), (0, header_h))
        canvas.paste(tile, (c * tile_w, r * tile_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))
    return out_path


def _compose_motion_2x2_frame(
    frames_4: Sequence[Tuple[str, np.ndarray]],
    step_tag: str,
    tile_w: int = 640,
    tile_h: int = 360,
) -> np.ndarray:
    canvas = Image.new("RGB", (tile_w * 2, tile_h * 2), (10, 10, 12))
    for idx, (title, img_f32) in enumerate(frames_4):
        r, c = divmod(idx, 2)
        tile = _draw_labeled_tile(_f32_to_u8(img_f32), tile_w, tile_h, f"{title} [{step_tag}]", header_h=26)
        canvas.paste(tile, (c * tile_w, r * tile_h))
    return np.asarray(canvas, dtype=np.uint8)


def render_motion_pingpong(
    images_by_key: Mapping[str, np.ndarray],
    out_mp4_path: Path,
    *,
    fps: int = 4,
    n_cycles: int = 4,
    tile_hw: Tuple[int, int] = (360, 640),
) -> Tuple[Path, str]:
    """Render video ping-pong 2x2 (`A -> pred -> C -> pred`, 4 fps, 4 siklus) ke `.mp4` (fallback `.gif` via imageio)."""
    th, tw = int(tile_hw[0]), int(tile_hw[1])
    img_a = images_by_key["img_a"]
    img_c = images_by_key["img_c"]

    frame_a = _compose_motion_2x2_frame([(title, img_a) for _, title in MOTION_2X2_ORDER], "A", tile_w=tw, tile_h=th)
    frame_mid = _compose_motion_2x2_frame(
        [(title, images_by_key[key]) for key, title in MOTION_2X2_ORDER], "pred", tile_w=tw, tile_h=th
    )
    frame_c = _compose_motion_2x2_frame([(title, img_c) for _, title in MOTION_2X2_ORDER], "C", tile_w=tw, tile_h=th)

    cycle_frames = [frame_a, frame_mid, frame_c, frame_mid]
    all_frames = cycle_frames * max(1, int(n_cycles))

    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    # 1) Coba tulis MP4 via OpenCV (mp4v)
    try:
        import cv2

        fh, fw = all_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_mp4_path), fourcc, float(fps), (fw, fh))
        if writer.isOpened():
            for fr in all_frames:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            writer.release()
            if out_mp4_path.is_file() and out_mp4_path.stat().st_size > 0:
                return out_mp4_path, "mp4"
        else:
            writer.release()
    except Exception:
        pass

    if out_mp4_path.exists():
        try:
            out_mp4_path.unlink()
        except OSError:
            pass

    # 2) Fallback GIF via imageio (duration dalam ms per frame)
    gif_path = out_mp4_path.with_suffix(".gif")
    import imageio.v2 as imageio

    imageio.mimsave(str(gif_path), all_frames, duration=1000.0 / float(max(1, int(fps))), loop=0)
    return gif_path, "gif"


# --------------------------------------------------------------------------- Pipeline Utama Render Visual


def render_wf26_visual_panels(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    manifest_csv: Optional[Path] = None,
    metrics_csv: Optional[Path] = None,
    clip_ids: Sequence[str] = DEFAULT_CLIPS,
    out_dir: Optional[Path] = None,
    device: str = "cpu",
    dry_run_mock: bool = False,
    build_models_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    run_arms_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Jalankan render panel visual WF #26 untuk daftar klip yang diminta secara streaming 1 klip/waktu."""
    t0_all = time.perf_counter()
    root_p = Path(data_root)
    manifest_p = Path(manifest_csv) if manifest_csv is not None else (root_p / DEFAULT_MANIFEST_REL)
    metrics_p = Path(metrics_csv) if metrics_csv is not None else (root_p / DEFAULT_METRICS_CSV_REL)
    safe_out_dir = assert_safe_visual_output_dir(
        Path(out_dir) if out_dir is not None else (root_p / DEFAULT_OUT_DIR_REL),
        data_root=root_p,
    )

    selected_rows = load_manifest_rows_for_clips(manifest_p, clip_ids)
    metrics_lookup = load_metrics_overlay_lookup(metrics_p)

    safe_out_dir.mkdir(parents=True, exist_ok=True)
    frames_root = safe_out_dir / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    models_builder = build_models_fn or build_precheck_v4_models
    arms_runner = run_arms_fn or run_multiscale_arms_on_sample

    eff_device = "cpu" if dry_run_mock else str(device)
    models = models_builder(data_root=root_p, device=eff_device, dry_run_mock=bool(dry_run_mock))
    lpips_fn = models["lpips_spatial_fn"]

    clip_summaries: List[Dict[str, Any]] = []
    for row in selected_rows:
        t0_clip = time.perf_counter()
        cid = str(row["clip_id"]).strip()
        sample_out = arms_runner(row, models, data_root=root_p, dry_run_mock=bool(dry_run_mock))

        gt = sample_out["gt"]
        branches = sample_out["branches"]
        base_s10 = sample_out["base_s10"]
        base_lpips_map = sample_out["base_lpips_map"]
        pools = build_standard_oracle_pools(sample_out)

        # Hitung peta LPIPS kandidat 1x untuk pool C5 dan C3_C4b
        precomp_lmaps: Dict[str, np.ndarray] = {"base_s10": base_lpips_map}
        comp_cache: Dict[bytes, np.ndarray] = {}
        for pool_key in ("C5", "C3_C4b"):
            for cand_name, cand_img in pools[pool_key]:
                if cand_name not in precomp_lmaps:
                    precomp_lmaps[cand_name] = np.asarray(lpips_fn(cand_img, gt), dtype=np.float32)

        c5_oracle = evaluate_multiway_oracle_proxy(
            pools["C5"],
            gt,
            block_size=ORACLE_DECISION_BLOCK_SIZE,
            lpips_spatial_fn=lpips_fn,
            precomputed_lpips_maps=precomp_lmaps,
            composite_lpips_cache=comp_cache,
            max_rollback_rounds=ORACLE_ROLLBACK_MAX_ROUNDS,
            return_pass_diagnostics=False,
        )
        c3_c4b_oracle = evaluate_multiway_oracle_proxy(
            pools["C3_C4b"],
            gt,
            block_size=ORACLE_DECISION_BLOCK_SIZE,
            lpips_spatial_fn=lpips_fn,
            precomputed_lpips_maps=precomp_lmaps,
            composite_lpips_cache=comp_cache,
            max_rollback_rounds=ORACLE_ROLLBACK_MAX_ROUNDS,
            return_pass_diagnostics=False,
        )

        images_by_key: Dict[str, np.ndarray] = {
            "img_a": sample_out["img_a"],
            "img_c": sample_out["img_c"],
            "gt": gt,
            "base_s10": base_s10,
            "C4b": branches["C4b"]["pred"],
            "s05": branches["s05"]["pred"],
            "C5_b17": c5_oracle["pred"],
            "C3_C4b_b17": c3_c4b_oracle["pred"],
            "D_onesided": sample_out["d_onesided"]["pred"],
        }

        # 1) Simpan frame penuh 1080p (atau native mock) di frames/{clip}/*.png
        clip_frames_dir = frames_root / cid
        clip_frames_dir.mkdir(parents=True, exist_ok=True)
        frame_files: Dict[str, str] = {}
        for key, _ in PANEL_3X3_ORDER:
            fp = clip_frames_dir / f"{key}.png"
            Image.fromarray(_f32_to_u8(images_by_key[key]), mode="RGB").save(str(fp))
            frame_files[key] = str(fp)

        # 2) Panel 3x3 (1920x1080)
        panel_path = render_panel_3x3_1080p(
            images_by_key, cid, metrics_lookup, safe_out_dir / f"panel_3x3_{cid}.png"
        )

        # 3) Zoom 512x512 (2x3) di pusat damaged_mask terpadat
        crop_box = find_densest_damaged_crop_box(sample_out["damaged_mask"], crop_size=512)
        zoom_path = render_zoom512_2x3(
            images_by_key, crop_box, cid, metrics_lookup, safe_out_dir / f"zoom512_{cid}.png"
        )

        # 4) Video ping-pong 2x2 (4 fps, 4 siklus; fallback GIF)
        motion_tile_hw = (128, 128) if dry_run_mock else (360, 640)
        motion_path, motion_format = render_motion_pingpong(
            images_by_key,
            safe_out_dir / f"motion_{cid}.mp4",
            fps=4,
            n_cycles=4,
            tile_hw=motion_tile_hw,
        )

        elapsed_clip = float(time.perf_counter() - t0_clip)
        clip_summaries.append(
            {
                "clip_id": cid,
                "triplet_id": str(sample_out["triplet_id"]),
                "series": str(sample_out["series"]),
                "dev_split": str(sample_out["dev_split"]),
                "motion_bucket": str(sample_out["motion_bucket"]),
                "motion_mag_px": float(sample_out["motion_mag_px"]),
                "zoom512_box_xy_size": [int(crop_box[0]), int(crop_box[1]), int(crop_box[2])],
                "panel_3x3_path": str(panel_path),
                "zoom512_path": str(zoom_path),
                "motion_path": str(motion_path),
                "motion_format": motion_format,
                "frames_dir": str(clip_frames_dir),
                "frame_files": frame_files,
                "c5_rollback_rate_of_nonbase": float(c5_oracle["rollback_rate_of_nonbase"]),
                "c3_c4b_rollback_rate_of_nonbase": float(c3_c4b_oracle["rollback_rate_of_nonbase"]),
                "elapsed_sec": elapsed_clip,
            }
        )

        # Bersihkan array besar per klip (streaming O(1) RAM)
        del sample_out, pools, precomp_lmaps, comp_cache, c5_oracle, c3_c4b_oracle, images_by_key
        gc.collect()
        if not dry_run_mock and eff_device.startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = {
        "dry_run_mock": bool(dry_run_mock),
        "device": eff_device,
        "data_root": str(root_p),
        "manifest_csv": str(manifest_p),
        "metrics_csv": str(metrics_p) if metrics_p.is_file() else None,
        "out_dir": str(safe_out_dir),
        "n_clips_rendered": len(clip_summaries),
        "total_elapsed_sec": float(time.perf_counter() - t0_all),
        "clips": clip_summaries,
    }
    summary_path = _write_json_atomic(summary, safe_out_dir / "render_summary.json")
    summary["summary_path"] = str(summary_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render panel visual & video ping-pong WF #26 Rev 3 (read-only).")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Root repo VFI Animasi 2D.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path dev56_locked_manifest.csv.")
    parser.add_argument("--metrics-csv", type=Path, default=None, help="Path precheck_v4_per_sample.csv (opsional).")
    parser.add_argument(
        "--clips",
        type=str,
        default=",".join(DEFAULT_CLIPS),
        help="Daftar clip_id dipisahkan koma.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Direktori output visual (default: 07_EVAL_RESULTS/wf26_visual_panels).")
    parser.add_argument("--device", type=str, default="cuda", choices=("cuda", "cpu"), help="Device inferensi.")
    parser.add_argument("--dry-run-mock", action="store_true", help="Mode CPU mock deterministik tanpa checkpoint.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    clip_list = [c.strip() for c in str(args.clips).split(",") if c.strip()]
    summary = render_wf26_visual_panels(
        data_root=args.data_root,
        manifest_csv=args.manifest,
        metrics_csv=args.metrics_csv,
        clip_ids=clip_list,
        out_dir=args.out_dir,
        device=args.device,
        dry_run_mock=bool(args.dry_run_mock),
    )
    print(
        f"Render selesai: {summary['n_clips_rendered']} klip -> {summary['out_dir']} "
        f"({summary['total_elapsed_sec']:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
