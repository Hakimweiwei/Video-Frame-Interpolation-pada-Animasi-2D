import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config
from model.RIFE_HDv3 import Model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pad_to_multiple(img_tensor: torch.Tensor, factor: int = config.PAD_FACTOR):
    """Pad tensor (B, C, H, W) ke kelipatan factor; mengembalikan (padded, orig_h, orig_w)."""
    return config.pad_tensor_to_factor(img_tensor, factor=factor)


def make_gaussian_weight(h: int, w: int, dev: torch.device, base_weight: float = 0.05) -> torch.Tensor:
    y = torch.linspace(-1, 1, h, device=dev)
    x = torch.linspace(-1, 1, w, device=dev)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    gaussian = torch.exp(-(xx ** 2 + yy ** 2) / 2.0)
    weight = base_weight + (1.0 - base_weight) * gaussian
    return weight.unsqueeze(0).unsqueeze(0)


def tiled_inference(
    model: Model,
    frameA: torch.Tensor,
    frameC: torch.Tensor,
    tile_size: int = 960,
    overlap: int = 64,
    align_to: int = config.PAD_FACTOR,
    timestep: float = 0.5,
) -> torch.Tensor:
    _, _, h, w = frameA.shape
    output = torch.zeros(1, 3, h, w, device=frameA.device, dtype=torch.float32)
    weight = torch.zeros(1, 1, h, w, device=frameA.device, dtype=torch.float32)
    stride = tile_size - overlap
    use_amp = torch.cuda.is_available()

    for y_start in range(0, h, stride):
        for x_start in range(0, w, stride):
            y_end = min(y_start + tile_size, h)
            x_end = min(x_start + tile_size, w)

            tileA = frameA[:, :, y_start:y_end, x_start:x_end]
            tileC = frameC[:, :, y_start:y_end, x_start:x_end]
            tileA_pad, orig_h, orig_w = pad_to_multiple(tileA, align_to)
            tileC_pad, _, _ = pad_to_multiple(tileC, align_to)

            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred_pad = model.inference(tileA_pad, tileC_pad, timestep=timestep)

            pred = pred_pad[:, :, :orig_h, :orig_w].float()
            blend = make_gaussian_weight(orig_h, orig_w, dev=frameA.device, base_weight=0.05)
            output[:, :, y_start:y_end, x_start:x_end] += pred * blend
            weight[:, :, y_start:y_end, x_start:x_end] += blend

    return (output / weight.clamp(min=1e-6)).clamp(0.0, 1.0)


def full_frame_inference(model: Model, frameA: torch.Tensor, frameC: torch.Tensor, timestep: float = 0.5) -> torch.Tensor:
    """Inferensi full-frame padded factor=128 (konsisten dengan 06_evaluate.py) dengan fallback otomatis ke tiling bila OOM."""
    use_amp = torch.cuda.is_available()
    t0_pad, h_orig, w_orig = pad_to_multiple(frameA, factor=config.PAD_FACTOR)
    t1_pad, _, _ = pad_to_multiple(frameC, factor=config.PAD_FACTOR)
    try:
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_pad = model.inference(t0_pad, t1_pad, timestep=timestep)
        return pred_pad[:, :, :h_orig, :w_orig].clamp(0.0, 1.0)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return tiled_inference(model, frameA, frameC, align_to=config.PAD_FACTOR, timestep=timestep)


def is_scene_cut(tA: torch.Tensor, tC: torch.Tensor, threshold: float = 0.20):
    thresh = threshold / 255.0 if threshold > 1.0 else threshold
    frame_diff = float(torch.mean(torch.abs(tA - tC)).item())
    return frame_diff > thresh, frame_diff


def is_grain_robust_duplicate(
    tA: torch.Tensor,
    tB: torch.Tensor,
    mean_thresh: float = 0.009,
    p995_thresh: float = 0.150,
) -> bool:
    """Deteksi frame gambar kembar (on-twos/on-threes) yang tahan derau film grain & kompresi melalui average-pooling 8x8."""
    with torch.no_grad():
        pA = F.avg_pool2d(tA, kernel_size=8, stride=8)
        pB = F.avg_pool2d(tB, kernel_size=8, stride=8)
        diff = torch.abs(pA - pB).mean(dim=1).flatten()
        d_mean = float(diff.mean().item())
        if d_mean > mean_thresh:
            return False
        d_p995 = float(torch.quantile(diff, 0.995).item())
        return d_p995 <= p995_thresh


def _tensor_to_bgr_u8(pred: torch.Tensor) -> np.ndarray:
    pred_rgb = np.ascontiguousarray((pred[0].clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy().transpose(1, 2, 0))
    return cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)


def interpolate_video(
    input_path: Path,
    output_path: Path,
    model: Model,
    multi: int = 2,
    scene_threshold: float = 0.20,
    max_frames: Optional[int] = None,
    use_tiled: bool = False,
    dedup_cadence: bool = True,
    max_hold: int = 3,
) -> None:
    mode_tag = f"{'tiled' if use_tiled else 'full-frame padded'}{', dedup-on2s' if dedup_cadence else ', raw-pairs'}"
    print(f"Menginterpolasi {input_path.name} ({mode_tag})...")
    cap = cv2.VideoCapture(str(input_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 23.976)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0 or width <= 0 or height <= 0:
        cap.release()
        print(f"Melewati {input_path.name}: video kosong atau header rusak.")
        return

    if max_frames is not None and max_frames > 0:
        total_frames = min(total_frames, max_frames)

    def _read_one() -> Optional[Tuple[np.ndarray, torch.Tensor]]:
        ok, frm = cap.read()
        if not ok or frm is None:
            return None
        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
        ten = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device) / 255.0
        return frm, ten

    first_item = _read_one()
    if first_item is None:
        cap.release()
        print(f"Melewati {input_path.name}: tidak dapat membaca frame pertama.")
        return

    ffmpeg_bin = config.find_executable("ffmpeg")
    out_fps = fps * multi
    ffmpeg_cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "bgr24",
        "-r", f"{out_fps:.6f}", "-i", "-",
        "-i", str(input_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "slow", "-crf", "15",
        "-c:a", "aac", "-shortest",
        str(output_path),
    ]
    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _infer_at_t(t0: torch.Tensor, t1: torch.Tensor, t_val: float = 0.5) -> torch.Tensor:
        if use_tiled:
            return tiled_inference(model, t0, t1, align_to=config.PAD_FACTOR, timestep=t_val)
        return full_frame_inference(model, t0, t1, timestep=t_val)

    def _recursive_preds(t0: torch.Tensor, t1: torch.Tensor, level: int):
        if level == 0:
            return []
        mid = _infer_at_t(t0, t1, 0.5)
        return _recursive_preds(t0, mid, level - 1) + [mid] + _recursive_preds(mid, t1, level - 1)

    levels = max(1, math.ceil(math.log2(multi)))
    cut_count = 0
    dedup_spans = 0
    frames_consumed = 1
    buf: List[Tuple[np.ndarray, torch.Tensor]] = [first_item]

    def _refill_buf(min_len: int) -> None:
        nonlocal frames_consumed
        while len(buf) < min_len and frames_consumed < total_frames:
            nxt = _read_one()
            if nxt is None:
                break
            buf.append(nxt)
            frames_consumed += 1

    pbar = tqdm(total=total_frames, desc="Processing Frames")
    while buf:
        _refill_buf(max_hold + 1 if dedup_cadence else 2)
        if len(buf) == 1:
            # Frame terakhir (tidak ada gambar baru sesudahnya)
            frm_last, _ = buf.pop(0)
            for _ in range(multi):
                process.stdin.write(frm_last.tobytes())
            pbar.update(1)
            break

        frm_anchor, t_anchor = buf[0]
        hold_k = 1
        if dedup_cadence:
            while hold_k < min(max_hold, len(buf) - 1):
                if is_grain_robust_duplicate(t_anchor, buf[hold_k][1]):
                    hold_k += 1
                else:
                    break

        if hold_k == len(buf):
            # Seluruh sisa buffer adalah gambar duplikat di ujung video
            while buf:
                frm_rem, _ = buf.pop(0)
                for _ in range(multi):
                    process.stdin.write(frm_rem.tobytes())
                pbar.update(1)
            break

        _, t_target = buf[hold_k]
        is_cut, _ = is_scene_cut(t_anchor, t_target, threshold=scene_threshold)
        if is_cut:
            cut_count += 1
            for _ in range(hold_k):
                frm_h, _ = buf.pop(0)
                for _ in range(multi):
                    process.stdin.write(frm_h.tobytes())
                pbar.update(1)
            continue

        total_slots = hold_k * multi
        process.stdin.write(frm_anchor.tobytes())
        if hold_k == 1 and multi in (2, 4, 8):
            all_preds = _recursive_preds(t_anchor, t_target, levels)
            idx_to_pick = [int(round(i * (len(all_preds) + 1) / multi)) - 1 for i in range(1, multi)]
            for i, idx in enumerate(idx_to_pick):
                pred_bgr = _tensor_to_bgr_u8(all_preds[idx])
                if getattr(model, "mark_interpolated", False):
                    cv2.putText(pred_bgr, f"AI {i + 1}/{multi - 1}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                process.stdin.write(pred_bgr.tobytes())
        else:
            if hold_k > 1:
                dedup_spans += 1
            for slot_idx in range(1, total_slots):
                t_val = float(slot_idx) / float(total_slots)
                pred_t = _infer_at_t(t_anchor, t_target, t_val=t_val)
                pred_bgr = _tensor_to_bgr_u8(pred_t)
                if getattr(model, "mark_interpolated", False):
                    cv2.putText(
                        pred_bgr,
                        f"AI t={t_val:.2f} ({hold_k}s)",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )
                process.stdin.write(pred_bgr.tobytes())

        for _ in range(hold_k):
            buf.pop(0)
        pbar.update(hold_k)

    cap.release()
    process.stdin.close()
    rc = process.wait()
    pbar.close()
    if rc != 0:
        raise RuntimeError(f"FFmpeg gagal menulis {output_path} (exit={rc})")
    print(f"Selesai: {output_path} | scene_cuts_skipped={cut_count} | on2s_3s_spans_resampled={dedup_spans}")


def main() -> None:
    config.set_seed()
    parser = argparse.ArgumentParser(description="Inferensi Video RIFE v4.26 (Full-Frame Padded 128 + Scene-Cut & On-Twos Cadence Guard)")
    parser.add_argument("-i", "--input", type=str, default="")
    parser.add_argument("-o", "--output", type=str, default="")
    parser.add_argument("--model", choices=["auto", "finetuned", "pretrained"], default="auto")
    parser.add_argument("--ckpt-dir", type=str, default="", help="Path folder checkpoint kustom yang berisi flownet.pkl.")
    parser.add_argument("-m", "--multi", type=int, default=2)
    parser.add_argument("--mark", action="store_true")
    parser.add_argument("--tiled", action="store_true", help="Gunakan tiled inference 960px (fallback hemat VRAM).")
    parser.add_argument("--scene-threshold", type=float, default=0.20)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--no-dedup-cadence",
        action="store_true",
        help="Matikan deduplikasi ritme on-twos/on-threes tahan-grain (kembali ke interpolasi pasangan mentah 1:1).",
    )
    args = parser.parse_args()

    if args.input:
        in_p = Path(args.input)
        if not in_p.exists():
            print(f"Error: Input tidak ditemukan: {args.input}")
            sys.exit(1)
        videos = [in_p] if in_p.is_file() else sorted(in_p.glob("*.mp4"))
    else:
        videos = sorted((config.TEST_INPUT_DIR / "videos").glob("*.mp4"))

    if not videos:
        print("Tidak ada video input.")
        return

    model = Model()
    if args.ckpt_dir:
        ck_p = Path(args.ckpt_dir)
        if not (ck_p / "flownet.pkl").is_file():
            print(f"Error: flownet.pkl tidak ditemukan di --ckpt-dir {ck_p}")
            sys.exit(1)
        print(f"Memuat model kustom dari {ck_p}...")
        model.load_model(str(ck_p), -1)
    elif args.model == "finetuned" or (args.model == "auto" and (config.BEST_CKPT_DIR / "flownet.pkl").exists()):
        print("Memuat model fine-tuned terbaik...")
        model.load_model(str(config.BEST_CKPT_DIR), -1)
    else:
        if not (config.PRETRAINED_DIR / "flownet.pkl").exists():
            print(f"Error: Pretrained weight tidak ditemukan di {config.PRETRAINED_DIR}")
            sys.exit(1)
        print("Memuat model pretrained...")
        model.load_model(str(config.PRETRAINED_DIR), -1)

    model.eval()
    model.device()
    if args.mark:
        model.mark_interpolated = True

    default_out = config.TEST_OUTPUT_DIR / "videos"
    default_out.mkdir(parents=True, exist_ok=True)

    for f in videos:
        out_p = Path(args.output) if (args.output and len(videos) == 1) else (default_out / f"{f.stem}_interpolated.mp4")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.exists() and not args.output:
            print(f"Melewati {f.name} (output sudah ada)")
            continue
        interpolate_video(
            f,
            out_p,
            model,
            multi=args.multi,
            scene_threshold=args.scene_threshold,
            max_frames=args.max_frames,
            use_tiled=args.tiled,
            dedup_cadence=(not args.no_dedup_cadence),
        )


if __name__ == "__main__":
    main()
