import argparse
import heapq
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import lpips
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config
from model.RIFE_HDv3 import Model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_edge_error_rgb(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Sobel RGB L1 difference terarah per kanal (konsisten dengan sobel_edge_loss_rgb)."""
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
    losses = []
    for c in range(3):
        pc, gc = pred[:, c : c + 1], gt[:, c : c + 1]
        losses.append(
            F.l1_loss(F.conv2d(pc, sobel_x, padding=1), F.conv2d(gc, sobel_x, padding=1))
            + F.l1_loss(F.conv2d(pc, sobel_y, padding=1), F.conv2d(gc, sobel_y, padding=1))
        )
    return float((sum(losses) / len(losses)).item())


def _resolve_video_and_indices(row: pd.Series) -> Tuple[Path, int, int, int]:
    vstr = str(row.get("video_path", "")).strip() or str(row["frame_A_path"]).split("#frame=")[0]
    return config.resolve_path(vstr), int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])


def evaluate_single_model(
    model_type: str,
    df: pd.DataFrame,
    lpips_fn,
    top_k_failures: int = config.TOP_K_FAILURES,
    forced_failure_tids: Optional[Set[str]] = None,
) -> Tuple[Optional[pd.DataFrame], Set[str]]:
    """
    Evaluasi penuh 1080p padded factor=128 secara streaming langsung dari MP4 lossless (tanpa 03_FRAMES).
    Menyimpan CSV metrik serta maksimal top-K worst failure cases di 08_VISUAL_COMPARISON/.
    """
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    model = None

    if model_type == "model0":
        ckpt_path = None
        out_csv = config.EVALUATION_DIR / "summary_metrics_model0.csv"
        pred_filename = "pred_B_model0.png"
    elif model_type == "baseline":
        ckpt_path = config.PRETRAINED_DIR
        out_csv = config.EVALUATION_DIR / "summary_metrics_baseline.csv"
        pred_filename = "pred_B_baseline.png"
    elif model_type == "finetuned":
        ckpt_path = config.BEST_CKPT_DIR
        out_csv = config.EVALUATION_DIR / "summary_metrics_finetuned.csv"
        pred_filename = "pred_B_finetuned.png"
    else:
        raise ValueError(f"Model type tidak dikenali: {model_type}")

    if ckpt_path is not None:
        if not (ckpt_path / "flownet.pkl").exists():
            print(f"Error: Checkpoint '{model_type}' tidak ditemukan di {ckpt_path / 'flownet.pkl'}")
            return None, set()
        model = Model()
        model.load_model(str(ckpt_path), -1)
        model.eval()
        model.device()

    print(f"\n--- Evaluasi '{model_type.upper()}' ({len(df)} triplets, streaming MP4, 1080p padded factor={config.PAD_FACTOR}) ---")

    clip_groups: Dict[str, List[Tuple[int, Path, int, int, int]]] = {}
    for idx, row in df.iterrows():
        vpath, ia, ib, ic = _resolve_video_and_indices(row)
        clip_groups.setdefault(str(row["clip_id"]), []).append((idx, vpath, ia, ib, ic))

    metrics: List[dict] = []
    # Bounded max-heap (menyimpan -ssim agar pop elemen SSIM tertinggi saat len > top_k)
    worst_heap: List[Tuple[float, str, bytes, str, int, int, int]] = []
    last_shape = None
    processed = 0

    for cid, items in clip_groups.items():
        vpath = items[0][1]
        needed = set()
        for _, _, ia, ib, ic in items:
            needed.update((ia, ib, ic))
        frames_rgb = config.read_video_frames_rgb_dict(vpath, needed)

        for idx, _, ia, ib, ic in items:
            row = df.loc[idx]
            if ia not in frames_rgb or ib not in frames_rgb or ic not in frames_rgb:
                continue

            imgA_rgb = frames_rgb[ia]
            imgB_rgb = frames_rgb[ib]
            imgC_rgb = frames_rgb[ic]
            h, w, _ = imgA_rgb.shape
            last_shape = (h, w)
            t = config.compute_dynamic_timestep(ia, ib, ic)

            if model_type == "model0":
                pred_float = (1.0 - t) * imgA_rgb.astype(np.float32) + t * imgC_rgb.astype(np.float32)
                pred_rgb = np.clip(pred_float, 0.0, 255.0).astype(np.uint8)
            else:
                t_a = torch.from_numpy(imgA_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                t_c = torch.from_numpy(imgC_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                t_a_pad, orig_h, orig_w = config.pad_tensor_to_factor(t_a, config.PAD_FACTOR)
                t_c_pad, _, _ = config.pad_tensor_to_factor(t_c, config.PAD_FACTOR)
                with torch.no_grad():
                    pred_t = model.inference(t_a_pad, t_c_pad, timestep=t)[:, :, :orig_h, :orig_w]
                pred_rgb = (pred_t[0].clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy().transpose(1, 2, 0)

            psnr_val = float(compare_psnr(imgB_rgb, pred_rgb, data_range=255))
            win_size = max(3, min(7, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1))
            ssim_val = float(compare_ssim(imgB_rgb, pred_rgb, data_range=255, channel_axis=2, win_size=win_size))

            with torch.no_grad():
                t_pred = torch.from_numpy(pred_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                t_gt = torch.from_numpy(imgB_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                edge_err = compute_edge_error_rgb(t_pred, t_gt)

                if t_pred.shape[2] != 720 or t_pred.shape[3] != 1280:
                    t_p720 = F.interpolate(t_pred, size=(720, 1280), mode="bilinear", align_corners=False, antialias=True)
                    t_g720 = F.interpolate(t_gt, size=(720, 1280), mode="bilinear", align_corners=False, antialias=True)
                else:
                    t_p720, t_g720 = t_pred, t_gt
                lpips_val = float(lpips_fn(t_p720 * 2.0 - 1.0, t_g720 * 2.0 - 1.0).item())

            tid = str(row["triplet_id"])
            metrics.append({
                "Series_Group_ID": str(row.get("Series_Group_ID", "")),
                "clip_id": cid,
                "triplet_id": tid,
                "psnr": psnr_val,
                "ssim": ssim_val,
                "lpips": lpips_val,
                "edge_error": edge_err,
            })

            if forced_failure_tids is not None:
                if tid in forced_failure_tids:
                    pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)
                    ok_enc, enc_buf = cv2.imencode(".png", pred_bgr)
                    if ok_enc:
                        worst_heap.append((-ssim_val, tid, enc_buf.tobytes(), str(vpath), ia, ib, ic))
            elif top_k_failures > 0 and ssim_val < config.FAILURE_SSIM_CEILING:
                pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)
                ok_enc, enc_buf = cv2.imencode(".png", pred_bgr)
                if ok_enc:
                    item = (-ssim_val, tid, enc_buf.tobytes(), str(vpath), ia, ib, ic)
                    if len(worst_heap) < top_k_failures:
                        heapq.heappush(worst_heap, item)
                    elif item[0] > worst_heap[0][0]:
                        heapq.heapreplace(worst_heap, item)

            processed += 1
            if processed % 25 == 0 or len(df) <= 25:
                print(
                    f"[{model_type}] [{processed}/{len(df)}] {tid} (t={t:.2f}) | "
                    f"PSNR={psnr_val:.2f} SSIM={ssim_val:.4f} LPIPS={lpips_val:.4f} EdgeErr={edge_err:.4f}"
                )

    cols = ["Series_Group_ID", "clip_id", "triplet_id", "psnr", "ssim", "lpips", "edge_error"]
    df_m = pd.DataFrame(metrics, columns=cols)
    df_m.to_csv(out_csv, index=False)
    if not df_m.empty:
        print(
            f"Ringkasan [{model_type.upper()}] -> PSNR={df_m['psnr'].mean():.2f}, "
            f"SSIM={df_m['ssim'].mean():.4f}, LPIPS={df_m['lpips'].mean():.4f}, EdgeErr={df_m['edge_error'].mean():.4f}"
        )

    # Ekspor hanya top-K worst failure cases (konsisten di satu himpunan folder yang sama)
    selected_tids: Set[str] = set()
    if worst_heap:
        exported_dirs: List[Path] = []
        worst_sorted = sorted(worst_heap, key=lambda x: -x[0])
        for neg_s, tid, pred_png_bytes, vpath_s, ia, ib, ic in worst_sorted:
            selected_tids.add(tid)
            case_dir = config.VISUAL_COMP_DIR / f"failure_case_{tid}"
            case_dir.mkdir(parents=True, exist_ok=True)
            pred_bgr = cv2.imdecode(np.frombuffer(pred_png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(case_dir / pred_filename), pred_bgr)
            if not (case_dir / "gt_B.png").exists() or model_type == "finetuned":
                fr_dict = config.read_video_frames_rgb_dict(vpath_s, [ia, ib, ic])
                fA_bgr = cv2.cvtColor(fr_dict[ia], cv2.COLOR_RGB2BGR)
                fB_bgr = cv2.cvtColor(fr_dict[ib], cv2.COLOR_RGB2BGR)
                fC_bgr = cv2.cvtColor(fr_dict[ic], cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(case_dir / "frameA.png"), fA_bgr)
                cv2.imwrite(str(case_dir / "gt_B.png"), fB_bgr)
                cv2.imwrite(str(case_dir / "frameC.png"), fC_bgr)
                if model_type == "finetuned":
                    err_gray = cv2.cvtColor(cv2.absdiff(fB_bgr, pred_bgr), cv2.COLOR_BGR2GRAY)
                    cv2.imwrite(str(case_dir / "error_map.png"), cv2.applyColorMap(err_gray, cv2.COLORMAP_JET))
            exported_dirs.append(case_dir)

        print(f"Diekspor {len(exported_dirs)} kasus terburuk (top-K={top_k_failures}) ke {config.VISUAL_COMP_DIR}")
        if model_type == "finetuned" and last_shape is not None:
            comp_dir = config.EVALUATION_DIR / "comparison_videos"
            comp_dir.mkdir(parents=True, exist_ok=True)
            h, w = last_shape
            vout_path = comp_dir / "failure_cases_comparison.mp4"
            out = cv2.VideoWriter(str(vout_path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (w * 3, h))
            for case_path in exported_dirs:
                fg = cv2.imread(str(case_path / "gt_B.png"))
                fp = cv2.imread(str(case_path / pred_filename))
                fe = cv2.imread(str(case_path / "error_map.png"))
                if fg is not None and fp is not None and fe is not None:
                    cv2.putText(fg, "Ground Truth B", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(fp, "Prediksi Finetuned B", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(fe, "Error Map", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    out.write(np.concatenate((fg, fp, fe), axis=1))
            out.release()

    return df_m, selected_tids


def evaluate(model_choice: str = "all", limit: Optional[int] = None, top_k_failures: int = config.TOP_K_FAILURES) -> None:
    config.set_seed()
    if not config.CSV_TEST_TRIPLETS.exists():
        print("test_triplets.csv tidak ditemukan.")
        return

    df = pd.read_csv(config.CSV_TEST_TRIPLETS, keep_default_na=False)
    if limit is not None and limit > 0:
        df = df.head(limit)

    print("Memuat LPIPS (VGG) untuk evaluasi...")
    lpips_fn = lpips.LPIPS(net="vgg").to(device)
    lpips_fn.eval()

    if model_choice == "all":
        if config.VISUAL_COMP_DIR.exists():
            for old_d in config.VISUAL_COMP_DIR.glob("failure_case_*"):
                if old_d.is_dir():
                    shutil.rmtree(old_d)
        # Jalankan finetuned terlebih dahulu agar himpunan top-K kasus terburuk dikunci oleh model utama,
        # lalu baseline & model0 merender pred_B ke ke-50 folder yang persis sama (total folder <= top_k_failures).
        _, anchor_tids = evaluate_single_model("finetuned", df, lpips_fn, top_k_failures=top_k_failures)
        forced = anchor_tids if anchor_tids else None
        evaluate_single_model("baseline", df, lpips_fn, top_k_failures=top_k_failures, forced_failure_tids=forced)
        evaluate_single_model("model0", df, lpips_fn, top_k_failures=top_k_failures, forced_failure_tids=forced)
    else:
        evaluate_single_model(model_choice, df, lpips_fn, top_k_failures=top_k_failures)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi 1080p full-frame padded (streaming MP4) + Top-K failure export")
    parser.add_argument("--model", choices=["model0", "baseline", "finetuned", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k-failures", type=int, default=config.TOP_K_FAILURES)
    args = parser.parse_args()
    evaluate(model_choice=args.model, limit=args.limit, top_k_failures=args.top_k_failures)


if __name__ == "__main__":
    main()
