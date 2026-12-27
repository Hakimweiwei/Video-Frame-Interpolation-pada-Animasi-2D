"""Stage 06: score the locked v2 test once, with resumable clip-level progress."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.config import find_executable
from scripts.vfi_v2.metrics_and_stats_1080p import (
    DISTSMetric, Evaluator1080p, compute_temporal_tof, quantize_u8_01, verify_manifest_bijection,
)

ROOT = Path(__file__).resolve().parents[1]
TEST = "04_TRIPLETS/v2/test_triplets_v2.csv"
TEST_SHA = "adb481e377127d7fb824596a7efd4b04303f95010fbf07dc4a39b37290133108"
OUT = "07_EVALUATION/v2_r3"
CENSUS = "09_FIGURES/eda_v2_calib/corpus_color_hdr_census.csv"
CKPT = "06_CHECKPOINTS/colab_v2_r3/checkpoints_v2_r3"
PRE = "06_CHECKPOINTS/pretrained/flownet.pkl"
TAU = 130.512
DEFAULT = ("pre_s10", "pre_adaptive_nohead", "r3_colab_20ep")
METHODS = {*DEFAULT, "pre_s05", "gen1_full_c4"}
COLUMNS = (
    "triplet_id", "clip_id", "Series_Group_ID", "Series_ID", "Episode_ID",
    "stratum_v2", "route_v2", "motion_score", "edge_score", "motion_tercile_v2", "edge_tercile_v2",
    "t_eval", "t_pts", "coarse_flow_p95_px", "flow_regime_400px", "routed_scale", "method",
    "psnr", "ssim", "dists", "lpips", "edge_error",
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def choose_t(row, mode):
    a, b, c = (int(row[f"idx_{letter}"]) for letter in "ABC")
    if not 0 <= a < b < c:
        raise ValueError("Invalid triplet frame order")
    t = float(row["t_pts"]) if mode == "t_pts" else (b - a) / (c - a)
    if not 0 < t < 1:
        raise ValueError("Invalid timestep")
    return t


def flow_regime(p95):
    if not math.isfinite(p95) or p95 < 0:
        raise ValueError("Invalid coarse motion estimate")
    return "ge_400px" if p95 >= 400 else "lt_400px"


def resolve_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    if os.name == "nt":
        found = find_executable("ffmpeg")
        if found != "ffmpeg":
            return found
        standalone = Path(r"C:\ffmpeg\bin\ffmpeg.exe")
        if standalone.is_file():
            return str(standalone)
    raise FileNotFoundError("FFmpeg executable not found. Install FFmpeg or add it to PATH.")


def run_ffmpeg(args, payload=None):
    kwargs = {"stdin": subprocess.DEVNULL} if payload is None else {"input": payload}
    result = subprocess.run([resolve_ffmpeg(), "-nostdin", "-v", "error", *args],
                            capture_output=True, check=True, timeout=180, **kwargs)
    return result.stdout


def decode(path, color, wanted):
    width, height = int(color["width"]), int(color["height"])
    color_range = "full" if color["color_range"] == "pc" else "limited"
    select = "+".join(f"eq(n\\,{i})" for i in wanted)
    filters = (f"select={select},zscale=matrix=709:matrixin=709:rangein={color_range}:range=full:"
               "dither=error_diffusion,format=yuv444p,scale=in_color_matrix=bt709:in_range=full:"
               "out_range=full,format=rgb24")
    buf = run_ffmpeg(["-threads", "1", "-filter_threads", "1", "-i", str(path), "-map", "0:v:0",
                      "-vf", filters, "-fps_mode", "passthrough", "-frames:v", str(len(wanted)),
                      "-an", "-sn", "-c:v", "rawvideo", "-threads:v", "1", "-pix_fmt", "rgb24",
                      "-f", "rawvideo", "pipe:1"])
    pixels = np.frombuffer(buf, dtype=np.uint8)
    if pixels.size != len(wanted) * height * width * 3:
        raise ValueError(f"Wrong decoded frame count in {path.name}")
    return dict(zip(wanted, pixels.reshape(-1, height, width, 3)))


def clip_batches(rows, max_frames=36):
    batch, need = [], set()
    for row in rows:
        frames = {int(row[f"idx_{letter}"]) for letter in "ABC"}
        if batch and len(need | frames) > max_frames:
            yield batch, sorted(need)
            batch, need = [], set()
        batch.append(row)
        need.update(frames)
    if batch:
        yield batch, sorted(need)


def image_tensor(rgb, device):
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32).div_(255)


def pick_checkpoint(root, explicit):
    if explicit is not None:
        return explicit
    directory = root / CKPT
    current = directory / "best_hm_lpips.pt"
    return current if current.is_file() else directory / "best_val_loss.pt"


def training_complete(checkpoint, required_epochs=None):
    if required_epochs is not None and required_epochs < 1:
        raise ValueError("required_epochs must be positive")
    last = checkpoint.with_name("last_state.pt")
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        target = required_epochs if required_epochs is not None else max(
            20, int(saved.get("signature", {}).get("epochs", 20))
        )
        return int(saved["progress"]["epoch"]) >= target
    target = required_epochs if required_epochs is not None else 20
    history = checkpoint.with_name("training_history_v2_r3.csv")
    if history.is_file():
        rows = read_rows(history)
        final = pd.to_numeric(rows.loc[rows["model"].eq("r3_ema"), "epoch"])
        return not final.empty and final.max() >= target
    return False


class Predictors:
    def __init__(self, root, paths, device):
        self.r3lib = importlib.import_module("scripts.05_train_rife_v2_r3")
        self.base = self.r3lib.load_backbone(root / PRE, device)
        self.r3 = None
        self.c4 = None
        if "r3_colab_20ep" in paths:
            checkpoint = torch.load(paths["r3_colab_20ep"], map_location="cpu", weights_only=True)
            tau = float(checkpoint["tau_route"])
            if not math.isclose(tau, TAU, abs_tol=.001):
                raise ValueError("R3 routing threshold differs from the locked baseline")
            self.r3 = self.r3lib.RifeRefineO1Wrapper(self.base, "adaptive", tau, joint_fine=True).to(device)
            self.r3.load_state_dict(checkpoint["model"])
            self.r3.eval()
            for name in self.r3lib.R3_FROZEN_IFNET_MODULES:
                reference = getattr(self.base, name).state_dict()
                trained = getattr(self.r3.flownet, name).state_dict()
                if any(not torch.equal(reference[key], trained[key]) for key in reference):
                    raise ValueError(f"Frozen R3 probe branch differs: {name}")
        if "gen1_full_c4" in paths:
            self.c4 = self.r3lib.load_backbone(paths["gen1_full_c4"], device)

    def probe(self, a, c):
        return float(self.r3lib.rife_coarse_flow_p95(self.base, a, c)[0])

    def predict(self, method, a, c, t, routed):
        lib = self.r3lib
        scale05 = method == "pre_s05" or (method in {"pre_adaptive_nohead", "r3_colab_20ep"} and routed)
        if method == "r3_colab_20ep":
            return self.r3._run_fixed_scale(a, c, t, scale05), .5 if scale05 else 1.
        network = self.c4 if method == "gen1_full_c4" else self.base
        factor = lib.PAD_FACTOR_05 if scale05 else lib.PAD_FACTOR_10
        scales = lib.SCALE_05_LIST if scale05 else lib.SCALE_10_LIST
        ap, h, w = lib.pad_to_factor(a, factor)
        cp, _, _ = lib.pad_to_factor(c, factor)
        prediction = network(torch.cat([ap, cp], 1), timestep=t, scale_list=list(scales))[2][-1]
        return prediction[..., :h, :w], .5 if scale05 else 1.


class SmokePredictors:
    """Deterministic mock methods distinguish statistics fixtures from real results."""
    @staticmethod
    def probe(a, c):
        return float((a - c).abs().mean()) * 3000

    @staticmethod
    def predict(method, a, c, t, routed):
        if method == "pre_s10":
            return a, 1.
        return a.lerp(c, t if method == "r3_colab_20ep" else .5), .5 if routed else 1.


class SmokeMetrics(Evaluator1080p):
    def score_frame(self, pred_01, gt_01):
        from scripts.vfi_v2.metrics_and_stats_1080p import (
            gaussian_ssim_1080p_gpu, psnr_01, sobel_edge_error_rgb,
        )
        p, g = quantize_u8_01(pred_01), quantize_u8_01(gt_01)
        return dict(psnr=psnr_01(p, g), ssim=gaussian_ssim_1080p_gpu(p, g, data_range=1.),
                    dists=float(self.dists(p, g)), lpips720=float(self.lpips(p * 2 - 1, g * 2 - 1).mean()),
                    edge=sobel_edge_error_rgb(p, g))


def make_metrics(device, smoke):
    import lpips
    similarity = lpips.LPIPS(net="vgg", pnet_rand=smoke, verbose=False).eval()
    dists = DISTSMetric(pretrained=not smoke, use_bf16_backbone=device.type == "cuda")
    scorer = SmokeMetrics if smoke else Evaluator1080p
    return scorer(dists=dists, lpips_fn=similarity, device=str(device))


def temporal_flow(a, b):
    """DIS at quarter scale; return vectors in original pixel coordinates."""
    h, w = a.shape[-2:]
    size = (max(w // 4, 16), max(h // 4, 16))
    gray = []
    for tensor in (a, b):
        rgb = (tensor[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy())
        gray.append(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow = dis.calc(*gray, None)
    flow *= (w / size[0], h / size[1])
    return torch.from_numpy(flow).permute(2, 0, 1).unsqueeze(0)


def check_clip_identity(clip, rows, color, root, smoke):
    expected = color["path"].replace("\\", "/")
    if any(row["video_path"].replace("\\", "/") != expected or row["Series_Group_ID"] != color["franchise"]
           for row in rows):
        raise ValueError(f"Source or franchise mismatch for {clip}")
    path = (root / expected).resolve()
    safe_root = root if smoke else (root / "02_CLIPS_APPROVED/clips").resolve()
    if not path.is_relative_to(safe_root) or not path.is_file():
        raise FileNotFoundError(f"Approved clip missing or outside source folder: {path}")
    if color["status"] != "ok" or not color["color_policy"].startswith("sdr_"):
        raise ValueError(f"Non-SDR clip rejected: {clip}")
    if not smoke and (int(color["width"]), int(color["height"])) != (1920, 1080):
        raise ValueError(f"Expected 1080p: {clip}")
    return path


@torch.inference_mode()
def score_clip(path, color, rows, methods, predictors, evaluator, device, timestep_mode, tof):
    records, temporal = [], defaultdict(list)
    previous = None
    centers = Counter((row["segment_id"], int(row["idx_B"])) for row in rows) if tof else {}
    for batch, wanted in clip_batches(rows):
        frames = decode(path, color, wanted)
        for row in batch:
            ia, ib, ic = (int(row[f"idx_{letter}"]) for letter in "ABC")
            a, b, c = (image_tensor(frames[i], device) for i in (ia, ib, ic))
            t_value = choose_t(row, timestep_mode)
            t = torch.full((1, 1, 1, 1), t_value, device=device)
            p95 = predictors.probe(a, c)
            regime = flow_regime(p95)
            now = {}
            for method in methods:
                pred, scale = predictors.predict(method, a, c, t, p95 >= TAU)
                m = evaluator.score_frame(quantize_u8_01(pred), quantize_u8_01(b))
                data = {key: row[key] for key in COLUMNS[:11]}
                data.update(t_eval=t_value, t_pts=float(row["t_pts"]), coarse_flow_p95_px=p95,
                            flow_regime_400px=regime, routed_scale=scale, method=method,
                            psnr=m["psnr"], ssim=m["ssim"], dists=m["dists"],
                            lpips=m["lpips720"], edge_error=m["edge"])
                if not all(math.isfinite(data[key]) for key in COLUMNS[-5:]):
                    raise FloatingPointError(f"Non-finite score: {row['triplet_id']}")
                records.append(data)
                if tof:
                    now[method] = quantize_u8_01(pred).cpu()
            if tof:
                gt = quantize_u8_01(b).cpu()
                segment = row["segment_id"]
                if centers[segment, ib] != 1:
                    previous = None
                    continue
                if previous and previous[0] + 1 == ib and previous[1] == segment:
                    for method in methods:
                        temporal[method].append(compute_temporal_tof(
                            [previous[3][method], now[method]], [previous[2], gt], temporal_flow))
                previous = (ib, segment, gt, now)
    clip = rows[0]["clip_id"]
    tof_rows = [dict(clip_id=clip, Series_Group_ID=rows[0]["Series_Group_ID"], method=k,
                     n_pairs=len(v), tof_px=float(np.mean(v))) for k, v in temporal.items()]
    return records, tof_rows


def atomic_csv(frame, path):
    temp = path.with_name(path.name + ".partial")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def atomic_json(data, path):
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def open_progress(path, signature, resume):
    if path.is_file() and not resume:
        raise FileExistsError("Progress exists. Use --resume with identical options.")
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS provenance (id INTEGER PRIMARY KEY CHECK(id=1), spec TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS clips (clip TEXT PRIMARY KEY, metrics TEXT NOT NULL, tof TEXT NOT NULL)")
    existing = db.execute("SELECT spec FROM provenance WHERE id=1").fetchone()
    spec = json.dumps(signature, sort_keys=True)
    if existing and existing[0] != spec:
        db.close()
        raise ValueError("Resume inputs differ from saved evaluation")
    with db:
        if not existing:
            db.execute("INSERT INTO provenance VALUES (1, ?)", (spec,))
    return db


def run(root, manifest_path, census_path, out, methods, paths, timestep, tof, resume, smoke=False):
    sha = digest(manifest_path)
    if not smoke and sha != TEST_SHA:
        raise ValueError("Frozen Test v2 SHA-256 mismatch")
    manifest = read_rows(manifest_path)
    if len(manifest) != (8 if smoke else 8938):
        raise ValueError("Unexpected evaluation manifest size")
    verify_manifest_bijection(manifest, manifest["triplet_id"])
    census = read_rows(census_path).set_index("clip_id", verify_integrity=True).to_dict("index")
    jobs = []
    for clip, frame in manifest.groupby("clip_id", sort=True):
        rows = sorted(frame.to_dict("records"), key=lambda r: int(r["idx_B"]))
        jobs.append((clip, check_clip_identity(clip, rows, census[clip], root, smoke), rows))
    signature = dict(schema=1, manifest_sha256=sha, census_sha256=digest(census_path),
                     evaluator_sha256=digest(Path(__file__)),
                     methods=list(methods), timestep_mode=timestep, compute_tof=tof,
                     smoke=smoke, routing_tau_px=TAU,
                     checkpoint_sha256={key: digest(p) for key, p in paths.items()})
    if not smoke:
        signature["checkpoint_sha256"]["pretrained"] = digest(root / PRE)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "eval_v2_r3_manifest.json"
    if marker.exists():
        raise FileExistsError(f"Evaluation is already sealed: {marker}")
    device = torch.device("cpu" if smoke else "cuda")
    if not smoke and not torch.cuda.is_available():
        raise RuntimeError("Stage 06 requires CUDA. Run --smoke for fixture verification.")
    cv2.setNumThreads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if smoke:
        torch.set_num_threads(2)
        torch.manual_seed(42)
    db_path = out / ".eval_progress.sqlite"
    with closing(open_progress(db_path, signature, resume)) as db:
        done = {row[0] for row in db.execute("SELECT clip FROM clips")}
        remaining = [job for job in jobs if job[0] not in done]
        if remaining:
            predictors = SmokePredictors() if smoke else Predictors(root, paths, device)
            evaluator = make_metrics(device, smoke)
            for i, (clip, path, rows) in enumerate(remaining, len(done) + 1):
                records, tof_rows = score_clip(path, census[clip], rows, methods, predictors, evaluator,
                                               device, timestep, tof)
                with db:
                    db.execute("INSERT INTO clips VALUES (?,?,?)",
                               (clip, json.dumps(records, allow_nan=False), json.dumps(tof_rows, allow_nan=False)))
                if i % 10 == 0 or i == len(jobs):
                    print(f"Stage 06: {i}/{len(jobs)} clips", flush=True)
        packed = db.execute("SELECT metrics, tof FROM clips ORDER BY clip").fetchall()
    metrics_by_method = defaultdict(list)
    temporal = []
    for metrics, tof_json in packed:
        for entry in json.loads(metrics):
            metrics_by_method[entry["method"]].append(entry)
        temporal.extend(json.loads(tof_json))
    files = {}
    for method in methods:
        elements = pd.DataFrame(metrics_by_method[method], columns=COLUMNS)
        verify_manifest_bijection(manifest, elements["triplet_id"])
        file = out / f"per_triplet_metrics_{method}.csv"
        atomic_csv(elements, file)
        files[file.name] = digest(file)
    if tof:
        file = out / "temporal_tof_per_clip.csv"
        atomic_csv(pd.DataFrame(temporal, columns=["clip_id", "Series_Group_ID", "method", "n_pairs", "tof_px"]), file)
        files[file.name] = digest(file)
    if digest(manifest_path) != sha:
        raise ValueError("Evaluation manifest changed during scoring")
    atomic_json(dict(signature, n_triplets=len(manifest), n_clips=len(jobs), files_sha256=files,
                     tof_estimator="DIS quarter-resolution vectors scaled to source pixels" if tof else None,
                     dists_weights=DISTSMetric.WEIGHT_MODE, complete=True), marker)
    db_path.unlink()


def smoke_fixture(root, out):
    rng = np.random.default_rng(42)
    rows, colors, derived = [], [], []
    for i in range(4):
        clip = f"CLIP_{i:04}"
        rel = f"{clip}.mkv"
        a = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        frames = np.stack([np.roll(a, j * (i + 1), axis=1) for j in range(4)])
        run_ffmpeg(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "128x128", "-r", "24",
                    "-i", "pipe:0", "-threads", "1", "-c:v", "ffv1", "-pix_fmt", "yuv444p",
                    "-colorspace", "bt709", str(root / rel)], frames.tobytes())
        colors.append(dict(clip_id=clip, path=rel, width=128, height=128, status="ok",
                           franchise=f"F{i//2}", color_range="tv", color_policy="sdr_bt709_explicit"))
        for j in range(2):
            tid = f"{clip}_T{j+1:04}"
            new = bool(j and i == 3)
            rows.append(dict(triplet_id=tid, clip_id=clip, Series_Group_ID=f"F{i//2}", Series_ID=f"S{i}",
                             Episode_ID=f"E{i}", segment_id=0, stratum_v2="hard_nonlinear" if new else "strict_clean",
                             route_v2="rescued_asymmetry" if new else "retained_clean", motion_score=10 + i*20+j,
                             edge_score=.03 + (i+j)/10, motion_tercile_v2="high" if i >= 2 else "low",
                             edge_tercile_v2=("low", "middle", "high")[i % 3],
                             motion_category="High" if i >= 2 else "Low", video_path=rel,
                             idx_A=j, idx_B=j+1, idx_C=j+2, t_pts=.5))
            derived.append(dict(triplet_id=tid, clip_id=clip, is_unseen_episode_visual_diag=i == 0,
                                is_unseen_series_episode_visual_diag=i <= 1,
                                is_unseen_clip_visual_diag=i != 3, is_new_v2_rescue_not_in_v1=new,
                                pass_conservative_rescue_30=new))
    manifest, census = root / "fixture_manifest.csv", root / "fixture_census.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    pd.DataFrame(colors).to_csv(census, index=False)
    run(root, manifest, census, out, DEFAULT, {}, "frame_index", True, False, smoke=True)
    pd.DataFrame(rows).to_csv(out / "smoke_test_manifest.csv", index=False)
    pd.DataFrame(derived).to_csv(out / "smoke_derived_strata.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--r3-ckpt", type=Path)
    parser.add_argument("--required-epochs", type=int,
                        help="R3 completion target; defaults to last_state signature, with a minimum of 20")
    parser.add_argument("--gen1-c4-ckpt", type=Path)
    parser.add_argument("--methods", default=",".join(DEFAULT))
    parser.add_argument("--timestep-mode", choices=("frame_index", "t_pts"), default="frame_index")
    parser.add_argument("--compute-tof", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.required_epochs is not None and args.required_epochs < 1:
        parser.error("--required-epochs must be positive")
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="vfi_eval_smoke_") as tmp:
            scratch = Path(tmp)
            smoke_fixture(scratch, args.out_dir.resolve() if args.out_dir else scratch / "out")
        print("Stage 06 SMOKE OK")
        return
    root = args.data_root.resolve()
    methods = tuple(word.strip() for word in args.methods.split(","))
    if len(set(methods)) != len(methods) or not set(methods) <= METHODS:
        parser.error("Invalid or repeated --methods")
    paths = {}
    if "r3_colab_20ep" in methods:
        paths["r3_colab_20ep"] = pick_checkpoint(root, args.r3_ckpt)
    if "gen1_full_c4" in methods:
        if not args.gen1_c4_ckpt:
            parser.error("gen1_full_c4 requires --gen1-c4-ckpt")
        paths["gen1_full_c4"] = args.gen1_c4_ckpt
    for path in paths.values():
        if not path.is_file():
            parser.error(f"Checkpoint not found: {path}")
    if "r3_colab_20ep" in paths and not training_complete(paths["r3_colab_20ep"], args.required_epochs):
        target = args.required_epochs if args.required_epochs is not None else "the saved target epoch (default 20)"
        parser.error(f"R3 Test is locked until {target} is complete. "
                     "Put last_state.pt or training_history_v2_r3.csv next to the checkpoint.")
    run(root, root / TEST, root / CENSUS, args.out_dir or root / OUT, methods, paths,
        args.timestep_mode, args.compute_tof, args.resume)


if __name__ == "__main__":
    main()
