"""
Diagnostik read-only: komposisi gradien tiap komponen VFILoss pada parameter trainable (block2..4).

Untuk tiap titik (pretrained step 0, checkpoint EMA FT) dan tiap batch:
  g_char  = grad(l_char)                      (Charbonnier)
  g_lap   = grad(lap_weight * l_lap)          (Laplacian L1 multi-skala)
  g_dists = grad(lambda_dists * l_dists)      (DISTS)
  g_total = g_char + g_lap + g_dists
Dilaporkan:
  * norma L2 tiap term dan total, serta fraksi batch dengan ||g_total|| > clip (1.0, seperti 08f)
  * share_proj(term) = <g_term, g_total> / ||g_total||^2  (jumlah ketiganya = 1;
    porsi kontribusi term pada ARAH update, bukan porsi nilai loss)
  * cos(g_char, g_dists), cos(g_lap, g_dists), cos(g_char, g_lap) per batch
  * versi agregat: gradien dirata-rata lintas batch dulu, baru dihitung norma/cos/share
    (lebih stabil daripada median per-batch karena noise batch kecil saling meniadakan)

Catatan:
  * Dihitung fp32 tanpa autocast/GradScaler (08f training memakai fp16 autocast di CUDA);
    komposisi arah tidak bergantung pada scaling, tapi nilai absolut bisa sedikit berbeda.
  * Data default: pilot300 arm ft_fullbg (RGB utuh, tanpa augmentasi = epoch 0 aug deterministik 08f),
    sampel batch deterministik dari --seed. Tidak menulis apa pun selain berkas --out.
  * Tidak mengubah 08f; modul 08f hanya di-import untuk memakai builder model/dataset yang identik.

Contoh (Weiwei, CUDA):
  python -B scripts/check_vfiloss_grad_norms.py --device cuda --batches 20
Smoke test CPU (sintetis, tanpa data/VGG pretrained):
  python -B scripts/check_vfiloss_grad_norms.py --device cpu --synthetic --batches 2 --size 64 --dists-random --out <tmp>.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TERMS = ("char", "lap", "dists")
PAIRS = (("char", "dists"), ("lap", "dists"), ("char", "lap"))
CLIP_NORM = 1.0
DEFAULT_CKPT_REL = "08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT/checkpoints/ft_fullbg/seed_42/ema_step750.pt"
DEFAULT_OUT_REL = "08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT/diagnostics/vfiloss_grad_norms.json"


def pilot_module():
    return importlib.import_module("scripts.08f_run_v3_nobg_pilot")


def flat_grad(loss, params) -> "torch.Tensor":
    import torch

    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([
        (g if g is not None else torch.zeros_like(p)).reshape(-1).float()
        for g, p in zip(grads, params)
    ])


def cosine(a, b) -> float:
    na, nb = float(a.norm()), float(b.norm())
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(a.dot(b)) / (na * nb)


def term_stats(g: Dict[str, "torch.Tensor"]) -> Dict[str, float]:
    total = g["char"] + g["lap"] + g["dists"]
    tn2 = float(total.dot(total))
    out: Dict[str, float] = {f"norm_{k}": float(g[k].norm()) for k in TERMS}
    out["norm_total"] = math.sqrt(tn2)
    for k in TERMS:
        out[f"share_proj_{k}"] = float(g[k].dot(total)) / tn2 if tn2 > 0 else float("nan")
    for a, b in PAIRS:
        out[f"cos_{a}_{b}"] = cosine(g[a], g[b])
    return out


def summarize(rows: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = rows[0].keys() if rows else []
    res: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = sorted(v for v in (r[k] for r in rows) if math.isfinite(v))
        if not vals:
            res[k] = {"median": float("nan"), "p10": float("nan"), "p90": float("nan")}
            continue
        q = lambda f: vals[min(len(vals) - 1, max(0, int(round(f * (len(vals) - 1)))))]
        res[k] = {"median": statistics.median(vals), "p10": q(0.1), "p90": q(0.9)}
    return res


def synthetic_batches(n: int, bsz: int, size: int, seed: int):
    """Tekstur blok bergeser horizontal: A, B (geser s), C (geser 2s). Deterministik."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    for _ in range(n):
        base = torch.rand(bsz, 3, size // 8, size // 8, generator=gen)
        base = torch.nn.functional.interpolate(base, size=(size, size), mode="nearest")
        s = 2
        yield base, torch.roll(base, s, dims=3), torch.roll(base, 2 * s, dims=3)


def real_batches(mod, data_root: Path, n: int, bsz: int, seed: int, skip_sha: bool):
    import torch

    pilot_p = data_root / mod.DEFAULT_PILOT300_MANIFEST_REL
    mod.verify_sha256(pilot_p, mod.LOCKED_PILOT300_SHA256, "pilot300_manifest_final.csv", skip=skip_sha)
    rows = mod._read_csv(pilot_p)
    ds = mod.make_v3_pilot_dataset(
        data_root / mod.DEFAULT_CLEAN_V3_REL, data_root / mod.DEFAULT_NOBG_V3_REL, rows, arm="ft_fullbg", seed=seed
    )
    ds.epoch = 0
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    need = n * bsz
    if need > len(order):
        raise ValueError(f"--batches x --batch-size = {need} melebihi {len(order)} triplet pilot300")
    for i in range(n):
        items = [ds[j] for j in order[i * bsz:(i + 1) * bsz]]
        yield tuple(torch.stack([it[k] for it in items]) for k in range(3))


def build_model(mod, pretrained: Path, ckpt: Optional[Path], device):
    import torch

    model = mod.build_pure_ifnet_model(pretrained, device=device, trainable=True)
    if ckpt is not None:
        blob = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        sd = {k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype) for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)
    model.train()  # sama dengan training: block2..4 train, encode/block0/block1 tetap eval
    return model


def measure_point(model, criterion, batches, device, lambda_dists: float, lap_weight: float) -> Dict:
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("Tidak ada parameter trainable (block2..4)")
    per_batch: List[Dict[str, float]] = []
    acc = {k: None for k in TERMS}
    loss_vals: Dict[str, List[float]] = {k: [] for k in TERMS}
    n_clipped = 0
    for a, b, c in batches:
        a, b, c = (x.to(device=device, dtype=torch.float32) for x in (a, b, c))
        pred = model(a, c, 0.5)
        l_char = criterion.charb(pred, b, None)
        l_lap = criterion.lap(pred, b, None)
        l_dists = criterion.dists(pred, b, require_grad=True)
        weighted = {"char": l_char, "lap": lap_weight * l_lap, "dists": lambda_dists * l_dists}
        g = {k: flat_grad(weighted[k], params) for k in TERMS}
        for k in TERMS:
            loss_vals[k].append(float(weighted[k].detach()))
            acc[k] = g[k].clone() if acc[k] is None else acc[k] + g[k]
        st = term_stats(g)
        n_clipped += int(st["norm_total"] > CLIP_NORM)
        per_batch.append(st)
        del pred, g, weighted, l_char, l_lap, l_dists
    n = len(per_batch)
    mean_g = {k: acc[k] / n for k in TERMS}
    total_loss = sum(statistics.mean(v) for v in loss_vals.values())
    return {
        "n_batches": n,
        "loss_mean_weighted": {k: statistics.mean(v) for k, v in loss_vals.items()},
        "loss_share_value": {k: statistics.mean(v) / total_loss for k, v in loss_vals.items()},
        "frac_batches_total_norm_gt_clip": n_clipped / n,
        "per_batch": summarize(per_batch),
        "aggregate_mean_gradient": term_stats(mean_g),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=ROOT)
    ap.add_argument("--pretrained", type=Path, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None, help=f"default: {DEFAULT_CKPT_REL}")
    ap.add_argument("--points", default="pretrained,ft", help="subset dari pretrained,ft")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=2, help="turunkan ke 1 bila OOM")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--lambda-dists", type=float, default=None, help="default: nilai 08f (0.5)")
    ap.add_argument("--lap-weight", type=float, default=None, help="default: nilai 08f (0.25)")
    ap.add_argument("--synthetic", action="store_true", help="data sintetis (smoke test)")
    ap.add_argument("--size", type=int, default=64, help="ukuran sisi data sintetis")
    ap.add_argument("--dists-random", action="store_true", help="VGG DISTS tanpa bobot ImageNet (smoke test)")
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help=f"default: <data-root>/{DEFAULT_OUT_REL}")
    args = ap.parse_args(argv)

    import torch

    mod = pilot_module()
    from scripts.vfi_v2.losses_and_ema import VFILoss
    from scripts.vfi_v2.metrics_and_stats_1080p import DISTSMetric

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda diminta tetapi CUDA tidak tersedia")
    lam = mod.DEFAULT_LAMBDA_DISTS if args.lambda_dists is None else float(args.lambda_dists)
    lapw = mod.DEFAULT_LAP_WEIGHT if args.lap_weight is None else float(args.lap_weight)
    data_root = Path(args.data_root)
    pre_p = args.pretrained or (data_root / mod.DEFAULT_PRETRAINED_REL)
    mod.verify_sha256(pre_p, mod.LOCKED_FLOWNET_SHA256, "pretrained/flownet.pkl", skip=args.skip_sha_check)
    ckpt_p = args.checkpoint or (data_root / DEFAULT_CKPT_REL)
    points = [p.strip() for p in args.points.split(",") if p.strip()]
    bad = set(points) - {"pretrained", "ft"}
    if bad or not points:
        raise ValueError(f"--points tidak valid: {args.points!r}")
    if "ft" in points and not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint FT tidak ditemukan: {ckpt_p}")
    out_p = args.out or (data_root / DEFAULT_OUT_REL)

    dists = DISTSMetric(pretrained=not args.dists_random, use_bf16_backbone=False).to(device).eval()
    for p in dists.parameters():
        p.requires_grad_(False)
    criterion = VFILoss(dists, lambda_dists=lam, lap_weight=lapw, lap_levels=mod.DEFAULT_LAP_LEVELS)

    report = {
        "config": {
            "device": str(device), "batches": args.batches, "batch_size": args.batch_size, "seed": args.seed,
            "lambda_dists": lam, "lap_weight": lapw, "clip_norm": CLIP_NORM, "precision": "fp32",
            "data": "synthetic" if args.synthetic else "pilot300/ft_fullbg (epoch-0 aug)",
            "dists_pretrained": not args.dists_random,
            "trainable": list(mod.TRAINABLE_IFNET_MODULES),
            "checkpoint_ft": str(ckpt_p) if "ft" in points else None,
        },
        "points": {},
    }
    for point in points:
        torch.manual_seed(args.seed)
        model = build_model(mod, pre_p, ckpt_p if point == "ft" else None, device)
        batches = (
            synthetic_batches(args.batches, args.batch_size, args.size, args.seed)
            if args.synthetic
            else real_batches(mod, data_root, args.batches, args.batch_size, args.seed, args.skip_sha_check)
        )
        res = measure_point(model, criterion, batches, device, lam, lapw)
        report["points"][point] = res
        agg = res["aggregate_mean_gradient"]
        print(
            f"[{point}] n={res['n_batches']} | loss-share char/lap/dists="
            + "/".join(f"{res['loss_share_value'][k]:.2f}" for k in TERMS)
            + " | grad-share(proj) "
            + "/".join(f"{agg['share_proj_' + k]:.2f}" for k in TERMS)
            + f" | cos(char,dists)={agg['cos_char_dists']:+.3f} cos(lap,dists)={agg['cos_lap_dists']:+.3f}"
            + f" | ||g_total|| med={res['per_batch']['norm_total']['median']:.3g} clip>1: {res['frac_batches_total_norm_gt_clip']:.0%}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_p)
    print(f"[done] {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
