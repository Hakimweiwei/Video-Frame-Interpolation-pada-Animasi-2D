"""
Stage 07 v2 — evaluator 1080p (8-bit terkuantisasi) dan statistik.

Metrik per triplet (prediksi dikuantisasi ke grid 8-bit sebelum scoring):
  PSNR 1080p, SSIM Gaussian 11x11 (sigma=1.5) 1080p, DISTS 1080p, LPIPS-VGG 720p_aa (FP32),
  Sobel edge error 1080p. tOF (konsistensi temporal) dihitung per klip: compute_temporal_tof.

Statistik:
  * Bijeksi ID manifest (tiap triplet_id tepat sekali di manifest dan prediksi).
  * Agregasi unit = klip; group_cols dapat memisahkan strata (klip campuran HM/LM tidak
    ditimpa label: jika klip memuat >1 kategori dan strata tidak ikut dikelompokkan, error).
  * Bootstrap CI persentil 95%, B=5000 (paired).
  * Wilcoxon signed-rank + rank-biserial r (r>0 berarti metode A lebih baik).
  * Holm-Bonferroni.
  * RQ2: K==2 -> Mann-Whitney U; K>=3 -> Kruskal-Wallis, pada kontras per-klip (A-B);
    paired within-clip Wilcoxon (klip yang memuat dua strata); Spearman rho + bootstrap CI
    antara skor (gerak/tepi) per klip dan kontras.
  * Gerbang C3 terkunci: LOCKED_C3_GATE_RULES. Caller wajib menghitung delta-nya sendiri.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE_A_DIR = REPO_ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"
for _p in (str(STAGE_A_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dists_metric import DISTSMetric, gaussian_ssim_1080p_gpu  # noqa: E402

BOOTSTRAP_B = 5000
ALPHA = 0.05

# Gerbang C3 yang dikunci (paket #250, wave#272). Ambang tidak boleh diubah di kode pemanggil.
LOCKED_C3_GATE_RULES: Tuple[Dict[str, object], ...] = (
    {"name": "delta_hm_lpips_mean <= -0.010", "key": "delta_hm_lpips_mean", "op": "<=", "threshold": -0.010},
    {"name": "delta_hm_lpips_ci95_hi vs min_LPIPS(Pre s1.0,Pre s0.5) < 0",
     "key": "delta_hm_lpips_ci95_hi_vs_min_pre", "op": "<", "threshold": 0.0},
    {"name": "delta_hm_lpips_ci95_hi vs no-head < 0",
     "key": "delta_hm_lpips_ci95_hi_vs_nohead", "op": "<", "threshold": 0.0},
    {"name": "delta_lm_lpips_mean <= +0.003", "key": "delta_lm_lpips_mean", "op": "<=", "threshold": 0.003},
    {"name": "delta_lm_psnr_mean >= -0.15", "key": "delta_lm_psnr_mean", "op": ">=", "threshold": -0.15},
)


# ----------------------------------------------------------------------------
# Kuantisasi, metrik per frame
# ----------------------------------------------------------------------------
def quantize_u8_01(x: torch.Tensor) -> torch.Tensor:
    """Grid 8-bit: round(x*255)/255 di [0,1]."""
    return (x.clamp(0.0, 1.0) * 255.0).round().div(255.0)


def psnr_01(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = float(F.mse_loss(pred.float(), gt.float()).item())
    return 100.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)


def sobel_edge_error_rgb(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Sama dengan scripts/06_evaluate.py (L1 gradien arah-x dan arah-y per kanal)."""
    p = pred.float()
    g = gt.float()
    sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=p.device).view(1, 1, 3, 3)
    sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=p.device).view(1, 1, 3, 3)
    losses = []
    for c in range(3):
        pc = p[:, c : c + 1]
        gc = g[:, c : c + 1]
        losses.append(
            F.l1_loss(F.conv2d(pc, sx, padding=1), F.conv2d(gc, sx, padding=1))
            + F.l1_loss(F.conv2d(pc, sy, padding=1), F.conv2d(gc, sy, padding=1))
        )
    return float((sum(losses) / 3.0).item())


def to720_aa(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x.clamp(0.0, 1.0), size=(720, 1280), mode="bilinear", align_corners=False, antialias=True)


@torch.no_grad()
def compute_temporal_tof(
    pred_seq: Sequence[torch.Tensor],
    gt_seq: Sequence[torch.Tensor],
    flow_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> float:
    """
    tOF (J17): rata-rata |flow(pred_t, pred_t+1) - flow(gt_t, gt_t+1)| per piksel, atas semua pasangan.
    `flow_fn(x0, x1) -> [B,2,H,W]` disuntikkan (mis. RAFT beku).
    """
    if len(pred_seq) != len(gt_seq) or len(pred_seq) < 2:
        raise ValueError("pred_seq dan gt_seq harus sama panjang dan >= 2 frame")
    vals = []
    for t in range(len(pred_seq) - 1):
        fp = flow_fn(pred_seq[t], pred_seq[t + 1]).float()
        fg = flow_fn(gt_seq[t], gt_seq[t + 1]).float()
        vals.append(float((fp - fg).abs().mean().item()))
    return float(np.mean(vals))


class Evaluator1080p:
    """Pembungkus DISTS (1080p) dan LPIPS-VGG (720p_aa, FP32). Konstruksi berat: gunakan sekali."""

    def __init__(self, dists: Optional[DISTSMetric] = None, lpips_fn: Optional[nn.Module] = None,
                 device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.dists = dists if dists is not None else DISTSMetric(pretrained=True, use_bf16_backbone=False)
        self.dists = self.dists.to(self.device).eval()
        if lpips_fn is None:
            import lpips

            lpips_fn = lpips.LPIPS(net="vgg", verbose=False)
        self.lpips = lpips_fn.to(self.device).eval()

    @torch.no_grad()
    def score_frame(self, pred_01: torch.Tensor, gt_01: torch.Tensor) -> Dict[str, float]:
        if pred_01.shape != gt_01.shape or pred_01.ndim != 4 or pred_01.shape[1] != 3:
            raise ValueError(f"Harus [1,3,H,W] sama bentuk: {tuple(pred_01.shape)} vs {tuple(gt_01.shape)}")
        p = quantize_u8_01(pred_01.to(self.device))
        g = quantize_u8_01(gt_01.to(self.device))
        psnr = psnr_01(p, g)
        ssim = gaussian_ssim_1080p_gpu(p * 255.0, g * 255.0, win_size=11, sigma=1.5, data_range=255.0)
        dists = float(self.dists.forward_per_sample(p, g, require_grad=False).mean().item())
        lp = float(self.lpips(to720_aa(p) * 2.0 - 1.0, to720_aa(g) * 2.0 - 1.0).mean().item())
        edge = sobel_edge_error_rgb(p, g)
        return {"psnr": psnr, "ssim": ssim, "dists": dists, "lpips720": lp, "edge": edge}


# ----------------------------------------------------------------------------
# Bijeksi manifest
# ----------------------------------------------------------------------------
def verify_manifest_bijection(manifest: pd.DataFrame, prediction_ids: Iterable[str]) -> List[str]:
    """Pastikan himpunan triplet_id prediksi == manifest, masing-masing tepat sekali."""
    man_ids = manifest["triplet_id"].astype(str).tolist()
    if len(set(man_ids)) != len(man_ids):
        dup = sorted({x for x in man_ids if man_ids.count(x) > 1})
        raise ValueError(f"manifest memuat triplet_id duplikat: {dup[:10]}")
    pred_list = [str(x) for x in prediction_ids]
    if len(set(pred_list)) != len(pred_list):
        raise ValueError("prediksi memuat ID duplikat")
    missing = sorted(set(man_ids) - set(pred_list))
    extra = sorted(set(pred_list) - set(man_ids))
    if missing or extra:
        raise ValueError(f"bijeksi gagal: {len(missing)} hilang (contoh {missing[:5]}), {len(extra)} ekstra (contoh {extra[:5]})")
    return man_ids


def evaluate_predictions(
    manifest: pd.DataFrame,
    predictions: Mapping[str, torch.Tensor],
    load_gt: Callable[[pd.Series], torch.Tensor],
    evaluator: Evaluator1080p,
) -> pd.DataFrame:
    """Skor setiap triplet dalam manifest. `predictions[triplet_id]` = [1,3,H,W] float [0,1]."""
    ids = verify_manifest_bijection(manifest, predictions.keys())
    rows = []
    by_id = {str(r["triplet_id"]): r for _, r in manifest.iterrows()}
    for tid in ids:
        row = by_id[tid]
        gt = load_gt(row)
        m = evaluator.score_frame(predictions[tid], gt)
        m.update({"triplet_id": tid, "clip_id": str(row["clip_id"]),
                  "motion_category": str(row.get("motion_category", ""))})
        rows.append(m)
    return pd.DataFrame(rows)


def aggregate_clip_units(
    frame_df: pd.DataFrame,
    metrics: Sequence[str],
    group_cols: Sequence[str] = ("clip_id",),
) -> pd.DataFrame:
    """
    Unit analisis = klip (atau klip x strata bila group_cols memuat stratum).
    Jika `motion_category` ada tetapi tidak dikelompokkan dan sebuah klip memuat >1 kategori,
    fungsi menolak (error) agar label tidak tertimpa secara diam-diam.
    """
    group_cols = list(group_cols)
    if "clip_id" not in group_cols:
        raise ValueError("group_cols harus memuat 'clip_id'")
    agg = frame_df.groupby(group_cols, as_index=False)[list(metrics)].mean()
    if "motion_category" in frame_df.columns and "motion_category" not in group_cols:
        n_cat = frame_df.groupby("clip_id")["motion_category"].nunique()
        if bool((n_cat > 1).any()):
            bad = n_cat[n_cat > 1].index.tolist()[:5]
            raise ValueError(f"klip campuran HM/LM (contoh {bad}); gunakan group_cols=('clip_id','motion_category')")
        cat_map = frame_df.groupby("clip_id")["motion_category"].first()
        agg["motion_category"] = agg["clip_id"].map(cat_map)
    return agg


# ----------------------------------------------------------------------------
# Statistik
# ----------------------------------------------------------------------------
def bootstrap_ci_mean(values: Sequence[float], B: int = BOOTSTRAP_B, alpha: float = ALPHA, seed: int = 0) -> Dict[str, float]:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        raise ValueError("kosong")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(B, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"mean": float(x.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n": int(x.size), "B": B}


def rank_biserial(diff: np.ndarray, lower_is_better: bool) -> float:
    """
    r = (W+ - W-) / (W+ + W-) atas selisih terorientasi `fav`:
    fav = -diff jika lower_is_better, selain itu diff. r>0 => A lebih baik.
    """
    from scipy.stats import rankdata

    d = np.asarray(diff, dtype=np.float64)
    fav = -d if lower_is_better else d
    nz = fav[np.abs(fav) > 1e-12]
    if nz.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nz))
    w_pos = ranks[nz > 0].sum()
    w_neg = ranks[nz < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def paired_wilcoxon(a: Sequence[float], b: Sequence[float], lower_is_better: bool) -> Dict[str, float]:
    """Uji Wilcoxon berpasangan (A vs B). diff = A - B."""
    from scipy.stats import wilcoxon

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("panjang pasangan tidak sama")
    diff = a - b
    if np.all(np.abs(diff) <= 1e-12):
        return {"stat": 0.0, "p": 1.0, "r_rb": 0.0, "n": int(diff.size)}
    res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return {"stat": float(res.statistic), "p": float(res.pvalue),
            "r_rb": rank_biserial(diff, lower_is_better), "n": int(diff.size)}


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Penyesuaian Holm (step-down). Mengembalikan p-adjusted dalam urutan input."""
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj.tolist()


def spearman_bootstrap(x: Sequence[float], y: Sequence[float], B: int = BOOTSTRAP_B, seed: int = 0) -> Dict[str, object]:
    """Spearman rho dan CI 95% bootstrap (resampling pasangan)."""
    from scipy.stats import spearmanr

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if n < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"rho": float("nan"), "ci95": [float("nan"), float("nan")], "n": int(n)}
    rho = float(spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(B):
        i = rng.integers(0, n, size=n)
        xi, yi = x[i], y[i]
        if np.ptp(xi) == 0 or np.ptp(yi) == 0:
            continue
        rhos.append(float(spearmanr(xi, yi)[0]))
    lo, hi = np.quantile(rhos, [ALPHA / 2.0, 1.0 - ALPHA / 2.0]) if rhos else (float("nan"), float("nan"))
    return {"rho": rho, "ci95": [float(lo), float(hi)], "n": int(n)}


def rq2_interaction(
    unit_df: pd.DataFrame,
    method_a: str,
    method_b: str,
    metric: str,
    stratum_col: str = "motion_category",
    lower_is_better: bool = True,
    score_col: Optional[str] = None,
    seed: int = 0,
) -> Dict[str, object]:
    """
    Uji interaksi RQ2 untuk K >= 2 strata. Input format panjang dengan kolom:
    clip_id, <stratum_col>, method, <metric> (dan <score_col> opsional, skor gerak/tepi per klip).
    Kontras per klip: d = metric(method_a) - metric(method_b). `lower_is_better` hanya
    menentukan arah pelaporan; statistik dihitung pada d mentah.
    """
    from scipy.stats import kruskal, mannwhitneyu, wilcoxon

    needed = {"clip_id", stratum_col, "method", metric}
    if not needed.issubset(unit_df.columns):
        raise ValueError(f"unit_df kurang kolom: {sorted(needed - set(unit_df.columns))}")
    wide = unit_df.pivot_table(index=["clip_id", stratum_col], columns="method", values=metric, aggfunc="mean")
    if method_a not in wide.columns or method_b not in wide.columns:
        raise ValueError("metode tidak ditemukan pada unit_df")
    wide = wide.dropna(subset=[method_a, method_b]).reset_index()
    wide["contrast"] = wide[method_a] - wide[method_b]

    strata = sorted(wide[stratum_col].dropna().unique().tolist())
    k = len(strata)
    if k < 2:
        raise ValueError(f"RQ2 memerlukan >= 2 strata, dapat {strata}")
    groups = [wide.loc[wide[stratum_col] == s, "contrast"].to_numpy() for s in strata]

    out: Dict[str, object] = {
        "strata": [str(s) for s in strata],
        "K": k,
        "lower_is_better": bool(lower_is_better),
        "n_per_stratum": [int(g.size) for g in groups],
        "mean_contrast": {},
        "ci95": {},
    }
    for i, (s, g) in enumerate(zip(strata, groups)):
        ci = bootstrap_ci_mean(g, seed=seed + i)
        out["mean_contrast"][str(s)] = ci["mean"]
        out["ci95"][str(s)] = [ci["ci_lo"], ci["ci_hi"]]

    if k == 2:
        u = mannwhitneyu(groups[0], groups[1], alternative="two-sided")
        out.update(test="mannwhitney_u", stat=float(u.statistic), p=float(u.pvalue))
    else:
        try:
            h = kruskal(*groups)
            out.update(test="kruskal_wallis", stat=float(h.statistic), p=float(h.pvalue))
        except ValueError as exc:  # semua nilai identik
            out.update(test="kruskal_wallis", stat=float("nan"), p=1.0, note=str(exc))

    # Paired within-clip: klip yang memuat dua strata (kontras strata[0] - strata[1])
    if k == 2:
        piv = wide.pivot_table(index="clip_id", columns=stratum_col, values="contrast")
        both = piv.dropna()
        if len(both) >= 1:
            d = both[strata[0]].to_numpy() - both[strata[1]].to_numpy()
            if np.all(np.abs(d) <= 1e-12):
                out["paired_within_clip"] = {"n": int(d.size), "stat": 0.0, "p": 1.0}
            else:
                w = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
                out["paired_within_clip"] = {"n": int(d.size), "stat": float(w.statistic), "p": float(w.pvalue)}
        else:
            out["paired_within_clip"] = {"n": 0}

    if score_col is not None:
        if score_col not in unit_df.columns:
            raise ValueError(f"score_col {score_col!r} tidak ada di unit_df")
        sc = unit_df.groupby(["clip_id", stratum_col], as_index=False)[score_col].mean()
        merged = wide.merge(sc, on=["clip_id", stratum_col])
        out["spearman_score_vs_contrast"] = spearman_bootstrap(
            merged[score_col].to_numpy(), merged["contrast"].to_numpy(), seed=seed
        )
    return out


def gate_c3(summary: Mapping[str, float], rules: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """
    Pemeriksa gerbang C3 generik. Setiap aturan: {"name", "key", "op" in {">=","<=",">","<"}, "threshold"}.
    Ambang harus diberikan eksplisit oleh pemanggil.
    """
    ops = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, "<": lambda a, b: a < b}
    if not rules:
        raise ValueError("aturan C3 kosong: ambang harus ditetapkan eksplisit")
    results = []
    for r in rules:
        name, key, op, thr = r["name"], r["key"], r["op"], float(r["threshold"])
        if key not in summary:
            results.append({"name": name, "pass": False, "reason": f"kunci {key!r} tidak ada"})
            continue
        val = float(summary[key])
        results.append({"name": name, "value": val, "threshold": thr, "op": op, "pass": bool(ops[op](val, thr))})
    return {"pass": all(x["pass"] for x in results), "checks": results}


def evaluate_locked_c3_gate(summary: Mapping[str, float]) -> Dict[str, object]:
    """Gerbang C3 dengan aturan terkunci. Kunci `summary` wajib berisi delta yang sudah dihitung pemanggil."""
    return gate_c3(summary, LOCKED_C3_GATE_RULES)
