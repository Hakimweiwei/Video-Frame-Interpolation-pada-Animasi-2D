"""
Stage 09 v2 — Publication-Grade 300 DPI Bab IV Figure & Table Generator (VFI Animasi 2D v2 R3).

Generates up to 6 publication figures (300 DPI) + `BAB4_V2_R3_TABLES_AND_SUMMARY.md`:
  1. `fig01_v2_dataset_split_and_hdr_curation.png`      (from frozen `split_manifest_v2.json` & `derived_test_evaluation_strata_v2.csv`)
  2. `fig02_v2_stage_a_c1_c2_ablation_progression.png`  (from `stage_c_factorial_summary.json` & `stage_c2_summary.json`)
  3. `fig03_v2_r3_20epoch_training_convergence.png`     (from `training_history_v2_r3.csv`)
  4. `fig04_v2_rq1_test_methods_and_bootstrap_ci.png`   (from `07_EVALUATION/v2_r3/{summary_metrics_all_methods_v2.csv, statistical_tests_rq1_v2.csv, locked_c3_gate_verdict_v2.json}`)
  5. `fig05_v2_per_franchise_and_unseen_consistency.png`(from `07_EVALUATION/v2_r3/{per_franchise_descriptive_v2.csv, summary_metrics_all_methods_v2.csv}`)
  6. `fig06_v2_rq2_motion_edge_3x3_and_400px_regime.png`(from `07_EVALUATION/v2_r3/{motion_edge_rq2_v2.csv, rq2_interaction_tests_v2.json, summary_metrics_all_methods_v2.csv}`)
  7. `BAB4_V2_R3_TABLES_AND_SUMMARY.md`

Modes:
  - `--pretrain-only`: renders ONLY `fig01_v2` and `fig02_v2` into `--out-dir` (`09_FIGURES/v2_r3/`).
  - `--smoke`: runs full 6-figure + Markdown generation on synthetic contract CSVs inside
    `tempfile.TemporaryDirectory` (`0` repo mutations, verifies every PNG via PIL).
  - Default (post-Colab + Stage 06–07): renders all 6 figures + `BAB4_V2_R3_TABLES_AND_SUMMARY.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
V2_DIR = ROOT / "04_TRIPLETS" / "v2"
STAGE_C1_SUM = ROOT / "08_VISUAL_COMPARISON" / "stage_c_pilot" / "stage_c_factorial_summary.json"
STAGE_C2_SUM = ROOT / "08_VISUAL_COMPARISON" / "stage_c2_rife_ablation" / "stage_c2_summary.json"
DEFAULT_EVAL_DIR = ROOT / "07_EVALUATION" / "v2_r3"
DEFAULT_HISTORY_CSV = ROOT / "06_CHECKPOINTS" / "colab_v2_r3" / "checkpoints_v2_r3" / "training_history_v2_r3.csv"
DEFAULT_OUT_DIR = ROOT / "09_FIGURES" / "v2_r3"

DPI = 300
PALETTE = {
    "navy": "#1F3A5F",
    "teal": "#2A9D8F",
    "amber": "#E9A03B",
    "coral": "#D95D39",
    "slate": "#6C757D",
    "purple": "#6D597A",
    "sky": "#4EA8DE",
    "green": "#2E7D32",
    "red": "#C62828",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
    }
)


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ==============================================================================
# FIG 01: V2 DATASET SPLIT (10/3/4) & HDR CURATION / UNSEEN AUDIT
# ==============================================================================
def make_fig01_dataset_split_and_hdr(
    split_manifest_path: Path,
    derived_test_csv: Path,
    out_path: Path,
) -> Path:
    sm = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    dt = pd.read_csv(derived_test_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Panel A: Stacked bar by split (strict_clean, extreme_motion, hard_nonlinear)
    splits = ["train", "val", "test"]
    labels = [
        f"Train\n({len(sm['train']['groups'])} grup, {sm['train']['clips']:,} klip)",
        f"Val\n({len(sm['val']['groups'])} grup, {sm['val']['clips']:,} klip)",
        f"Test\n({len(sm['test']['groups'])} grup, {sm['test']['clips']:,} klip)",
    ]
    s_clean = np.array([sm[s]["strata"]["strict_clean"] for s in splits], dtype=float)
    s_ext = np.array([sm[s]["strata"]["extreme_motion"] for s in splits], dtype=float)
    s_hn = np.array([sm[s]["strata"]["hard_nonlinear"] for s in splits], dtype=float)
    totals = s_clean + s_ext + s_hn
    x = np.arange(len(splits))

    ax1.bar(x, s_clean, width=0.56, label="strict_clean (SDR)", color=PALETTE["navy"])
    ax1.bar(x, s_ext, width=0.56, bottom=s_clean, label="extreme_motion (SDR)", color=PALETTE["amber"])
    ax1.bar(x, s_hn, width=0.56, bottom=s_clean + s_ext, label="hard_nonlinear (rescue <=35)", color=PALETTE["coral"])

    for i, tot in enumerate(totals):
        pct = 100.0 * tot / totals.sum()
        ax1.text(i, tot + 900, f"{int(tot):,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Jumlah Triplet SDR v2")
    ax1.set_ylim(0, totals.max() * 1.18)
    ax1.set_title("(a) Partisi GroupKFold v2 Anti-Leakage (10 / 3 / 4 Waralaba)")
    ax1.legend(loc="upper right", fontsize=8.8)

    # Panel B: Curation Funnel & Test Visual-Exposure Breakdown
    n_unseen_ep = int(dt["is_unseen_episode_visual_diag"].astype(str).str.lower().isin(["true", "1"]).sum())
    n_unseen_ser = int(dt["is_unseen_series_episode_visual_diag"].astype(str).str.lower().isin(["true", "1"]).sum())
    n_new_rescue = int(dt["is_new_v2_rescue_not_in_v1"].astype(str).str.lower().isin(["true", "1"]).sum())
    n_hdr_train = int(sm["quarantine_counts"]["train"])

    cats = [
        "Train v1 Awal\n(tercampur HDR)",
        "Train v2 SDR\n(123 HDR dikarantina)",
        "Bundel Colab R3\n(0% MotionAsym)",
        "Test v2 Total\n(0% HDR, beku)",
        "Test Unseen\nSeries+Ep",
        "Test Unseen\nEpisode Murni",
    ]
    vals = [46110, int(sm["train"]["triplets"]), 44590, int(sm["test"]["triplets"]), n_unseen_ser, n_unseen_ep]
    cols = [PALETTE["slate"], PALETTE["sky"], PALETTE["teal"], PALETTE["navy"], PALETTE["purple"], PALETTE["green"]]
    y = np.arange(len(cats))
    ax2.barh(y, vals, height=0.58, color=cols)
    ax2.invert_yaxis()
    for i, v in enumerate(vals):
        ax2.text(v + 700, i, f"{v:,}", va="center", ha="left", fontsize=9.2, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.8)
    ax2.set_xlabel("Jumlah Triplet")
    ax2.set_xlim(0, max(vals) * 1.18)
    ax2.set_title(f"(b) Pemurnian Korpus v2 (HDR={n_hdr_train} klip; Rescue Test Baru={n_new_rescue})")

    fig.suptitle("Stage 02–03 v2: Distribusi Dataset SDR BT.709, Karantina HDR, & Audit Unseen", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_path)


# ==============================================================================
# FIG 02: STAGE A -> PILOT C1 -> STAGE C2-RIFE ABLATION PROGRESSION (VAL-600)
# ==============================================================================
def make_fig02_ablation_progression(
    c1_summary_path: Path,
    c2_summary_path: Path,
    out_path: Path,
) -> Path:
    c1 = json.loads(c1_summary_path.read_text(encoding="utf-8"))
    c2 = json.loads(c2_summary_path.read_text(encoding="utf-8"))

    c1_hm = c1["phase3_single_pass_eval_and_c3_gate"]["split_means"]["HM_211"]
    c1_lm = c1["phase3_single_pass_eval_and_c3_gate"]["split_means"]["LM_389"]
    c2_hm = c2["substage3_val600_eval_and_c3_gate"]["split_means"]["HM_211"]
    c2_lm = c2["substage3_val600_eval_and_c3_gate"]["split_means"]["LM_389"]

    # Chronological progression on identical Val-600 FP32 scorer
    methods = [
        ("Pre s=1.0\n(Baseline)", c2_hm["baselines"]["pre_s10"]["lpips"], 0.0, c2_hm["baselines"]["pre_s10"]["dists"], 0.0, PALETTE["slate"]),
        ("Pre s=0.5\n(Scale 0.5)", c2_hm["baselines"]["pre_s05"]["lpips"], 0.0, c2_hm["baselines"]["pre_s05"]["dists"], 0.0, PALETTE["slate"]),
        ("Pre Adapt.\n(Routing)", c2_hm["baselines"]["pre_adaptive_nohead"]["lpips"], 0.0, c2_hm["baselines"]["pre_adaptive_nohead"]["dists"], 0.0, PALETTE["sky"]),
        ("RAFT\n(No-Head)", c2_hm["baselines"]["raft_nohead"]["lpips"], 0.0, c2_hm["baselines"]["raft_nohead"]["dists"], 0.0, PALETTE["amber"]),
        ("C1 R1 (O0)\nFrozen+Ref", c1_hm["arms_3seed"]["R1_s10_refinenet"]["lpips"]["mean3"], c1_hm["arms_3seed"]["R1_s10_refinenet"]["lpips"]["sd3"], c1_hm["arms_3seed"]["R1_s10_refinenet"]["dists"]["mean3"], c1_hm["arms_3seed"]["R1_s10_refinenet"]["dists"]["sd3"], PALETTE["purple"]),
        ("C2 G1b (O1)\nRAFT+UNet", c2_hm["runs"]["G1b_raft_splat_optfixed__seed42"]["lpips"], 0.0, c2_hm["runs"]["G1b_raft_splat_optfixed__seed42"]["dists"], 0.0, PALETTE["coral"]),
        ("C2 R1b (O1)\nFrozen+Ref", c2_hm["runs"]["R1b_s10_frozen_optfixed__seed42"]["lpips"], 0.0, c2_hm["runs"]["R1b_s10_frozen_optfixed__seed42"]["dists"], 0.0, PALETTE["navy"]),
        ("C2 R3 (O1)\n3-Seed MVP", c2_hm["winner_3seed"]["lpips"]["mean3"], c2_hm["winner_3seed"]["lpips"]["sd3"], c2_hm["winner_3seed"]["dists"]["mean3"], c2_hm["winner_3seed"]["dists"]["sd3"], PALETTE["teal"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8))

    # Panel A: Dual metric comparison (HM LPIPS & HM DISTS, lower is better)
    x = np.arange(len(methods))
    w = 0.36
    lps = [m[1] for m in methods]
    lp_sds = [m[2] for m in methods]
    dis = [m[3] for m in methods]
    di_sds = [m[4] for m in methods]

    ax1.bar(x - w / 2, lps, width=w, yerr=lp_sds, capsize=3, color=PALETTE["navy"], label="HM LPIPS 720p (FP32) ↓")
    ax1.bar(x + w / 2, dis, width=w, yerr=di_sds, capsize=3, color=PALETTE["teal"], label="HM DISTS 1080p ↓")
    ax1.axhline(c2_hm["baselines"]["pre_s10"]["lpips"] - 0.010, color=PALETTE["red"], linestyle=":", linewidth=1.3, label="Target C3 LPIPS (-0.010)")
    for i, (lp, di) in enumerate(zip(lps, dis)):
        ax1.text(i - w / 2, lp + 0.003, f"{lp:.4f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
        ax1.text(i + w / 2, di + 0.003, f"{di:.4f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=8.0)
    ax1.set_ylim(0.30, 0.46)
    ax1.set_ylabel("Skor Perseptual (Lebih Rendah = Lebih Baik)")
    ax1.set_title("(a) Evolusi Ablasi HM_211 pada Val-600 (N=211)")
    ax1.legend(loc="upper left", fontsize=8.2)

    # Panel B: LM_389 Guardrail Safety Plane (ΔLM PSNR vs ΔLM LPIPS relative to Pre s=1.0)
    b_lp = c2_lm["baselines"]["pre_s10"]["lpips"]
    b_ps = c2_lm["baselines"]["pre_s10"]["psnr"]
    pts = [
        ("Pre s=0.5", c2_lm["baselines"]["pre_s05"]["psnr"] - b_ps, c2_lm["baselines"]["pre_s05"]["lpips"] - b_lp, PALETTE["red"], "x"),
        ("C1 R2 (s=0.5)", c1_lm["arms_3seed"]["R2_s05_refinenet"]["psnr"]["mean3"] - b_ps, c1_lm["arms_3seed"]["R2_s05_refinenet"]["lpips"]["mean3"] - b_lp, PALETTE["coral"], "s"),
        ("RAFT No-Head", c2_lm["baselines"]["raft_nohead"]["psnr"] - b_ps, c2_lm["baselines"]["raft_nohead"]["lpips"] - b_lp, PALETTE["amber"], "^"),
        ("C2 G1b (RAFT)", c2_lm["runs"]["G1b_raft_splat_optfixed__seed42"]["psnr"] - b_ps, c2_lm["runs"]["G1b_raft_splat_optfixed__seed42"]["lpips"] - b_lp, PALETTE["amber"], "D"),
        ("Pre Adaptive", c2_lm["baselines"]["pre_adaptive_nohead"]["psnr"] - b_ps, c2_lm["baselines"]["pre_adaptive_nohead"]["lpips"] - b_lp, PALETTE["sky"], "o"),
        ("C1 R1 (O0)", c1_lm["arms_3seed"]["R1_s10_refinenet"]["psnr"]["mean3"] - b_ps, c1_lm["arms_3seed"]["R1_s10_refinenet"]["lpips"]["mean3"] - b_lp, PALETTE["purple"], "o"),
        ("C2 R1b (O1)", c2_lm["runs"]["R1b_s10_frozen_optfixed__seed42"]["psnr"] - b_ps, c2_lm["runs"]["R1b_s10_frozen_optfixed__seed42"]["lpips"] - b_lp, PALETTE["navy"], "o"),
        ("C2 R3 (3-Seed MVP)", c2_lm["winner_3seed"]["psnr"]["mean3"] - b_ps, c2_lm["winner_3seed"]["lpips"]["mean3"] - b_lp, PALETTE["teal"], "*"),
    ]
    # Shaded PASS guardrail zone STRICTLY in bottom-right quadrant: x >= -0.15 AND y <= +0.003
    ax2.fill_between([-0.15, 0.22], -0.0035, 0.003, color=PALETTE["green"], alpha=0.14, label="Zona Aman Pagar LM (C3 PASS: x >= -0.15 & y <= +0.003)")
    ax2.axvline(-0.15, color=PALETTE["red"], linestyle="--", linewidth=1.2)
    ax2.axhline(0.003, color=PALETTE["red"], linestyle="--", linewidth=1.2)
    ax2.axvline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=0.9)
    ax2.axhline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=0.9)

    offsets = {
        "Pre s=0.5": (0.015, 0.0005),
        "C1 R2 (s=0.5)": (0.015, -0.0009),
        "RAFT No-Head": (-0.065, -0.0012),
        "C2 G1b (RAFT)": (-0.055, 0.0007),
        "Pre Adaptive": (0.014, 0.0004),
        "C1 R1 (O0)": (-0.115, -0.0009),
        "C2 R1b (O1)": (0.014, -0.0006),
        "C2 R3 (3-Seed MVP)": (0.014, -0.0003),
    }
    for nm, dx, dy, col, mk in pts:
        ms = 160 if mk == "*" else 65
        ax2.scatter([dx], [dy], color=col, marker=mk, s=ms, zorder=5, edgecolors="black" if mk == "*" else None, linewidths=0.7)
        ox, oy = offsets.get(nm, (0.01, 0.0003))
        ax2.text(dx + ox, dy + oy, nm, fontsize=8.2, fontweight="bold" if "MVP" in nm else "normal")

    ax2.set_xlim(-0.55, 0.22)
    ax2.set_ylim(-0.0035, 0.010)
    ax2.set_xlabel("ΔLM PSNR vs Pre s=1.0 (dB) ↑  [Batas >= -0.15 dB]")
    ax2.set_ylabel("ΔLM LPIPS vs Pre s=1.0 ↓  [Batas <= +0.003]")
    ax2.set_title("(b) Kepatuhan Pagar LM_389 (N=389) — R3 Aman & Memperbaiki LM")
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("Ablasi Stage A → Pilot C1 → Stage C2-RIFE pada Val-600 (1080p FP32 Matched)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_path)


# ==============================================================================
# FIG 03: R3 20-EPOCH COLAB TRAINING CONVERGENCE
# ==============================================================================
def make_fig03_training_convergence(history_csv: Path, out_path: Path) -> Path:
    df = pd.read_csv(history_csv)
    pre10 = df[(df["epoch"] == 0) & (df["model"] == "pre_s10")].iloc[0] if ((df["epoch"] == 0) & (df["model"] == "pre_s10")).any() else None
    pread = df[(df["epoch"] == 0) & (df["model"] == "pre_adaptive_nohead")].iloc[0] if ((df["epoch"] == 0) & (df["model"] == "pre_adaptive_nohead")).any() else None
    r3 = df[df["model"] == "r3_ema"].sort_values("epoch")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    ep = r3["epoch"].values

    # (0,0) HM_LPIPS & LM_LPIPS
    ax = axes[0, 0]
    ax.plot(ep, r3["HM_LPIPS"], marker="o", color=PALETTE["navy"], linewidth=2.0, label="R3 EMA HM_LPIPS")
    if pre10 is not None:
        ax.axhline(float(pre10["HM_LPIPS"]), color=PALETTE["slate"], linestyle="--", label=f"Pre s=1.0 ({pre10['HM_LPIPS']:.4f})")
    if pread is not None:
        ax.axhline(float(pread["HM_LPIPS"]), color=PALETTE["sky"], linestyle=":", label=f"Pre Adaptive ({pread['HM_LPIPS']:.4f})")
    best_i = int(np.argmin(r3["HM_LPIPS"].values))
    ax.scatter([ep[best_i]], [r3["HM_LPIPS"].values[best_i]], color=PALETTE["coral"], s=130, marker="*", zorder=6, label=f"Best Ep {int(ep[best_i])}")
    ax.set_title("(a) Konvergensi HM LPIPS 720p ↓")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("HM LPIPS ↓")
    ax.legend(fontsize=8.2)

    # (0,1) HM_DISTS & ALL DISTS
    ax = axes[0, 1]
    ax.plot(ep, r3["HM_DISTS"], marker="s", color=PALETTE["teal"], linewidth=2.0, label="R3 EMA HM_DISTS")
    ax.plot(ep, r3["DISTS"], marker="^", color=PALETTE["purple"], linewidth=1.6, linestyle="--", label="R3 EMA ALL DISTS")
    if pre10 is not None:
        ax.axhline(float(pre10["HM_DISTS"]), color=PALETTE["slate"], linestyle="--", label=f"Pre s=1.0 HM ({pre10['HM_DISTS']:.4f})")
    ax.set_title("(b) Konvergensi DISTS 1080p ↓")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("DISTS ↓")
    ax.legend(fontsize=8.2)

    # (1,0) HM_PSNR & LM_PSNR
    ax = axes[1, 0]
    ax.plot(ep, r3["HM_PSNR"], marker="o", color=PALETTE["navy"], linewidth=2.0, label="R3 EMA HM_PSNR")
    ax2_r = ax.twinx()
    ax2_r.plot(ep, r3["LM_PSNR"], marker="s", color=PALETTE["green"], linewidth=1.8, linestyle="--", label="R3 EMA LM_PSNR (kanan)")
    if pre10 is not None:
        ax2_r.axhline(float(pre10["LM_PSNR"]) - 0.15, color=PALETTE["red"], linestyle=":", linewidth=1.2, label="Batas LM -0.15 dB")
    ax.set_title("(c) HM PSNR & Pagar LM PSNR ↑")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("HM PSNR (dB) ↑", color=PALETTE["navy"])
    ax2_r.set_ylabel("LM PSNR (dB) ↑", color=PALETTE["green"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="best")

    # (1,1) val_loss
    ax = axes[1, 1]
    ax.plot(ep, r3["val_loss"], marker="D", color=PALETTE["coral"], linewidth=2.0, label="R3 EMA Val VFILoss")
    if pre10 is not None:
        ax.axhline(float(pre10["val_loss"]), color=PALETTE["slate"], linestyle="--", label=f"Pre s=1.0 ({pre10['val_loss']:.4f})")
    ax.set_title("(d) Val Composite VFILoss ↓")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("VFILoss ↓")
    ax.legend(fontsize=8.2)

    n_ep = int(ep.max()) if len(ep) else 0
    ep_lbl = f"{n_ep} Epoch " if n_ep > 0 else ""
    fig.suptitle(f"Konvergensi Full Training {ep_lbl}R3 Adaptive Joint RIFE (Val-600 1080p tiap Epoch)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_path)


# ==============================================================================
# FIG 04: RQ1 TEST METHODS & CLIP-CLUSTER BOOTSTRAP 95% CI
# ==============================================================================
def make_fig04_rq1_test_and_ci(
    summary_csv: Path,
    stats_csv: Path,
    c3_json_path: Optional[Path],
    out_path: Path,
) -> Path:
    df_sum = pd.read_csv(summary_csv)
    df_st = pd.read_csv(stats_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5))

    # Panel A: Grouped bar of LPIPS across key subsets
    key_subsets = [s for s in ("all_8938", "HM_high_tercile", "LM_low_mid_tercile") if s in set(df_sum["subset"])]
    methods = list(dict.fromkeys(df_sum["method"].tolist()))
    x = np.arange(len(key_subsets))
    bw = 0.72 / max(len(methods), 1)
    colors = [PALETTE["slate"], PALETTE["sky"], PALETTE["teal"], PALETTE["amber"], PALETTE["purple"]]

    for idx, meth in enumerate(methods):
        sub_m = df_sum[df_sum["method"] == meth].set_index("subset")
        ys = [float(sub_m.loc[s, "lpips_mean"]) if s in sub_m.index else np.nan for s in key_subsets]
        pos = x - 0.36 + (idx + 0.5) * bw
        ax1.bar(pos, ys, width=bw * 0.92, label=meth, color=colors[idx % len(colors)])
        for px, py in zip(pos, ys):
            if np.isfinite(py):
                ax1.text(px, py + 0.004, f"{py:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([s.replace("_", "\n") for s in key_subsets])
    ax1.set_ylabel("LPIPS-VGG 720p (FP32) ↓")
    ax1.set_ylim(0, float(df_sum["lpips_mean"].max()) * 1.25)
    ax1.set_title("(a) Perbandingan Metode pada Test Set v2 (RQ1)")
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel B: Forest plot of LPIPS & DISTS paired bootstrap 95% CI (prioritize key subsets)
    prio_subsets = [
        "all_8938", "HM_high_tercile", "LM_low_mid_tercile",
        "flow_lt_400px", "flow_ge_400px", "unseen_episode_523",
    ]
    st_f = df_st[df_st["metric"].isin(["lpips", "dists"])].copy()
    st_f["_prio"] = st_f["subset"].map({s: idx for idx, s in enumerate(prio_subsets)}).fillna(99)
    st_f = st_f.sort_values(["_prio", "metric", "comparison"]).head(10).reset_index(drop=True)
    y = np.arange(len(st_f))
    ax2.axvline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=1.1)
    ax2.axvline(-0.010, color=PALETTE["red"], linestyle=":", linewidth=1.2, label="Ambang C3 (-0.010)")

    for i, r in st_f.iterrows():
        diff = float(r["mean_diff_a_minus_b"])
        lo = float(r["ci95_lo"])
        hi = float(r["ci95_hi"])
        if not (np.isfinite(diff) and np.isfinite(lo) and np.isfinite(hi)):
            continue
        col = PALETTE["teal"] if hi < 0.0 else (PALETTE["coral"] if lo > 0.0 else PALETTE["amber"])
        ax2.errorbar(diff, i, xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]], fmt="o", color=col, capsize=4, linewidth=1.8)
        p_val = float(r["p_holm"]) if np.isfinite(r["p_holm"]) else float("nan")
        r_val = float(r["rank_biserial_r"]) if np.isfinite(r["rank_biserial_r"]) else float("nan")
        ax2.text(hi + 0.0005, i, f"{diff:+.4f} (pH={p_val:.1e}, r={r_val:+.2f})", va="center", fontsize=7.8)

    ax2.set_yticks(y)
    ax2.set_yticklabels(
        [f"{str(r['comparison']).replace('_vs_', ' vs ')}\n[{r['subset']} | {r['metric']}]" for _, r in st_f.iterrows()],
        fontsize=7.8,
    )
    ax2.invert_yaxis()
    ax2.set_xlabel("Selisih Berpasangan A - B (95% Clip-Cluster Bootstrap CI; < 0 = A Lebih Baik)")
    c3_lbl = ""
    if c3_json_path and c3_json_path.is_file():
        c3d = json.loads(c3_json_path.read_text(encoding="utf-8"))
        c3_lbl = f" | C3={'PASS' if c3d.get('pass') else 'FAIL'}"
    ax2.set_title(f"(b) Forest Plot 95% Bootstrap CI & Holm–Bonferroni{c3_lbl}")
    ax2.legend(loc="lower left", fontsize=8.2)

    fig.suptitle("Evaluasi Konfirmasi Test Set v2 (RQ1): Metrik Perseptual & Inferensi Non-Parametrik", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_path)


# ==============================================================================
# FIG 05: PER-FRANCHISE & UNSEEN EPISODE CONSISTENCY
# ==============================================================================
def make_fig05_franchise_and_unseen(
    franchise_csv: Path,
    summary_csv: Path,
    out_path: Path,
) -> Path:
    df_f = pd.read_csv(franchise_csv)
    df_s = pd.read_csv(summary_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))

    franchises = sorted(df_f["Series_Group_ID"].unique())
    methods = list(dict.fromkeys(df_f["method"].tolist()))
    colors = [PALETTE["slate"], PALETTE["sky"], PALETTE["teal"], PALETTE["amber"], PALETTE["purple"]]

    # Panel A: Per-franchise LPIPS
    x = np.arange(len(franchises))
    bw = 0.72 / max(len(methods), 1)
    for idx, meth in enumerate(methods):
        sub = df_f[df_f["method"] == meth].set_index("Series_Group_ID")
        ys = [float(sub.loc[f, "lpips"]) if f in sub.index else np.nan for f in franchises]
        ax1.bar(x - 0.36 + (idx + 0.5) * bw, ys, width=bw * 0.92, label=meth, color=colors[idx % len(colors)])
    ax1.set_xticks(x)
    ax1.set_xticklabels([f.replace("_", "\n") for f in franchises], fontsize=8.5)
    ax1.set_ylabel("LPIPS-VGG 720p (FP32) ↓")
    ax1.set_title("(a) Konsistensi Lintas 4 Waralaba Test (Out-of-Distribution)")
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel B: Unseen & New-Rescue subsets
    u_subs = [s for s in ("all_8938", "unseen_episode_523", "unseen_series_episode_1211", "unseen_clip_573", "new_v2_rescue_152") if s in set(df_s["subset"])]
    xu = np.arange(len(u_subs))
    for idx, meth in enumerate(methods):
        sub = df_s[df_s["method"] == meth].set_index("subset")
        ys = [float(sub.loc[s, "lpips_mean"]) if s in sub.index else np.nan for s in u_subs]
        ax2.plot(xu, ys, marker="o", linewidth=2.0, label=meth, color=colors[idx % len(colors)])
    ax2.set_xticks(xu)
    ax2.set_xticklabels([s.replace("_", "\n") for s in u_subs], fontsize=8.0)
    ax2.set_ylabel("LPIPS-VGG 720p (FP32) ↓")
    ax2.set_title("(b) Audit Bebas Paparan Visual (523 Unseen Ep) & Rescue Baru")
    ax2.legend(loc="best", fontsize=8.2)

    fig.suptitle("Konsistensi Generalisasi Test Set v2 per Waralaba & Irisan Unseen Murni", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_path)


# ==============================================================================
# FIG 06: RQ2 MOTION x EDGE 3x3 HEATMAP & <400px vs >=400px REGIME
# ==============================================================================
def make_fig06_rq2_and_400px(
    rq2_csv: Path,
    summary_csv: Path,
    rq2_json_path: Optional[Path],
    out_path: Path,
) -> Path:
    df_r = pd.read_csv(rq2_csv)
    df_s = pd.read_csv(summary_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    # Panel A: 3x3 heatmap of ΔLPIPS (best R3 candidate minus pre_s10)
    methods = list(dict.fromkeys(df_r["method"].tolist()))
    cand_m = next((m for m in methods if "r3" in m.lower()), methods[-1])
    base_m = "pre_s10" if "pre_s10" in methods else methods[0]
    m_order = ["low", "middle", "high"]
    e_order = ["low", "middle", "high"]

    mat = np.full((3, 3), np.nan)
    cnts = np.zeros((3, 3), dtype=int)
    c_df = df_r[df_r["method"] == cand_m].set_index(["motion_tercile_v2", "edge_tercile_v2"])
    b_df = df_r[df_r["method"] == base_m].set_index(["motion_tercile_v2", "edge_tercile_v2"])
    for i, mv in enumerate(m_order):
        for j, ev in enumerate(e_order):
            if (mv, ev) in c_df.index and (mv, ev) in b_df.index:
                mat[i, j] = float(c_df.loc[(mv, ev), "lpips"]) - float(b_df.loc[(mv, ev), "lpips"])
                cnts[i, j] = int(c_df.loc[(mv, ev), "n_triplets"])

    vlim = max(0.005, float(np.nanmax(np.abs(mat)))) if np.isfinite(mat).any() else 0.01
    im = ax1.imshow(mat, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto")
    for i in range(3):
        for j in range(3):
            if np.isfinite(mat[i, j]):
                ax1.text(j, i, f"{mat[i, j]:+.4f}\n(n={cnts[i, j]})", ha="center", va="center", fontsize=9.0, fontweight="bold")
    ax1.set_xticks(range(3))
    ax1.set_xticklabels([f"Edge: {e}" for e in e_order])
    ax1.set_yticks(range(3))
    ax1.set_yticklabels([f"Motion: {m}" for m in m_order])
    ax1.grid(False)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="ΔLPIPS (<0 = Kandidat Lebih Baik)")
    rq2_note = ""
    if rq2_json_path and rq2_json_path.is_file():
        rq2_doc = json.loads(rq2_json_path.read_text(encoding="utf-8"))
        me_block = rq2_doc.get("motion_edge_lpips") if isinstance(rq2_doc.get("motion_edge_lpips"), dict) else {}
        p_kw = me_block.get("p", rq2_doc.get("kruskal_p", rq2_doc.get("p")))
        if p_kw is not None and np.isfinite(float(p_kw)):
            rq2_note = f" (p={float(p_kw):.2e})"
    ax1.set_title(f"(a) Matriks RQ2 3×3: {cand_m} − {base_m}{rq2_note}")

    # Panel B: <400px vs >=400px coarse RIFE flow-probe regime comparison
    reg_subs = [s for s in ("flow_lt_400px", "flow_ge_400px") if s in set(df_s["subset"])]
    xr = np.arange(len(reg_subs))
    all_m = list(dict.fromkeys(df_s["method"].tolist()))
    bw = 0.72 / max(len(all_m), 1)
    colors = [PALETTE["slate"], PALETTE["sky"], PALETTE["teal"], PALETTE["amber"], PALETTE["purple"]]
    for idx, meth in enumerate(all_m):
        sub = df_s[df_s["method"] == meth].set_index("subset")
        ys = [float(sub.loc[s, "lpips_mean"]) if s in sub.index else np.nan for s in reg_subs]
        pos = xr - 0.36 + (idx + 0.5) * bw
        ax2.bar(pos, ys, width=bw * 0.92, label=meth, color=colors[idx % len(colors)])
        for px, py in zip(pos, ys):
            if np.isfinite(py):
                ax2.text(px, py + 0.005, f"{py:.4f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(["IFNet.block0 < 400 px", "IFNet.block0 >= 400 px"])
    ax2.set_ylabel("LPIPS-VGG 720p (FP32) ↓")
    ax2.set_ylim(0, float(df_s["lpips_mean"].max()) * 1.25)
    ax2.set_title("(b) Probe Kasar IFNet.block0 (<400 px vs >=400 px, skala input A→C)")
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("Analisis Interaksi RQ2 (Motion × Edge 3×3) & Probe Kasar IFNet.block0 (<400 px vs >=400 px)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_path)


# ==============================================================================
# BAB IV MARKDOWN SUMMARY
# ==============================================================================
def write_bab4_markdown_summary(
    out_md: Path,
    split_manifest_path: Path,
    c2_summary_path: Path,
    eval_dir: Path,
    history_csv: Optional[Path],
    generated_figs: List[str],
) -> Path:
    sm = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    c2 = json.loads(c2_summary_path.read_text(encoding="utf-8"))
    lines: List[str] = []
    lines.append("# Ringkasan Tabel & Grafik Bab IV — VFI Animasi 2D (`v2` R3 Adaptive Joint RIFE)")
    lines.append("")
    lines.append(f"- **Korpus SDR v2:** Train `{sm['train']['triplets']:,}` (`{sm['train']['clips']:,}` klip, `123` HDR dikarantina), Val `{sm['val']['triplets']:,}` (`{sm['val']['clips']:,}` klip), Test `{sm['test']['triplets']:,}` (`{sm['test']['clips']:,}` klip, beku).")
    lines.append(f"- **Routing Input-Only `R3` (Train-only):** `tau_route = {c2['substage0_clean_pool_and_routing']['routing_calibration']['tau_route_px']:.3f} px`.")
    lines.append("- **Definisi Rezim `400 px` (Stage 06–07 & Fig 06):** `Probe Kasar IFNet.block0 (<400 px vs >=400 px, skala input A→C)` (berbeda definisi dari p95 foreground RAFT pada audit diagnostik awal).")
    lines.append("- **Catatan Ruang Warna (`val_1080p` vs `Test BT.709`):** `val_1080p` (`600` triplet beku sejak Stage A) memakai dekode OpenCV awal (adil antar-model di dalam Val), sedangkan crop Train (`04c`) dan evaluasi Test (`06`, `8.938` triplet) memakai dekode `zscale` BT.709 eksplisit; oleh karena itu perbandingan Bab IV dilakukan antar-metode di dalam Test (tidak menyandingkan angka absolut Val langsung terhadap Test).")
    lines.append(f"- **Grafik 300 DPI dihasilkan:** `{', '.join(generated_figs)}`.")
    lines.append("")

    if history_csv and history_csv.is_file():
        hdf = pd.read_csv(history_csv)
        r3h = hdf[hdf["model"] == "r3_ema"]
        if len(r3h):
            best_row = r3h.loc[r3h["HM_LPIPS"].idxmin()]
            max_ep = int(r3h["epoch"].max())
            lines.append(f"## 1. Konvergensi Training {max_ep} Epoch (`training_history_v2_r3.csv`)")
            lines.append(
                f"- Epoch terbaik (`argmin HM_LPIPS`): **Epoch {int(best_row['epoch'])}** — "
                f"`HM_LPIPS={best_row['HM_LPIPS']:.5f}`, `LM_LPIPS={best_row['LM_LPIPS']:.5f}`, "
                f"`HM_DISTS={best_row['HM_DISTS']:.5f}`, `HM_PSNR={best_row['HM_PSNR']:.3f} dB`, `LM_PSNR={best_row['LM_PSNR']:.3f} dB`."
            )
            lines.append("")

    sum_csv = eval_dir / "summary_metrics_all_methods_v2.csv"
    if sum_csv.is_file():
        sdf = pd.read_csv(sum_csv)
        lines.append("## 2. Ringkasan Evaluasi Test Set v2 (`summary_metrics_all_methods_v2.csv`)")
        lines.append("")
        lines.append("| Subset | Method | N Triplets | PSNR ↑ | SSIM ↑ | DISTS ↓ | LPIPS ↓ | Edge Err ↓ |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in sdf.itertuples():
            lines.append(
                f"| `{r.subset}` | `{r.method}` | {int(r.n_triplets):,} | "
                f"{float(r.psnr_mean):.4f} | {float(r.ssim_mean):.5f} | "
                f"{float(r.dists_mean):.5f} | {float(r.lpips_mean):.5f} | {float(r.edge_error_mean):.5f} |"
            )
        lines.append("")

    st_csv = eval_dir / "statistical_tests_rq1_v2.csv"
    if st_csv.is_file():
        stdf = pd.read_csv(st_csv)
        lines.append("## 3. Uji Statistik RQ1 (`statistical_tests_rq1_v2.csv`)")
        lines.append("")
        lines.append("| Comparison | Subset | Metric | Diff (A-B) | 95% CI | p_Holm | r_rb |")
        lines.append("|---|---|---|---:|---|---:|---:|")
        for r in stdf.head(18).itertuples():
            lines.append(
                f"| `{r.comparison}` | `{r.subset}` | `{r.metric}` | {float(r.mean_diff_a_minus_b):+.5f} | "
                f"[{float(r.ci95_lo):+.5f}, {float(r.ci95_hi):+.5f}] | {float(r.p_holm):.2e} | {float(r.rank_biserial_r):+.3f} |"
            )
        lines.append("")

    c3_p = eval_dir / "locked_c3_gate_verdict_v2.json"
    if c3_p.is_file():
        c3d = json.loads(c3_p.read_text(encoding="utf-8"))
        status_note = f" (`{c3d['status']}`)" if c3d.get("status") else ""
        lines.append("## 4. Acuan Numerik Gerbang Terkunci `C3` pada Test Set v2")
        lines.append(f"- **Verdict (`HM_high_tercile`):** **`{'PASS' if c3d.get('pass') else 'FAIL'}`**{status_note}")
        for chk in c3d.get("checks", []):
            val_txt = f"`{float(chk['value']):+.5f}`" if "value" in chk and chk["value"] is not None else "`N/A`"
            lines.append(f"  - `{chk['name']}`: {val_txt} ({'PASS' if chk.get('pass') else 'FAIL'})")
        leg = c3d.get("legacy_motion_category_c3_reference")
        if isinstance(leg, dict):
            lines.append(f"- **Verdict Sepadan Val (`legacy_retained_clean_High/Low`):** **`{'PASS' if leg.get('pass') else 'FAIL'}`**")
            for chk in leg.get("checks", []):
                val_txt = f"`{float(chk['value']):+.5f}`" if "value" in chk and chk["value"] is not None else "`N/A`"
                lines.append(f"  - `{chk['name']}`: {val_txt} ({'PASS' if chk.get('pass') else 'FAIL'})")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


# ==============================================================================
# SMOKE MODE (ALL 6 FIGURES + MARKDOWN IN TEMP DIR, ZERO REPO MUTATION!)
# ==============================================================================
def run_smoke_test() -> dict:
    with tempfile.TemporaryDirectory(prefix="vfi_stage09_smoke_") as tmp:
        tdir = Path(tmp)
        eval_dir = tdir / "eval"
        out_dir = tdir / "figs"
        eval_dir.mkdir(parents=True, exist_ok=True)

        # Synthetic training_history_v2_r3.csv matching 05_train_rife_v2_r3.py schema
        hrows = [
            dict(epoch=0, model="pre_s10", val_loss=0.410, PSNR=23.97, HM_PSNR=17.22, LM_PSNR=27.64, DISTS=0.277, HM_DISTS=0.391, LPIPS_720p=0.217, HM_LPIPS=0.3354, LM_LPIPS=0.1529),
            dict(epoch=0, model="pre_adaptive_nohead", val_loss=0.405, PSNR=24.00, HM_PSNR=17.27, LM_PSNR=27.64, DISTS=0.276, HM_DISTS=0.389, LPIPS_720p=0.216, HM_LPIPS=0.3327, LM_LPIPS=0.1526),
        ]
        for ep in range(1, 21):
            frac = ep / 20.0
            hrows.append(
                dict(
                    epoch=ep, model="r3_ema",
                    val_loss=0.400 - 0.035 * frac, PSNR=24.00 + 0.14 * frac,
                    HM_PSNR=17.27 + 0.18 * frac, LM_PSNR=27.64 - 0.02 * frac,
                    DISTS=0.274 - 0.015 * frac, HM_DISTS=0.385 - 0.022 * frac,
                    LPIPS_720p=0.215 - 0.005 * frac, HM_LPIPS=0.332 - 0.007 * frac,
                    LM_LPIPS=0.152 - 0.002 * frac,
                )
            )
        hist_csv = tdir / "training_history_v2_r3.csv"
        pd.DataFrame(hrows).to_csv(hist_csv, index=False)

        # Synthetic contract CSVs matching 07_statistics_v2_r3.py schema
        methods = ["pre_s10", "pre_adaptive_nohead", "r3_colab_20ep"]
        subsets = [
            ("all_8938", 8938, 657, 0.215), ("HM_high_tercile", 2979, 410, 0.330),
            ("LM_low_mid_tercile", 5959, 600, 0.155), ("flow_lt_400px", 8200, 640, 0.195),
            ("flow_ge_400px", 738, 190, 0.410), ("unseen_episode_523", 523, 39, 0.220),
            ("unseen_series_episode_1211", 1211, 95, 0.218), ("unseen_clip_573", 7100, 573, 0.214),
            ("new_v2_rescue_152", 152, 80, 0.290), ("conservative_rescue_112", 112, 62, 0.275),
        ]
        srows = []
        for sname, nt, nc, base_lp in subsets:
            for mi, meth in enumerate(methods):
                dl = -0.0025 * mi - (0.004 if (meth == "r3_colab_20ep" and "HM" in sname) else 0.0)
                srows.append(
                    dict(
                        subset=sname, method=meth, n_triplets=nt, n_clips=nc,
                        psnr_mean=24.0 + 0.08 * mi, ssim_mean=0.855 + 0.002 * mi,
                        dists_mean=base_lp + 0.055 - 0.008 * mi, lpips_mean=base_lp + dl,
                        edge_error_mean=0.080 - 0.001 * mi,
                    )
                )
        pd.DataFrame(srows).to_csv(eval_dir / "summary_metrics_all_methods_v2.csv", index=False)

        st_rows = [
            dict(comparison="r3_colab_20ep_vs_pre_s10", subset="HM_high_tercile", metric="lpips", lower_is_better=True, n_units=410, mean_a=0.321, mean_b=0.330, mean_diff_a_minus_b=-0.009, ci95_lo=-0.012, ci95_hi=-0.006, wilcoxon_stat=12000.0, p_raw=1e-12, p_holm=3e-12, rank_biserial_r=0.58),
            dict(comparison="r3_colab_20ep_vs_pre_adaptive_nohead", subset="HM_high_tercile", metric="lpips", lower_is_better=True, n_units=410, mean_a=0.321, mean_b=0.327, mean_diff_a_minus_b=-0.006, ci95_lo=-0.009, ci95_hi=-0.003, wilcoxon_stat=15000.0, p_raw=2e-8, p_holm=4e-8, rank_biserial_r=0.41),
            dict(comparison="r3_colab_20ep_vs_pre_s10", subset="HM_high_tercile", metric="dists", lower_is_better=True, n_units=410, mean_a=0.369, mean_b=0.385, mean_diff_a_minus_b=-0.016, ci95_lo=-0.020, ci95_hi=-0.012, wilcoxon_stat=9000.0, p_raw=1e-18, p_holm=4e-18, rank_biserial_r=0.72),
            dict(comparison="r3_colab_20ep_vs_pre_s10", subset="LM_low_mid_tercile", metric="lpips", lower_is_better=True, n_units=600, mean_a=0.153, mean_b=0.155, mean_diff_a_minus_b=-0.002, ci95_lo=-0.003, ci95_hi=-0.001, wilcoxon_stat=45000.0, p_raw=1e-5, p_holm=1e-5, rank_biserial_r=0.30),
        ]
        pd.DataFrame(st_rows).to_csv(eval_dir / "statistical_tests_rq1_v2.csv", index=False)

        frows = []
        for fr, nt in (("BLACK_CLOVER", 4619), ("CLASSROOM_OF_THE_ELITE", 1099), ("MUSHOKU_TENSEI", 1681), ("UNDEAD_UNLUCK", 1539)):
            for mi, meth in enumerate(methods):
                frows.append(dict(Series_Group_ID=fr, method=meth, n_clips=max(50, nt // 15), n_triplets=nt, psnr=24.0 + 0.07 * mi, ssim=0.85, dists=0.27 - 0.008 * mi, lpips=0.22 - 0.004 * mi, edge_error=0.08))
        pd.DataFrame(frows).to_csv(eval_dir / "per_franchise_descriptive_v2.csv", index=False)

        rrows = []
        for mi_idx, mv in enumerate(("low", "middle", "high")):
            for ei_idx, ev in enumerate(("low", "middle", "high")):
                for m_i, meth in enumerate(methods):
                    base_lp = 0.12 + 0.08 * mi_idx + 0.02 * ei_idx
                    delta = (-0.001 - 0.003 * mi_idx) * (m_i / 2.0)
                    rrows.append(dict(motion_tercile_v2=mv, edge_tercile_v2=ev, method=meth, n_triplets=990, n_clips=180, psnr=25.0 - 3.0 * mi_idx, ssim=0.86, dists=base_lp + 0.05 + delta, lpips=base_lp + delta, edge_error=0.07))
        pd.DataFrame(rrows).to_csv(eval_dir / "motion_edge_rq2_v2.csv", index=False)

        (eval_dir / "rq2_interaction_tests_v2.json").write_text(
            json.dumps({"motion_edge_lpips": {"test": "kruskal_wallis", "stat": 42.1, "p": 1.2e-7}}),
            encoding="utf-8",
        )
        (eval_dir / "locked_c3_gate_verdict_v2.json").write_text(
            json.dumps({"pass": False, "status": "test_reference_only", "checks": [{"name": "HM_LPIPS_mean_vs_min_pre", "value": -0.009, "threshold": -0.010, "op": "<=", "pass": False}]}),
            encoding="utf-8",
        )

        # Render ALL 6 figures + BAB4 Markdown into temp out_dir
        figs = [
            make_fig01_dataset_split_and_hdr(V2_DIR / "split_manifest_v2.json", V2_DIR / "derived_test_evaluation_strata_v2.csv", out_dir / "fig01_v2_dataset_split_and_hdr_curation.png"),
            make_fig02_ablation_progression(STAGE_C1_SUM, STAGE_C2_SUM, out_dir / "fig02_v2_stage_a_c1_c2_ablation_progression.png"),
            make_fig03_training_convergence(hist_csv, out_dir / "fig03_v2_r3_20epoch_training_convergence.png"),
            make_fig04_rq1_test_and_ci(eval_dir / "summary_metrics_all_methods_v2.csv", eval_dir / "statistical_tests_rq1_v2.csv", eval_dir / "locked_c3_gate_verdict_v2.json", out_dir / "fig04_v2_rq1_test_methods_and_bootstrap_ci.png"),
            make_fig05_franchise_and_unseen(eval_dir / "per_franchise_descriptive_v2.csv", eval_dir / "summary_metrics_all_methods_v2.csv", out_dir / "fig05_v2_per_franchise_and_unseen_consistency.png"),
            make_fig06_rq2_and_400px(eval_dir / "motion_edge_rq2_v2.csv", eval_dir / "summary_metrics_all_methods_v2.csv", eval_dir / "rq2_interaction_tests_v2.json", out_dir / "fig06_v2_rq2_motion_edge_3x3_and_400px_regime.png"),
        ]
        md_p = write_bab4_markdown_summary(
            out_dir / "BAB4_V2_R3_TABLES_AND_SUMMARY.md",
            V2_DIR / "split_manifest_v2.json", STAGE_C2_SUM, eval_dir, hist_csv, [f.name for f in figs],
        )

        checked = {}
        for fp in figs:
            with Image.open(fp) as im:
                w, h = im.size
                assert w >= 1500 and h >= 900, f"Low-res figure {fp.name}: {w}x{h}"
                checked[fp.name] = {"width": w, "height": h, "bytes": fp.stat().st_size}
        assert md_p.is_file() and len(md_p.read_text(encoding="utf-8")) > 600
        return {"smoke_ok": True, "n_figures": len(figs), "figures": checked, "markdown_bytes": md_p.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 09 v2 — Generate 300 DPI Bab IV Figures & Summary")
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Project/evaluation root directory")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--history-csv", type=Path, default=None)
    parser.add_argument("--pretrain-only", action="store_true", help="Render ONLY fig01_v2 and fig02_v2 from existing pre-Colab artifacts")
    parser.add_argument("--smoke", action="store_true", help="Test all 6 figures + Markdown inside TemporaryDirectory (0 repo mutations)")
    args = parser.parse_args()

    if args.smoke:
        print(json.dumps(run_smoke_test(), indent=2), flush=True)
        return

    data_root = args.data_root.resolve()
    v2_dir = data_root / "04_TRIPLETS" / "v2"
    c1_sum = data_root / "08_VISUAL_COMPARISON" / "stage_c_pilot" / "stage_c_factorial_summary.json"
    c2_sum = data_root / "08_VISUAL_COMPARISON" / "stage_c2_rife_ablation" / "stage_c2_summary.json"
    out_dir = (args.out_dir or (data_root / "09_FIGURES" / "v2_r3")).resolve()
    eval_dir = (args.eval_dir or (data_root / "07_EVALUATION" / "v2_r3")).resolve()
    history_csv = (args.history_csv or (data_root / "06_CHECKPOINTS" / "colab_v2_r3" / "checkpoints_v2_r3" / "training_history_v2_r3.csv")).resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    p1 = make_fig01_dataset_split_and_hdr(
        v2_dir / "split_manifest_v2.json",
        v2_dir / "derived_test_evaluation_strata_v2.csv",
        out_dir / "fig01_v2_dataset_split_and_hdr_curation.png",
    )
    generated.append(p1.name)
    print(f"[Stage 09 v2] Saved {p1}", flush=True)

    p2 = make_fig02_ablation_progression(
        c1_sum,
        c2_sum,
        out_dir / "fig02_v2_stage_a_c1_c2_ablation_progression.png",
    )
    generated.append(p2.name)
    print(f"[Stage 09 v2] Saved {p2}", flush=True)

    if args.pretrain_only:
        print(f"STAGE_09_PRETRAIN_ONLY_COMPLETE: {generated}", flush=True)
        return

    if history_csv.is_file():
        p3 = make_fig03_training_convergence(history_csv, out_dir / "fig03_v2_r3_20epoch_training_convergence.png")
        generated.append(p3.name)
        print(f"[Stage 09 v2] Saved {p3}", flush=True)

    sum_csv = eval_dir / "summary_metrics_all_methods_v2.csv"
    st_csv = eval_dir / "statistical_tests_rq1_v2.csv"
    fr_csv = eval_dir / "per_franchise_descriptive_v2.csv"
    rq2_csv = eval_dir / "motion_edge_rq2_v2.csv"

    if sum_csv.is_file() and st_csv.is_file():
        p4 = make_fig04_rq1_test_and_ci(
            sum_csv, st_csv, eval_dir / "locked_c3_gate_verdict_v2.json",
            out_dir / "fig04_v2_rq1_test_methods_and_bootstrap_ci.png",
        )
        generated.append(p4.name)
        print(f"[Stage 09 v2] Saved {p4}", flush=True)

    if fr_csv.is_file() and sum_csv.is_file():
        p5 = make_fig05_franchise_and_unseen(
            fr_csv, sum_csv, out_dir / "fig05_v2_per_franchise_and_unseen_consistency.png",
        )
        generated.append(p5.name)
        print(f"[Stage 09 v2] Saved {p5}", flush=True)

    if rq2_csv.is_file() and sum_csv.is_file():
        p6 = make_fig06_rq2_and_400px(
            rq2_csv, sum_csv, eval_dir / "rq2_interaction_tests_v2.json",
            out_dir / "fig06_v2_rq2_motion_edge_3x3_and_400px_regime.png",
        )
        generated.append(p6.name)
        print(f"[Stage 09 v2] Saved {p6}", flush=True)

    md_p = write_bab4_markdown_summary(
        out_dir / "BAB4_V2_R3_TABLES_AND_SUMMARY.md",
        v2_dir / "split_manifest_v2.json", c2_sum, eval_dir,
        history_csv if history_csv.is_file() else None, generated,
    )
    print(f"[Stage 09 v2] Saved {md_p} | total figures={len(generated)}", flush=True)


if __name__ == "__main__":
    main()
