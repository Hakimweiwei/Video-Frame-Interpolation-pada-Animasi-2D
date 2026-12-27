"""Stage 07: report locked v2 evaluation with paired clip-level inference."""
import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.vfi_v2.metrics_and_stats_1080p import (
    aggregate_clip_units, bootstrap_ci_mean, evaluate_locked_c3_gate, holm_bonferroni,
    paired_wilcoxon, rq2_interaction, spearman_bootstrap, verify_manifest_bijection,
)

evaluation = importlib.import_module("scripts.06_evaluate_v2_r3")
ROOT = evaluation.ROOT
METRICS = ("psnr", "ssim", "dists", "lpips", "edge_error")
LOSSES = {"dists", "lpips", "edge_error"}
CANDIDATE, PRE, NOHEAD = "r3_colab_20ep", "pre_s10", "pre_adaptive_nohead"
DERIVED = "04_TRIPLETS/v2/derived_test_evaluation_strata_v2.csv"
B = 5000
SEED = 42
TEST_COLUMNS = (
    "comparison", "subset", "metric", "lower_is_better", "n_units", "mean_a", "mean_b",
    "mean_diff_a_minus_b", "ci95_lo", "ci95_hi", "wilcoxon_stat", "p_raw", "p_holm", "rank_biserial_r",
)
FLAGS = {
    "unseen_episode_523": "is_unseen_episode_visual_diag",
    "unseen_series_episode_1211": "is_unseen_series_episode_visual_diag",
    "unseen_clip_573": "is_unseen_clip_visual_diag",
    "new_v2_rescue_152": "is_new_v2_rescue_not_in_v1",
    "conservative_rescue_112": "pass_conservative_rescue_30",
}


def boolean_column(values, permit_blank=False):
    allowed = {"True", "False", ""} if permit_blank else {"True", "False"}
    if not set(values) <= allowed:
        raise ValueError(f"Invalid Boolean column {values.name}")
    return values.eq("True")


def read_evaluation(root, directory, smoke):
    meta = json.loads((directory / "eval_v2_r3_manifest.json").read_text(encoding="utf-8"))
    if not meta["complete"] or meta["smoke"] != smoke:
        raise ValueError("Evaluation is incomplete or from a different protocol")
    manifest_path = directory / "smoke_test_manifest.csv" if smoke else root / evaluation.TEST
    derived_path = directory / "smoke_derived_strata.csv" if smoke else root / DERIVED
    source_sha = evaluation.digest(manifest_path)
    if source_sha != meta["manifest_sha256"] or (not smoke and source_sha != evaluation.TEST_SHA):
        raise ValueError("Evaluation/Test manifest hash mismatch")
    source = evaluation.read_rows(manifest_path)
    derived = evaluation.read_rows(derived_path)
    verify_manifest_bijection(source, derived["triplet_id"])
    identity = ["triplet_id", "clip_id", "Series_Group_ID", "Series_ID", "Episode_ID", "idx_A", "idx_B", "idx_C"]
    if not smoke and not source[identity].set_index("triplet_id").sort_index().equals(
            derived[identity].set_index("triplet_id").sort_index()):
        raise ValueError("Derived strata frame identity differs from the frozen manifest")
    for col in FLAGS.values():
        derived[col] = boolean_column(derived[col], permit_blank=col == "pass_conservative_rescue_30")
    expected = source.merge(derived[["triplet_id", "clip_id", *FLAGS.values()]],
                            on=["triplet_id", "clip_id"], validate="one_to_one")
    verify_manifest_bijection(source, expected["triplet_id"])
    if not smoke:
        subset_counts = [int(expected[FLAGS[k]].sum()) for k in (
            "unseen_episode_523", "unseen_series_episode_1211", "new_v2_rescue_152", "conservative_rescue_112")]
        unseen_clips = expected.loc[expected[FLAGS["unseen_clip_573"]], "clip_id"].nunique()
        if subset_counts != [523, 1211, 152, 112] or unseen_clips != 573:
            raise ValueError("Locked derived subset sizes differ")
    anchor = expected.set_index("triplet_id")
    result = []
    for name, sha in meta["files_sha256"].items():
        if evaluation.digest(directory / name) != sha:
            raise ValueError(f"Evaluation artifact digest mismatch: {name}")
    for method in meta["methods"]:
        file = directory / f"per_triplet_metrics_{method}.csv"
        if file.name not in meta["files_sha256"]:
            raise ValueError(f"Missing sealed metrics for {method}")
        frame = evaluation.read_rows(file).set_index("triplet_id")
        verify_manifest_bijection(source, frame.index)
        frame = frame.reindex(anchor.index)
        if list(frame.reset_index().columns) != list(evaluation.COLUMNS) or not frame["method"].eq(method).all():
            raise ValueError(f"Metric schema or method mismatch: {method}")
        fields = ("clip_id", "Series_Group_ID", "Series_ID", "Episode_ID", "stratum_v2", "route_v2",
                  "motion_score", "edge_score", "motion_tercile_v2", "edge_tercile_v2")
        if not frame[list(fields)].equals(anchor[list(fields)]):
            raise ValueError(f"Metric metadata does not match Test manifest: {method}")
        numeric = [*METRICS, "motion_score", "edge_score", "t_eval", "t_pts", "coarse_flow_p95_px", "routed_scale"]
        for col in numeric:
            frame[col] = pd.to_numeric(frame[col], errors="raise")
        if not np.isfinite(frame[numeric].to_numpy()).all():
            raise ValueError(f"Non-finite score: {method}")
        if not frame["flow_regime_400px"].equals(frame["coarse_flow_p95_px"].map(evaluation.flow_regime)):
            raise ValueError(f"Flow regime mismatch: {method}")
        for col in FLAGS.values():
            frame[col] = anchor[col]
        frame["motion_category"] = anchor["motion_category"]
        result.append(frame.reset_index())
    data = pd.concat(result, ignore_index=True)
    if not set(data["motion_tercile_v2"]) <= {"low", "middle", "high"}:
        raise ValueError("Invalid motion tercile")
    data["hm_tercile_binary"] = np.where(data["motion_tercile_v2"].eq("high"), "HM", "LM")
    return data, meta


def subset_frames(frame):
    group = {
        "all_8938": frame,
        "HM_high_tercile": frame[frame["hm_tercile_binary"].eq("HM")],
        "LM_low_mid_tercile": frame[frame["hm_tercile_binary"].eq("LM")],
        "flow_lt_400px": frame[frame["flow_regime_400px"].eq("lt_400px")],
        "flow_ge_400px": frame[frame["flow_regime_400px"].eq("ge_400px")],
    }
    group.update({name: frame[frame[flag]] for name, flag in FLAGS.items()})
    clean = frame[frame["route_v2"].eq("retained_clean")]
    for key in ("High", "Low"):
        group[f"legacy_retained_clean_{key}"] = clean[clean["motion_category"].eq(key)]
    return group


def aggregates(frame, subsets):
    methods = frame["method"].unique().tolist()
    summary = []
    for subset, rows in subsets.items():
        for method in methods:
            subset_rows = rows[rows["method"].eq(method)]
            summary.append(dict(subset=subset, method=method, n_triplets=len(subset_rows),
                                n_clips=subset_rows["clip_id"].nunique(), **{
                                    f"{m}_mean": subset_rows[m].mean() for m in METRICS
                                }))
    units = []
    for method, rows in frame.groupby("method", sort=False):
        inputs = rows.drop(columns="motion_category")
        clip_keys = ["clip_id", "Series_Group_ID"]
        grouped = aggregate_clip_units(inputs, METRICS, group_cols=clip_keys)
        counts = inputs.groupby(clip_keys).size().rename("n_triplets")
        units.append(grouped.set_index(clip_keys).join(counts).reset_index().assign(method=method))
    per_clip = pd.concat(units, ignore_index=True)[["clip_id", "Series_Group_ID", "method", "n_triplets", *METRICS]]
    families = []
    for (family, method), rows in per_clip.groupby(["Series_Group_ID", "method"], sort=True):
        families.append(dict(Series_Group_ID=family, method=method, n_clips=len(rows),
                             n_triplets=int(rows["n_triplets"].sum()), **rows[list(METRICS)].mean().to_dict()))
    return pd.DataFrame(summary), per_clip, pd.DataFrame(families)


def paired_metrics(subsets, methods):
    comparisons = [(CANDIDATE, method) for method in methods if method != CANDIDATE] if CANDIDATE in methods else []
    stats = []
    for subset, frame in subsets.items():
        for a, b in comparisons:
            pair = frame[frame["method"].isin([a, b])]
            if pair.empty:
                continue
            compact = pair.groupby(["clip_id", "method"])[list(METRICS)].mean().unstack("method")
            for metric in METRICS:
                values = compact[metric].dropna(subset=[a, b])
                if values.empty:
                    continue
                diff = values[a] - values[b]
                boot = bootstrap_ci_mean(diff, B=B, seed=SEED)
                lower = metric in LOSSES
                wilcoxon = paired_wilcoxon(values[a], values[b], lower_is_better=lower)
                stats.append(dict(comparison=f"{a}_vs_{b}", subset=subset, metric=metric,
                                  lower_is_better=lower, n_units=len(values), mean_a=float(values[a].mean()),
                                  mean_b=float(values[b].mean()), mean_diff_a_minus_b=boot["mean"],
                                  ci95_lo=boot["ci_lo"], ci95_hi=boot["ci_hi"],
                                  wilcoxon_stat=wilcoxon["stat"], p_raw=wilcoxon["p"],
                                  rank_biserial_r=wilcoxon["r_rb"]))
    table = pd.DataFrame(stats, columns=TEST_COLUMNS)
    if not table.empty:
        families = table.groupby(["subset", "comparison"], sort=False)["p_raw"]
        table["p_holm"] = families.transform(holm_bonferroni)
    return table


def rq2_tables(data, methods):
    axes = ["motion_tercile_v2", "edge_tercile_v2"]
    table = []
    for (motion, edge, method), rows in data.groupby([*axes, "method"], sort=True):
        table.append(dict(motion_tercile_v2=motion, edge_tercile_v2=edge, method=method,
                          n_triplets=len(rows), n_clips=rows["clip_id"].nunique(),
                          **rows[list(METRICS)].mean().to_dict()))
    result = dict(design="Dominant Motion×Edge cell per clip for independent groups. Spearman uses one row per clip.")
    if {CANDIDATE, PRE} <= set(methods):
        pair = data[data["method"].isin([CANDIDATE, PRE])].copy()
        pair["cell"] = pair[axes[0]] + " × " + pair[axes[1]]
        dominant = (pair[pair["method"].eq(PRE)].groupby(["clip_id", "cell"], as_index=False).size()
                    .sort_values(["clip_id", "size", "cell"], ascending=[True, False, True])
                    .drop_duplicates("clip_id"))
        eligible = pair.merge(dominant[["clip_id", "cell"]], on=["clip_id", "cell"])
        if eligible["cell"].nunique() >= 2:
            result["motion_edge_lpips"] = rq2_interaction(eligible, CANDIDATE, PRE, "lpips", stratum_col="cell")
        by_clip = pair.groupby(["clip_id", "method"])[["lpips", "motion_score", "edge_score"]].mean().unstack("method")
        difference = by_clip["lpips"][CANDIDATE] - by_clip["lpips"][PRE]
        for score in ("motion_score", "edge_score"):
            result[f"spearman_{score}"] = spearman_bootstrap(by_clip[score][PRE], difference, B=B, seed=SEED)
    return pd.DataFrame(table), result


def frame_weighted_cluster(frame, a, b, metric):
    pair = frame.pivot(index=["clip_id", "triplet_id"], columns="method", values=metric)
    pair["difference"] = pair[a] - pair[b]
    grouped = pair["difference"].dropna().groupby("clip_id").agg(["sum", "size"])
    if grouped.empty:
        raise ValueError("No matched clusters for C3 metric")
    sums, sizes = grouped["sum"].to_numpy(), grouped["size"].to_numpy()
    selector = np.random.default_rng(SEED).integers(0, len(sums), size=(B, len(sums)))
    draws = sums[selector].sum(axis=1) / sizes[selector].sum(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return float(sums.sum() / sizes.sum()), float(lo), float(hi)


def c3_reference(hm, lm, methods):
    expected = {CANDIDATE, PRE, NOHEAD}
    if not expected <= set(methods):
        return {"pass": False, "status": "missing_methods",
                "missing_methods": sorted(expected - set(methods)), "checks": []}
    if hm.empty or lm.empty:
        return {"pass": False, "status": "missing_motion_stratum", "checks": []}
    hm_diff, _, hm_hi = frame_weighted_cluster(hm, CANDIDATE, PRE, "lpips")
    _, _, nh_hi = frame_weighted_cluster(hm, CANDIDATE, NOHEAD, "lpips")
    lp, _, _ = frame_weighted_cluster(lm, CANDIDATE, PRE, "lpips")
    psnr, _, _ = frame_weighted_cluster(lm, CANDIDATE, PRE, "psnr")
    values = dict(delta_hm_lpips_mean=hm_diff, delta_hm_lpips_ci95_hi_vs_min_pre=hm_hi,
                  delta_hm_lpips_ci95_hi_vs_nohead=nh_hi, delta_lm_lpips_mean=lp, delta_lm_psnr_mean=psnr)
    result = evaluate_locked_c3_gate(values)
    return dict(result, inputs=values, best_pretrained_selected_on_val=PRE, paired_nohead=NOHEAD,
                status="test_reference_only", bootstrap_replicates=B,
                baseline_selection="pre_s10 fixed from Stage C2 validation before Test",
                note="Numerical reference on Test. Does not reopen C3 model selection or substitute for blind A/B.")


def verdict(subsets, methods):
    result = c3_reference(subsets["HM_high_tercile"], subsets["LM_low_mid_tercile"], methods)
    legacy_hm = subsets["legacy_retained_clean_High"]
    legacy_lm = subsets["legacy_retained_clean_Low"]
    legacy = c3_reference(legacy_hm, legacy_lm, methods)
    legacy["n_triplets"] = legacy_hm["triplet_id"].nunique() + legacy_lm["triplet_id"].nunique()
    result["legacy_motion_category_c3_reference"] = legacy
    return result


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def make_report(directory, meta, summary, gate):
    n = meta["n_triplets"]
    rows = summary[summary["subset"].eq("all_8938")]
    legacy = gate["legacy_motion_category_c3_reference"]
    lines = [
        "# Stage 06–07 v2 — Evaluasi R3",
        "",
        "**Mode fixture sintetis.**" if meta["smoke"] else "**Evaluasi konfirmasi Test v2.**",
        "",
        f"{n:,} triplet, {meta['n_clips']:,} klip. Timestep: `{meta['timestep_mode']}`.",
        "PSNR/SSIM: makin tinggi makin baik. DISTS/LPIPS/Sobel: makin rendah makin baik.",
        "DISTS memakai VGG16 L2-pooling berbobot kanal seragam seperti Stage A/C2.",
        "",
        "| Metode | PSNR | SSIM | DISTS | LPIPS | Sobel |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {r.method} | {r.psnr_mean:.4f} | {r.ssim_mean:.5f} | {r.dists_mean:.5f} | "
        f"{r.lpips_mean:.5f} | {r.edge_error_mean:.5f} |" for r in rows.itertuples()
    ]
    lines += [
        "",
        "**Acuan numerik C3 pada Test**",
        "",
        f"- `tercile` ({n:,} triplet): `HM_high_tercile` vs `LM_low_mid_tercile`. "
        f"{gate['status']} ({'PASS' if gate['pass'] else 'FAIL/NA'}).",
        f"- `legacy_retained_clean` ({legacy['n_triplets']:,} triplet): kategori historis High/Low "
        "sepadan dengan definisi `is_high_motion` pada `val_1080p`. "
        f"{legacy['status']} ({'PASS' if legacy['pass'] else 'FAIL/NA'}).",
        "",
        "Baseline tetap pre_s10 dari Val. Kontrol sepadan adalah pre_adaptive_nohead.",
        "Nilai ini tidak membuka ulang seleksi model dan tidak menggantikan penilaian A/B.",
        "",
        "Uji konfirmatori utama RQ1 adalah `lpips` pada `all_8938` untuk R3 vs `pre_s10`.",
        "RQ1 memakai pasangan rerata per klip, bootstrap 5.000 kali dan Wilcoxon. Koreksi Holm "
        "diterapkan pada lima metrik per pasangan subset dan perbandingan metode. "
        "Rujukan numerik C3 memakai rerata triplet dengan resampling klip utuh.",
        "RQ2 melaporkan 3×3 tercile gerak dan tepi; uji antarstrata memakai sel dominan per klip "
        "agar satu klip tidak dihitung sebagai beberapa unit independen.",
        "`flow_lt_400px` dan `flow_ge_400px` membagi nilai p95 probe aliran kasar "
        "`IFNet.block0(scale=8)` pada input `(A, C)` di ambang 400 px. "
        "Probe ini mengukur besaran yang berbeda dari p95 foreground RAFT.",
        "Frame `val_1080p` historis berasal dari dekode OpenCV, sedangkan Test v2 "
        "memakai `zscale` BT.709. Karena perbedaan dekode, angka absolut Val dan Test tidak dibandingkan langsung.",
        "Pada 8.938 triplet manifest Test v2 beku, selisih maksimum `frame_index` terhadap "
        "`t_pts` adalah `max |Δt| = 0,00602`. Kedua mode mengenali 57 triplet multi-t yang sama.",
        "Subset episode/klip tanpa bukti paparan visual lokal tetap memiliki kemungkinan paparan kuantitatif C4 historis.",
        "",
        f"tOF opsional: {meta['tof_estimator'] or 'tidak dihitung'}.",
        "",
    ]
    path = directory / "STAGE_06_07_V2_REPORT.md"
    temp = path.with_suffix(".partial")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(path)


def run(root, directory, smoke):
    data, meta = read_evaluation(root, directory, smoke)
    subsets = subset_frames(data)
    summary, clips, families = aggregates(data, subsets)
    stats = paired_metrics(subsets, meta["methods"])
    rq2, interactions = rq2_tables(data, meta["methods"])
    gate = verdict(subsets, meta["methods"])
    tables = {
        "summary_metrics_all_methods_v2.csv": summary, "per_clip_metrics_v2.csv": clips,
        "per_franchise_descriptive_v2.csv": families, "statistical_tests_rq1_v2.csv": stats,
        "motion_edge_rq2_v2.csv": rq2,
    }
    for name, table in tables.items():
        evaluation.atomic_csv(table, directory / name)
    evaluation.atomic_json(finite_json(interactions), directory / "rq2_interaction_tests_v2.json")
    make_report(directory, meta, summary, gate)
    evaluation.atomic_json(finite_json(gate), directory / "locked_c3_gate_verdict_v2.json")
    print(f"Stage 07 {'SMOKE OK' if smoke else 'complete'}: {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--eval-dir", type=Path, help="Stage 06 output directory")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and not args.eval_dir:
        with tempfile.TemporaryDirectory(prefix="vfi_stats_smoke_") as work:
            root = Path(work)
            out = root / "out"
            evaluation.smoke_fixture(root, out)
            run(root, out, True)
    else:
        run(args.data_root, args.eval_dir or args.data_root / evaluation.OUT, args.smoke)


if __name__ == "__main__":
    main()
