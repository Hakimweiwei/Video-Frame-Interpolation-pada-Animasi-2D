import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import shapiro, wilcoxon

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config

METRIC_SPECS = [
    ("psnr", "PSNR (dB)", "higher_is_better", config.PRACTICAL_DELTA_PSNR),
    ("ssim", "SSIM", "higher_is_better", config.PRACTICAL_DELTA_SSIM),
    ("lpips", "LPIPS (720p)", "lower_is_better", config.PRACTICAL_DELTA_LPIPS),
    ("edge_error", "Edge Error (Sobel RGB)", "lower_is_better", None),
]


def paired_stat_test(baseline_values, proposed_values, metric_type: str = "higher_is_better") -> dict:
    baseline = np.asarray(baseline_values, dtype=np.float64)
    proposed = np.asarray(proposed_values, dtype=np.float64)

    if metric_type == "higher_is_better":
        diff = proposed - baseline
    elif metric_type == "lower_is_better":
        diff = baseline - proposed
    else:
        raise ValueError(f"metric_type tidak valid: {metric_type}")

    n = len(diff)
    mean_b = float(np.mean(baseline)) if n > 0 else np.nan
    mean_p = float(np.mean(proposed)) if n > 0 else np.nan
    mean_d = float(np.mean(diff)) if n > 0 else np.nan
    med_d = float(np.median(diff)) if n > 0 else np.nan

    if n == 0 or np.all(np.abs(diff) < 1e-12):
        return {
            "n": n, "mean_baseline": mean_b, "mean_finetuned": mean_p,
            "mean_diff": mean_d, "median_diff": med_d,
            "shapiro_stat": None, "shapiro_p": None, "is_normal": None,
            "wilcoxon_stat": None, "wilcoxon_p": None, "cohens_d": 0.0,
            "note": "All paired differences are zero or empty.",
        }

    if n >= 3 and np.std(diff, ddof=1) > 1e-12:
        sw, sp = shapiro(diff)
        sw, sp, is_norm = float(sw), float(sp), bool(sp >= 0.05)
    else:
        sw = sp = is_norm = None

    if n >= 2:
        try:
            ws, wp = wilcoxon(diff)
            ws, wp = float(ws), float(wp)
        except ValueError:
            ws = wp = None
        std_d = float(np.std(diff, ddof=1))
        if std_d <= 1e-8:
            cd = None
            note = "Cohen's d undefined (std_diff near zero)."
        else:
            cd = float(mean_d / std_d)
            note = "OK"
    else:
        ws = wp = cd = None
        note = "N < 2; Wilcoxon/Cohen's d undefined."

    return {
        "n": n, "mean_baseline": mean_b, "mean_finetuned": mean_p,
        "mean_diff": mean_d, "median_diff": med_d,
        "shapiro_stat": sw, "shapiro_p": sp, "is_normal": is_norm,
        "wilcoxon_stat": ws, "wilcoxon_p": wp, "cohens_d": cd, "note": note,
    }


def _load_thresholds(df_train: pd.DataFrame) -> dict:
    if config.JSON_SPLIT_THRESHOLDS.exists():
        return json.loads(config.JSON_SPLIT_THRESHOLDS.read_text(encoding="utf-8"))
    m = df_train["motion_score"].astype(float).values
    e = df_train["edge_score"].astype(float).values
    return {
        "motion": {
            "otsu": config.compute_otsu_threshold(m),
            "median": float(np.median(m)),
            "tercile_q67": float(np.percentile(m, 200.0 / 3.0)),
        },
        "edge": {
            "otsu": config.compute_otsu_threshold(e),
            "median": float(np.median(e)),
            "tercile_q67": float(np.percentile(e, 200.0 / 3.0)),
        },
    }


def compute_statistics() -> None:
    config.set_seed()
    ev = config.EVALUATION_DIR
    m0_csv = ev / "summary_metrics_model0.csv"
    base_csv = ev / "summary_metrics_baseline.csv"
    fine_csv = ev / "summary_metrics_finetuned.csv"

    if not base_csv.exists() or not fine_csv.exists():
        print("Error: summary_metrics_baseline.csv atau summary_metrics_finetuned.csv belum tersedia.")
        return

    df_base = pd.read_csv(base_csv)
    df_fine = pd.read_csv(fine_csv)
    if df_base.empty or df_fine.empty:
        print("Peringatan: File CSV metrik kosong.")
        return

    metric_cols = ["psnr", "ssim", "lpips", "edge_error"]
    avail = [c for c in metric_cols if c in df_base.columns and c in df_fine.columns]

    # Map clip_id -> Series_Group_ID dari test_triplets bila belum terisi
    clip_to_grp: Dict[str, str] = {}
    if config.CSV_TEST_TRIPLETS.exists():
        df_tt = pd.read_csv(config.CSV_TEST_TRIPLETS, keep_default_na=False)
        for _, r in df_tt[["clip_id", "Series_Group_ID"]].drop_duplicates().iterrows():
            clip_to_grp[str(r["clip_id"])] = str(r["Series_Group_ID"])

    for d in (df_base, df_fine):
        if "clip_id" not in d.columns:
            d["clip_id"] = d["triplet_id"].astype(str).apply(lambda x: x.rsplit("_T", 1)[0] if "_T" in x else x)
        if "Series_Group_ID" not in d.columns or (d["Series_Group_ID"].astype(str) == "").all():
            d["Series_Group_ID"] = d["clip_id"].astype(str).map(clip_to_grp).fillna("UNKNOWN")

    clip_base = df_base.groupby(["Series_Group_ID", "clip_id"])[avail].mean().reset_index()
    clip_fine = df_fine.groupby(["Series_Group_ID", "clip_id"])[avail].mean().reset_index()

    merged_clip = pd.merge(clip_base, clip_fine, on=["Series_Group_ID", "clip_id"], suffixes=("_baseline", "_finetuned"), how="inner")

    all_models_rows = []
    model_dfs = [("baseline", df_base, clip_base), ("finetuned", df_fine, clip_fine)]
    if m0_csv.exists():
        df_m0 = pd.read_csv(m0_csv)
        if not df_m0.empty:
            if "clip_id" not in df_m0.columns:
                df_m0["clip_id"] = df_m0["triplet_id"].astype(str).apply(lambda x: x.rsplit("_T", 1)[0] if "_T" in x else x)
            if "Series_Group_ID" not in df_m0.columns:
                df_m0["Series_Group_ID"] = df_m0["clip_id"].astype(str).map(clip_to_grp).fillna("UNKNOWN")
            clip_m0 = df_m0.groupby(["Series_Group_ID", "clip_id"])[avail].mean().reset_index()
            model_dfs.insert(0, ("model0", df_m0, clip_m0))
            merged_clip = pd.merge(
                merged_clip,
                clip_m0[["clip_id"] + avail].rename(columns={c: f"{c}_model0" for c in avail}),
                on="clip_id",
                how="left",
            )

    for m_name, df_trip_m, df_clip_m in model_dfs:
        row_s = {"model": m_name, "n_clips": len(df_clip_m), "n_triplets": len(df_trip_m)}
        for c in avail:
            row_s[f"clip_mean_{c}"] = float(df_clip_m[c].mean())
            row_s[f"triplet_mean_{c}"] = float(df_trip_m[c].mean())
        all_models_rows.append(row_s)

    pd.DataFrame(all_models_rows).to_csv(ev / "summary_metrics_all_models.csv", index=False)
    merged_clip.to_csv(ev / "per_clip_metrics.csv", index=False)

    # Uji Wilcoxon + Cohen's d + ambang praktis per klip
    stat_rows: List[dict] = []
    comparisons = [("finetuned_vs_baseline", "_baseline", "_finetuned")]
    if f"{avail[0]}_model0" in merged_clip.columns:
        comparisons.append(("baseline_vs_model0", "_model0", "_baseline"))
        comparisons.append(("finetuned_vs_model0", "_model0", "_finetuned"))

    print(f"=== STATISTICAL ANALYSIS (PAIRED PER-CLIP, N={len(merged_clip)} KLIP) ===")
    for comp_name, sfx_a, sfx_b in comparisons:
        for col, label, m_type, prac_th in METRIC_SPECS:
            if col not in avail:
                continue
            res = paired_stat_test(merged_clip[f"{col}{sfx_a}"].values, merged_clip[f"{col}{sfx_b}"].values, metric_type=m_type)
            res["comparison"] = comp_name
            res["metric"] = col
            res["practical_threshold"] = prac_th
            res["meets_practical_threshold"] = (bool(res["mean_diff"] >= prac_th) if prac_th is not None else None)
            stat_rows.append(res)
            print(
                f"[{comp_name}] {label}: base={res['mean_baseline']:.4f} -> prop={res['mean_finetuned']:.4f} | "
                f"diff={res['mean_diff']:+.4f}, Wilcoxon p={res['wilcoxon_p']}, d={res['cohens_d']}"
            )

    pd.DataFrame(stat_rows).to_csv(ev / "statistical_test_results.csv", index=False)

    # Tabel deskriptif per waralaba (Series_Group_ID)
    fran_rows = []
    trip_counts_by_grp = df_fine.groupby("Series_Group_ID")["triplet_id"].count().to_dict()
    for grp, gdf in merged_clip.groupby("Series_Group_ID"):
        frow = {
            "Series_Group_ID": grp,
            "n_clips": len(gdf),
            "n_triplets": int(trip_counts_by_grp.get(grp, 0)),
            "note": "Deskriptif konsistensi lintas waralaba (N test grup kecil; uji inferensial pada tingkat klip).",
        }
        for col, _, m_type, _ in METRIC_SPECS:
            if col not in avail:
                continue
            mb = float(gdf[f"{col}_baseline"].mean())
            mf = float(gdf[f"{col}_finetuned"].mean())
            frow[f"mean_{col}_baseline"] = mb
            frow[f"mean_{col}_finetuned"] = mf
            frow[f"delta_{col}"] = (mf - mb) if m_type == "higher_is_better" else (mb - mf)
        fran_rows.append(frow)

    if fran_rows:
        df_fran_tmp = pd.DataFrame(fran_rows)
        macro_row: dict = {
            "Series_Group_ID": "MACRO_AVERAGE",
            "n_clips": int(df_fran_tmp["n_clips"].sum()),
            "n_triplets": int(df_fran_tmp["n_triplets"].sum()),
            "note": "Rata-rata tak-tertimbang (macro-average) lintas waralaba uji.",
        }
        for col, _, _, _ in METRIC_SPECS:
            if col not in avail:
                continue
            for prefix in ("mean", "delta"):
                k = f"{prefix}_{col}" if prefix == "delta" else f"mean_{col}_baseline"
                if k in df_fran_tmp.columns:
                    macro_row[k] = float(df_fran_tmp[k].mean())
            kf = f"mean_{col}_finetuned"
            if kf in df_fran_tmp.columns:
                macro_row[kf] = float(df_fran_tmp[kf].mean())
        fran_rows.append(macro_row)

    pd.DataFrame(fran_rows).to_csv(ev / "per_franchise_descriptive.csv", index=False)

    # Analisis Matriks 2x2 Motion-Edge (RQ2): 3 metode threshold (Otsu, Median, Tercile) x 2 level (triplet & clip)
    if config.CSV_TEST_TRIPLETS.exists() and config.CSV_TRAIN_TRIPLETS.exists():
        df_train = pd.read_csv(config.CSV_TRAIN_TRIPLETS, keep_default_na=False)
        df_test = pd.read_csv(config.CSV_TEST_TRIPLETS, keep_default_na=False)
        thresholds = _load_thresholds(df_train)

        trip_merged = pd.merge(
            df_base[["triplet_id", "clip_id"] + avail],
            df_fine[["triplet_id"] + avail],
            on="triplet_id",
            suffixes=("_baseline", "_finetuned"),
            how="inner",
        ).merge(df_test[["triplet_id", "motion_score", "edge_score"]], on="triplet_id", how="inner")

        clip_feats = df_test.groupby("clip_id")[["motion_score", "edge_score"]].mean().reset_index()
        clip_merged = pd.merge(merged_clip, clip_feats, on="clip_id", how="inner")

        matrix_rows: List[dict] = []
        for method_key, th_field in (("otsu", "otsu"), ("median", "median"), ("tercile_q67", "tercile_q67")):
            m_th = float(thresholds["motion"][th_field])
            e_th = float(thresholds["edge"][th_field])
            for agg_level, src_df, unit_name in (("triplet", trip_merged, "n_units"), ("clip", clip_merged, "n_units")):
                if src_df.empty:
                    continue
                tmp = src_df.copy()
                tmp["matrix_cell"] = np.where(tmp["motion_score"].astype(float) > m_th, "High-Motion", "Low-Motion") + " / " + np.where(
                    tmp["edge_score"].astype(float) > e_th, "High-Edge", "Low-Edge"
                )
                for cell_name, cgrp in tmp.groupby("matrix_cell"):
                    rdict = {
                        "aggregation": agg_level,
                        "threshold_method": method_key,
                        "motion_thresh": m_th,
                        "edge_thresh": e_th,
                        "cell": cell_name,
                        unit_name: len(cgrp),
                    }
                    for col, _, m_type, _ in METRIC_SPECS:
                        if col not in avail:
                            continue
                        mb = float(cgrp[f"{col}_baseline"].mean())
                        mf = float(cgrp[f"{col}_finetuned"].mean())
                        rdict[f"mean_{col}_baseline"] = mb
                        rdict[f"mean_{col}_finetuned"] = mf
                        rdict[f"gain_{col}"] = (mf - mb) if m_type == "higher_is_better" else (mb - mf)
                    matrix_rows.append(rdict)

        df_mat = pd.DataFrame(matrix_rows)
        df_mat.to_csv(ev / "motion_edge_matrix_rq2.csv", index=False)
        print(f"\nAnalisis Matriks 2x2 RQ2 (3 cutoff x 2 level) tersimpan -> {ev / 'motion_edge_matrix_rq2.csv'}")


if __name__ == "__main__":
    compute_statistics()
