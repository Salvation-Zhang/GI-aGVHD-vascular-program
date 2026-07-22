
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
import seaborn as sns
import matplotlib.pyplot as plt

out_dir = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
spot_path = out_dir / "expanded_spatial_spot_scores_for_composite.csv"
enrich_path = out_dir / "expanded_endothelial_high_vs_other_module_enrichment.csv"

rng = np.random.default_rng(20260719)
n_permutations = 1000
vascular_modules = [
    "Endothelial_activation",
    "Leukocyte_adhesion_trafficking",
    "Coagulation_thrombosis",
    "Complement",
    "ECM_fibrosis",
    "IFN_II_response",
]

sample_cols = ["patient", "sample", "sample_type", "grade"]


def zscore_within_sample(df, cols):
    out = df.copy()
    for c in cols:
        mean = out[c].mean()
        sd = out[c].std(ddof=0)
        out[f"z_{c}"] = (out[c] - mean) / sd if sd and not np.isnan(sd) else 0.0
    return out


def odds_ratio_from_counts(a, b, c, d):
    # Haldane correction for stability when a cell is zero.
    return ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))


def permutation_overlap(endo_high, vascular_high, n_perm):
    observed = int(np.sum(endo_high & vascular_high))
    endo_n = int(np.sum(endo_high))
    vascular_n = int(np.sum(vascular_high))
    n = len(endo_high)

    perm_counts = np.empty(n_perm, dtype=int)
    vascular_idx = np.where(vascular_high)[0]
    for i in range(n_perm):
        shuffled = np.zeros(n, dtype=bool)
        shuffled[rng.choice(n, size=vascular_n, replace=False)] = True
        perm_counts[i] = int(np.sum(endo_high & shuffled))

    empirical_p_ge = (1 + np.sum(perm_counts >= observed)) / (n_perm + 1)
    expected_mean = float(perm_counts.mean())
    expected_sd = float(perm_counts.std(ddof=1))
    z = (observed - expected_mean) / expected_sd if expected_sd > 0 else np.nan
    return observed, expected_mean, expected_sd, z, empirical_p_ge


def main():
    print("读取 spatial spot scores...")
    spots = pd.read_csv(spot_path)

    required = [f"{m}_score" for m in vascular_modules]
    missing = [c for c in required if c not in spots.columns]
    if missing:
        raise KeyError(f"缺少 composite 所需列: {missing}")

    all_rows = []
    overlap_rows = []
    high_vs_other_rows = []

    for key, sub in spots.groupby(sample_cols, dropna=False):
        patient, sample, sample_type, grade = key
        sub = sub.copy()
        sub = zscore_within_sample(sub, required)
        z_cols = [f"z_{c}" for c in required]
        sub["vascular_injury_composite"] = sub[z_cols].mean(axis=1)

        cutoff = sub.loc[sub["vascular_injury_composite"].notna(), "vascular_injury_composite"].quantile(0.75)
        sub["vascular_injury_high"] = sub["vascular_injury_composite"] >= cutoff

        endo_high = sub["endothelial_high"].astype(bool).to_numpy()
        vascular_high = sub["vascular_injury_high"].astype(bool).to_numpy()

        a = int(np.sum(endo_high & vascular_high))
        b = int(np.sum(endo_high & ~vascular_high))
        c = int(np.sum(~endo_high & vascular_high))
        d = int(np.sum(~endo_high & ~vascular_high))
        fisher_or, fisher_p = fisher_exact([[a, b], [c, d]], alternative="greater")
        stable_or = odds_ratio_from_counts(a, b, c, d)
        obs, exp_mean, exp_sd, perm_z, emp_p = permutation_overlap(endo_high, vascular_high, n_permutations)

        high = sub[sub["endothelial_high"].astype(bool)]
        other = sub[~sub["endothelial_high"].astype(bool)]

        meta = {
            "patient": patient,
            "sample": sample,
            "sample_type": sample_type,
            "grade": grade,
            "total_spot_n": len(sub),
            "endothelial_high_spot_n": int(endo_high.sum()),
            "vascular_injury_high_spot_n": int(vascular_high.sum()),
        }

        overlap_rows.append({
            **meta,
            "overlap_n": a,
            "endo_high_only_n": b,
            "vascular_high_only_n": c,
            "neither_high_n": d,
            "overlap_fraction_of_endo_high": a / max(a + b, 1),
            "overlap_fraction_of_vascular_high": a / max(a + c, 1),
            "fisher_odds_ratio": fisher_or,
            "haldane_odds_ratio": stable_or,
            "fisher_p_spot_level_descriptive_only": fisher_p,
            "permutation_expected_overlap_n": exp_mean,
            "permutation_overlap_sd": exp_sd,
            "permutation_z": perm_z,
            "permutation_empirical_p_descriptive_only": emp_p,
        })

        high_vs_other_rows.append({
            **meta,
            "endothelial_high_composite_mean": high["vascular_injury_composite"].mean(),
            "other_composite_mean": other["vascular_injury_composite"].mean(),
            "difference_high_minus_other": high["vascular_injury_composite"].mean() - other["vascular_injury_composite"].mean(),
            "ratio_high_over_other_shifted": (high["vascular_injury_composite"].mean() + 5) / (other["vascular_injury_composite"].mean() + 5),
        })

        keep = sample_cols + ["endothelial_score", "endothelial_high", "vascular_injury_composite", "vascular_injury_high"] + required
        all_rows.append(sub[keep])

    composite_scores = pd.concat(all_rows, ignore_index=True)
    overlap = pd.DataFrame(overlap_rows)
    high_vs_other = pd.DataFrame(high_vs_other_rows)

    composite_path = out_dir / "spatial_vascular_injury_composite_scores.csv"
    overlap_path = out_dir / "spatial_endothelial_vascular_overlap_permutation.csv"
    high_other_path = out_dir / "spatial_vascular_composite_endothelial_high_vs_other.csv"
    composite_scores.to_csv(composite_path, index=False)
    overlap.to_csv(overlap_path, index=False)
    high_vs_other.to_csv(high_other_path, index=False)

    # Patient-sample level grade comparisons, not spot-level inference.
    comp_rows = []
    for metric in ["overlap_fraction_of_endo_high", "haldane_odds_ratio", "permutation_z", "difference_high_minus_other"]:
        source = overlap if metric != "difference_high_minus_other" else high_vs_other
        mild = source.loc[source["grade"] == "Mild", metric].dropna()
        severe = source.loc[source["grade"] == "Severe", metric].dropna()
        stat, p = mannwhitneyu(mild, severe, alternative="two-sided") if len(mild) and len(severe) else (np.nan, np.nan)
        comp_rows.append({
            "metric": metric,
            "mild_n": len(mild),
            "severe_n": len(severe),
            "mild_mean": mild.mean(),
            "severe_mean": severe.mean(),
            "mean_diff_severe_minus_mild": severe.mean() - mild.mean(),
            "mild_median": mild.median(),
            "severe_median": severe.median(),
            "mannwhitney_u": stat,
            "p_value": p,
        })
    grade_comp = pd.DataFrame(comp_rows)
    grade_comp_path = out_dir / "spatial_composite_overlap_grade_comparison.csv"
    grade_comp.to_csv(grade_comp_path, index=False)

    # Leave-one-module-out robustness from existing module enrichment table.
    enrich = pd.read_csv(enrich_path)
    wide = enrich[enrich["module"].isin(vascular_modules)].pivot_table(
        index=sample_cols,
        columns="module",
        values="difference_high_minus_other",
        aggfunc="mean",
    ).reset_index()

    loo_rows = []
    available = [m for m in vascular_modules if m in wide.columns]
    for dropped in [None] + available:
        used = [m for m in available if m != dropped]
        tmp = wide.copy()
        z = tmp[used].copy()
        for c in used:
            sd = z[c].std(ddof=0)
            z[c] = (z[c] - z[c].mean()) / sd if sd and not np.isnan(sd) else 0.0
        tmp["loo_composite_enrichment"] = z.mean(axis=1)
        mild = tmp.loc[tmp["grade"] == "Mild", "loo_composite_enrichment"].dropna()
        severe = tmp.loc[tmp["grade"] == "Severe", "loo_composite_enrichment"].dropna()
        stat, p = mannwhitneyu(mild, severe, alternative="two-sided") if len(mild) and len(severe) else (np.nan, np.nan)
        loo_rows.append({
            "dropped_module": dropped if dropped else "none_full_composite",
            "used_module_n": len(used),
            "mild_n": len(mild),
            "severe_n": len(severe),
            "mild_mean": mild.mean(),
            "severe_mean": severe.mean(),
            "mean_diff_severe_minus_mild": severe.mean() - mild.mean(),
            "mild_median": mild.median(),
            "severe_median": severe.median(),
            "mannwhitney_u": stat,
            "p_value": p,
        })
    loo = pd.DataFrame(loo_rows)
    loo_path = out_dir / "composite_leave_one_module_out_validation.csv"
    loo.to_csv(loo_path, index=False)

    # Plots.
    sns.set_theme(style="whitegrid", font_scale=1.05)
    plot = overlap.copy()
    plot["grade"] = pd.Categorical(plot["grade"], categories=["ND", "Mild", "Severe"], ordered=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    metrics = [
        ("overlap_fraction_of_endo_high", "Overlap fraction\nof endothelial-high"),
        ("haldane_odds_ratio", "Overlap odds ratio"),
        ("permutation_z", "Permutation z-score"),
    ]
    for ax, (metric, label) in zip(axes, metrics):
        sns.stripplot(
            data=plot,
            x="grade",
            y=metric,
            order=["ND", "Mild", "Severe"],
            hue="grade",
            palette={"ND": "#777777", "Mild": "#2E86AB", "Severe": "#D1495B"},
            jitter=0.16,
            size=7,
            ax=ax,
            legend=False,
        )
        for _, r in plot.iterrows():
            ax.text(["ND", "Mild", "Severe"].index(r["grade"]) + 0.04, r[metric], r["sample"], fontsize=8, va="center")
        ax.set_xlabel("")
        ax.set_ylabel(label)
        ax.set_title(metric)
    fig.suptitle("Spatial overlap between endothelial-high and vascular-injury-high spots", y=1.08)
    overlap_png = out_dir / "spatial_endothelial_vascular_overlap_plot.png"
    overlap_pdf = out_dir / "spatial_endothelial_vascular_overlap_plot.pdf"
    fig.savefig(overlap_png, dpi=300, bbox_inches="tight")
    fig.savefig(overlap_pdf, bbox_inches="tight")
    plt.close(fig)

    plot2 = high_vs_other.copy()
    plot2["grade"] = pd.Categorical(plot2["grade"], categories=["ND", "Mild", "Severe"], ordered=True)
    plt.figure(figsize=(5.5, 4.2))
    sns.stripplot(
        data=plot2,
        x="grade",
        y="difference_high_minus_other",
        order=["ND", "Mild", "Severe"],
        hue="grade",
        palette={"ND": "#777777", "Mild": "#2E86AB", "Severe": "#D1495B"},
        jitter=0.16,
        size=7,
        legend=False,
    )
    plt.axhline(0, color="black", linestyle="--", linewidth=0.8)
    for _, r in plot2.iterrows():
        plt.text(["ND", "Mild", "Severe"].index(r["grade"]) + 0.04, r["difference_high_minus_other"], r["sample"], fontsize=8, va="center")
    plt.xlabel("")
    plt.ylabel("Composite score: endothelial-high minus other")
    plt.title("Vascular injury composite enrichment in endothelial-high spots")
    plt.tight_layout()
    comp_png = out_dir / "spatial_vascular_composite_enrichment_plot.png"
    comp_pdf = out_dir / "spatial_vascular_composite_enrichment_plot.pdf"
    plt.savefig(comp_png, dpi=300, bbox_inches="tight")
    plt.savefig(comp_pdf, bbox_inches="tight")
    plt.close()

    print("Composite modules:", vascular_modules)
    print("Permutation n:", n_permutations)
    print("Overlap results:")
    print(overlap.to_string(index=False))
    print("Composite endothelial-high vs other:")
    print(high_vs_other.to_string(index=False))
    print("Patient-sample grade comparisons:")
    print(grade_comp.to_string(index=False))
    print("Leave-one-module-out robustness:")
    print(loo.to_string(index=False))
    print(composite_path)
    print(overlap_path)
    print(high_other_path)
    print(grade_comp_path)
    print(loo_path)
    print(overlap_png)
    print(comp_png)
    print("完成 spatial composite overlap/permutation analysis")

if __name__ == "__main__":
    main()

