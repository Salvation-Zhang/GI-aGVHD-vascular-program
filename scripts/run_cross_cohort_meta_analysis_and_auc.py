
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import norm, mannwhitneyu
import seaborn as sns
import matplotlib.pyplot as plt

out_dir = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
gse134_dir = out_dir / "external_validation_GSE134662"
gse215_dir = out_dir / "external_validation_GSE215068"

spatial_rank_path = out_dir / "expanded_spatial_correlation_module_rank.csv"
spatial_enrich_path = out_dir / "expanded_endothelial_high_vs_other_module_enrichment.csv"
overlap_path = out_dir / "spatial_endothelial_vascular_overlap_permutation.csv"
gse134_comp_path = gse134_dir / "GSE134662_gvhd_vs_normal_module_comparison.csv"
gse134_scores_path = gse134_dir / "GSE134662_deep_module_scores.csv"
gse215_comp_path = gse215_dir / "GSE215068_manual_gvhd_vs_non_gvhd_module_comparison.csv"
gse215_scores_path = gse215_dir / "GSE215068_manual_group_module_scores.csv"
modules_path = Path(__file__).resolve().parents[1] / "modules" / "locked_module_definitions.csv"
gse134_expr_path = gse134_dir / "GSE134662_Clinical_Pairs.txt.gz"
gse215_expr_path = gse215_dir / "GSE215068_symbol_expression_matrix.csv"
gse215_group_path = gse215_dir / "GSE215068_manual_group_template.csv"

vascular_modules = [
    "Endothelial_activation",
    "Leukocyte_adhesion_trafficking",
    "Coagulation_thrombosis",
    "Complement",
    "ECM_fibrosis",
    "IFN_II_response",
]

candidate_panel_genes = [
    "VWF", "ICAM1", "VCAM1", "SELE", "SELP", "ANGPT2", "EDN1", "THBD", "PLVAP", "ACKR1",
    "CXCL8", "CXCL9", "CXCL10", "CXCL12", "CCL2", "CCL5",
    "F3", "SERPINE1", "PROCR", "PLAUR", "F2R", "TFPI",
    "C1QA", "C1QB", "C1QC", "C3", "C4A", "C4B", "CFB", "CFD", "CFH",
    "COL1A1", "COL1A2", "COL3A1", "COL4A1", "COL4A2", "FN1", "POSTN", "SPARC", "TIMP1", "MMP2", "MMP9",
    "STAT1", "IRF1", "GBP1", "GBP2", "GBP5", "HLA-DRA", "HLA-DRB1", "TAP1", "PSMB9",
]


def auc_from_scores(y, score):
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    pos = score[y == 1]
    neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    u, _ = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg)))


def bootstrap_auc(y, score, n_boot=2000, seed=20260719):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    mask = np.isfinite(score)
    y = y[mask]
    score = score[mask]
    auc = auc_from_scores(y, score)
    vals = []
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    for _ in range(n_boot):
        sample_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        sample_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        idx = np.concatenate([sample_pos, sample_neg])
        vals.append(auc_from_scores(y[idx], score[idx]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return auc, lo, hi


def z_from_p_direction(p, effect):
    if pd.isna(p) or p <= 0:
        p = 1e-300
    if p > 1:
        p = 1.0
    sign = 1 if effect >= 0 else -1
    return sign * norm.isf(p / 2)


def combine_stouffer(zs):
    zs = [z for z in zs if np.isfinite(z)]
    if not zs:
        return np.nan, np.nan
    z = np.sum(zs) / np.sqrt(len(zs))
    p = 2 * norm.sf(abs(z))
    return z, p


def prepare_spatial_summary():
    rank = pd.read_csv(spatial_rank_path)
    if "mean_spearman_rho" not in rank.columns:
        value_cols = [c for c in rank.columns if c != "module"]
        rank = rank.rename(columns={value_cols[0]: "mean_spearman_rho"})
    enrich = pd.read_csv(spatial_enrich_path)
    es = enrich.groupby("module")["difference_high_minus_other"].agg(["mean", "median", "min", "max", "count"]).reset_index()
    es = es.rename(columns={"mean": "spatial_mean_endo_high_enrichment", "median": "spatial_median_endo_high_enrichment"})
    return rank[["module", "mean_spearman_rho"]].merge(es[["module", "spatial_mean_endo_high_enrichment", "spatial_median_endo_high_enrichment"]], on="module", how="outer")


def prepare_bulk_comparison(path, prefix, effect_col, p_col):
    df = pd.read_csv(path)
    out = df[["module", effect_col, p_col]].copy()
    out = out.rename(columns={effect_col: f"{prefix}_effect", p_col: f"{prefix}_p"})
    out[f"{prefix}_z"] = [z_from_p_direction(p, e) for p, e in zip(out[f"{prefix}_p"], out[f"{prefix}_effect"])]
    return out


def add_composite_if_needed(df):
    if "Vascular_injury_composite" in df.columns:
        return df
    available = [m for m in vascular_modules if m in df.columns]
    z = df[available].copy()
    for c in available:
        sd = z[c].std(ddof=0)
        z[c] = (z[c] - z[c].mean()) / sd if sd and not np.isnan(sd) else 0
    df = df.copy()
    df["Vascular_injury_composite"] = z.mean(axis=1)
    return df


def auc_tables():
    rows = []
    # GSE134662: state GVHD vs Normal.
    g134 = pd.read_csv(gse134_scores_path)
    g134 = add_composite_if_needed(g134)
    y134 = (g134["state"] == "GVHD").astype(int).to_numpy()
    for col in vascular_modules + ["IFN_I_response", "TNF_NFKB", "Vascular_injury_composite"]:
        if col in g134.columns:
            auc, lo, hi = bootstrap_auc(y134, g134[col].to_numpy())
            rows.append({"cohort": "GSE134662", "feature": col, "positive_group": "GVHD", "negative_group": "Normal", "auc": auc, "auc_ci_low": lo, "auc_ci_high": hi, "n_positive": int(y134.sum()), "n_negative": int((1-y134).sum())})

    # GSE215068: manual groups.
    g215 = pd.read_csv(gse215_scores_path)
    g215 = add_composite_if_needed(g215)
    y215 = (g215["group"] == "GVHD").astype(int).to_numpy()
    for col in vascular_modules + ["IFN_I_response", "TNF_NFKB", "Vascular_injury_composite"]:
        if col in g215.columns:
            auc, lo, hi = bootstrap_auc(y215, g215[col].to_numpy())
            rows.append({"cohort": "GSE215068", "feature": col, "positive_group": "GVHD", "negative_group": "Non_GVHD", "auc": auc, "auc_ci_low": lo, "auc_ci_high": hi, "n_positive": int(y215.sum()), "n_negative": int((1-y215).sum())})
    return pd.DataFrame(rows)


def read_gse134_expr():
    expr = pd.read_csv(gse134_expr_path, sep="\t", compression="gzip", index_col=0)
    expr.index = expr.index.astype(str)
    expr = expr.apply(pd.to_numeric, errors="coerce")
    expr = expr.groupby(expr.index).mean()
    meta = []
    for c in expr.columns:
        group = "Normal" if str(c).startswith("Normal") else "GVHD"
        meta.append({"sample": c, "group": group})
    return expr, pd.DataFrame(meta)


def read_gse215_expr():
    expr = pd.read_csv(gse215_expr_path, index_col=0)
    groups = pd.read_csv(gse215_group_path, dtype=str, encoding="utf-8-sig").fillna("")
    groups.columns = [str(c).strip().lstrip("\ufeff") for c in groups.columns]
    expr = expr[[c for c in expr.columns if c in set(groups["sample"])]].copy()
    meta = groups[groups["sample"].isin(expr.columns)][["sample", "group"]].copy()
    return expr, meta


def gene_level_stats(expr, meta, cohort, control_name):
    rows = []
    meta = meta.set_index("sample")
    common = [c for c in expr.columns if c in meta.index]
    expr = expr[common]
    for gene in candidate_panel_genes:
        if gene not in expr.index:
            continue
        vals = expr.loc[gene]
        group = meta.loc[common, "group"]
        gvhd = vals[group == "GVHD"].dropna()
        ctrl = vals[group == control_name].dropna()
        if len(gvhd) and len(ctrl):
            stat, p = mannwhitneyu(gvhd, ctrl, alternative="two-sided")
        else:
            stat, p = np.nan, np.nan
        rows.append({
            "cohort": cohort,
            "gene": gene,
            "control_group": control_name,
            "control_n": len(ctrl),
            "gvhd_n": len(gvhd),
            "control_mean": ctrl.mean(),
            "gvhd_mean": gvhd.mean(),
            "mean_diff_gvhd_minus_control": gvhd.mean() - ctrl.mean(),
            "control_median": ctrl.median(),
            "gvhd_median": gvhd.median(),
            "median_diff_gvhd_minus_control": gvhd.median() - ctrl.median(),
            "mannwhitney_u": stat,
            "p_value": p,
            "z": z_from_p_direction(p, gvhd.mean() - ctrl.mean()),
        })
    return pd.DataFrame(rows)


def main():
    spatial = prepare_spatial_summary()
    g134 = prepare_bulk_comparison(gse134_comp_path, "GSE134662", "mean_diff_gvhd_minus_normal", "p_value")
    g215 = prepare_bulk_comparison(gse215_comp_path, "GSE215068", "mean_diff_gvhd_minus_non_gvhd", "p_value")

    evidence = spatial.merge(g134, on="module", how="outer").merge(g215, on="module", how="outer")
    rows = []
    for _, r in evidence.iterrows():
        zs = [r.get("GSE134662_z", np.nan), r.get("GSE215068_z", np.nan)]
        z, p = combine_stouffer(zs)
        direction_consistency = int((r.get("GSE134662_effect", np.nan) > 0)) + int((r.get("GSE215068_effect", np.nan) > 0))
        score = 0
        score += 1 if r.get("mean_spearman_rho", 0) > 0.15 else 0
        score += 1 if r.get("spatial_mean_endo_high_enrichment", 0) > 0 else 0
        score += direction_consistency
        score += 1 if pd.notna(r.get("GSE134662_p")) and r.get("GSE134662_p") < 0.05 and r.get("GSE134662_effect") > 0 else 0
        score += 1 if pd.notna(r.get("GSE215068_p")) and r.get("GSE215068_p") < 0.05 and r.get("GSE215068_effect") > 0 else 0
        rows.append({**r.to_dict(), "bulk_meta_z": z, "bulk_meta_p": p, "bulk_direction_consistency_0_to_2": direction_consistency, "evidence_score_0_to_6": score})
    evidence = pd.DataFrame(rows).sort_values(["evidence_score_0_to_6", "bulk_meta_z"], ascending=[False, False])
    evidence_path = out_dir / "multicohort_evidence_rank.csv"
    evidence.to_csv(evidence_path, index=False)

    auc = auc_tables()
    auc_path = out_dir / "vascular_injury_composite_auc.csv"
    auc.to_csv(auc_path, index=False)

    expr134, meta134 = read_gse134_expr()
    gene134 = gene_level_stats(expr134, meta134, "GSE134662", "Normal")
    expr215, meta215 = read_gse215_expr()
    gene215 = gene_level_stats(expr215, meta215, "GSE215068", "Non_GVHD")

    genes = pd.concat([gene134, gene215], ignore_index=True)
    gene_summary_rows = []
    for gene, sub in genes.groupby("gene"):
        z, p = combine_stouffer(sub["z"].tolist())
        diff_pos = int((sub["mean_diff_gvhd_minus_control"] > 0).sum())
        sig_pos = int(((sub["mean_diff_gvhd_minus_control"] > 0) & (sub["p_value"] < 0.05)).sum())
        gene_summary_rows.append({
            "gene": gene,
            "cohort_n": len(sub),
            "positive_direction_cohort_n": diff_pos,
            "significant_positive_cohort_n": sig_pos,
            "meta_z": z,
            "meta_p": p,
            "mean_effect_across_cohorts": sub["mean_diff_gvhd_minus_control"].mean(),
            "GSE134662_effect": sub.loc[sub["cohort"] == "GSE134662", "mean_diff_gvhd_minus_control"].iloc[0] if (sub["cohort"] == "GSE134662").any() else np.nan,
            "GSE134662_p": sub.loc[sub["cohort"] == "GSE134662", "p_value"].iloc[0] if (sub["cohort"] == "GSE134662").any() else np.nan,
            "GSE215068_effect": sub.loc[sub["cohort"] == "GSE215068", "mean_diff_gvhd_minus_control"].iloc[0] if (sub["cohort"] == "GSE215068").any() else np.nan,
            "GSE215068_p": sub.loc[sub["cohort"] == "GSE215068", "p_value"].iloc[0] if (sub["cohort"] == "GSE215068").any() else np.nan,
        })
    gene_summary = pd.DataFrame(gene_summary_rows).sort_values(["significant_positive_cohort_n", "positive_direction_cohort_n", "meta_z"], ascending=[False, False, False])
    genes.to_csv(out_dir / "core_candidate_gene_stats_by_cohort.csv", index=False)
    gene_panel_path = out_dir / "core_reproducible_gene_panel.csv"
    gene_summary.to_csv(gene_panel_path, index=False)

    # Summary figure.
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    top_ev = evidence.head(10).copy().iloc[::-1]
    axes[0, 0].barh(top_ev["module"], top_ev["evidence_score_0_to_6"], color="#3A7CA5")
    axes[0, 0].set_xlabel("Evidence score")
    axes[0, 0].set_title("Cross-cohort module evidence rank")

    auc_plot = auc[auc["feature"].isin(vascular_modules + ["Vascular_injury_composite"])].copy()
    sns.pointplot(data=auc_plot, x="auc", y="feature", hue="cohort", ax=axes[0, 1], dodge=0.35, errorbar=None)
    for _, r in auc_plot.iterrows():
        ytick = list(axes[0, 1].get_yticklabels())
    axes[0, 1].axvline(0.5, color="black", linestyle="--", linewidth=0.8)
    axes[0, 1].set_xlim(0.3, 1.0)
    axes[0, 1].set_xlabel("AUROC")
    axes[0, 1].set_ylabel("")
    axes[0, 1].set_title("Bulk-cohort diagnostic performance")

    heat_cols = ["mean_spearman_rho", "spatial_mean_endo_high_enrichment", "GSE134662_effect", "GSE215068_effect", "bulk_meta_z"]
    heat = evidence.set_index("module")[heat_cols].copy()
    heat = heat.loc[[m for m in evidence.head(12)["module"] if m in heat.index]]
    heat_z = heat.copy()
    for c in heat_z.columns:
        sd = heat_z[c].std(ddof=0)
        heat_z[c] = (heat_z[c] - heat_z[c].mean()) / sd if sd and not np.isnan(sd) else 0
    sns.heatmap(heat_z, cmap="vlag", center=0, ax=axes[1, 0], cbar_kws={"label": "Column z-score"}, linewidths=0.3, linecolor="white")
    axes[1, 0].set_title("Integrated spatial and external evidence")
    axes[1, 0].set_xlabel("")
    axes[1, 0].set_ylabel("Module")

    top_genes = gene_summary.head(15).iloc[::-1]
    axes[1, 1].barh(top_genes["gene"], -np.log10(top_genes["meta_p"].clip(lower=1e-300)), color="#D1495B")
    axes[1, 1].set_xlabel("-log10 meta P")
    axes[1, 1].set_title("Reproducible candidate gene panel")

    fig.suptitle("Multi-cohort endothelial vascular injury evidence summary", fontsize=14)
    fig_png = out_dir / "multicohort_summary_figure.png"
    fig_pdf = out_dir / "multicohort_summary_figure.pdf"
    fig.savefig(fig_png, dpi=300, bbox_inches="tight")
    fig.savefig(fig_pdf, bbox_inches="tight")
    plt.close(fig)

    print("Top module evidence:")
    print(evidence.head(12).to_string(index=False))
    print("AUC results:")
    print(auc.to_string(index=False))
    print("Top reproducible genes:")
    print(gene_summary.head(20).to_string(index=False))
    print(evidence_path)
    print(auc_path)
    print(gene_panel_path)
    print(fig_png)
    print("完成 cross-cohort meta-analysis and AUC")

if __name__ == "__main__":
    main()

