
from pathlib import Path
import os
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.stats import mannwhitneyu, spearmanr
import seaborn as sns
import matplotlib.pyplot as plt

h5ad_path = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve() / "downloaded_project_data" / "GSE307215" / "GSE307215_adata_integrate.h5ad"
modules_path = Path(__file__).resolve().parents[1] / "modules" / "locked_module_definitions.csv"
out_dir = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()

patient_col = "patient"
sample_col = "sample"
chunk_size = 5000
quantile_threshold = 0.75

endothelial_markers = [
    "PECAM1", "VWF", "KDR", "ENG", "ESAM", "CDH5", "CLDN5",
    "RAMP2", "EMCN", "ACKR1", "SELE", "ICAM1", "VCAM1"
]

print("读取 h5ad...")
adata = ad.read_h5ad(h5ad_path, backed="r")
obs = adata.obs[[patient_col, sample_col, "sample_type", "grade"]].copy()
var_names = pd.Index(adata.var_names.astype(str))
gene_to_col = {g: i for i, g in enumerate(var_names)}

modules = pd.read_csv(modules_path)
modules["module"] = modules["module"].astype(str)
modules["gene"] = modules["gene"].astype(str)

module_indices = {}
qc_rows = []
for module, group in modules.groupby("module", sort=False):
    genes = list(group["gene"].drop_duplicates())
    matched = [g for g in genes if g in gene_to_col]
    missing = [g for g in genes if g not in gene_to_col]
    if matched:
        module_indices[module] = [gene_to_col[g] for g in matched]
    qc_rows.append({
        "module": module,
        "input_gene_n": len(genes),
        "matched_gene_n": len(matched),
        "missing_gene_n": len(missing),
        "matched_genes": ";".join(matched),
        "missing_genes": ";".join(missing),
    })

qc = pd.DataFrame(qc_rows)
qc_path = out_dir / "expanded_module_gene_match_qc.csv"
qc.to_csv(qc_path, index=False)

endo_idx = [gene_to_col[g] for g in endothelial_markers if g in gene_to_col]
if not endo_idx:
    raise ValueError("没有 endothelial marker 匹配到 var_names。")

print(f"扩展模块数: {len(module_indices)}")
print(qc[["module", "input_gene_n", "matched_gene_n", "missing_gene_n"]].to_string(index=False))

rows = []
for start in range(0, adata.n_obs, chunk_size):
    end = min(start + chunk_size, adata.n_obs)
    print(f"计算扩展模块分数 {start}:{end} / {adata.n_obs}")

    x = adata.X[start:end]
    if sparse.issparse(x):
        x = x.tocsr()
    else:
        x = sparse.csr_matrix(x)

    chunk = obs.iloc[start:end].copy()

    s = x[:, endo_idx].mean(axis=1)
    chunk["endothelial_score"] = s.A1 if hasattr(s, "A1") else np.asarray(s).ravel()

    for module, idx in module_indices.items():
        m = x[:, idx].mean(axis=1)
        chunk[f"module_{module}_mean"] = m.A1 if hasattr(m, "A1") else np.asarray(m).ravel()

    rows.append(chunk)

spot_scores = pd.concat(rows, ignore_index=True)
nonzero = spot_scores.loc[spot_scores["endothelial_score"] > 0, "endothelial_score"]
if nonzero.empty:
    raise ValueError("所有 endothelial_score 都为 0。")

cutoff = nonzero.quantile(quantile_threshold)
spot_scores["endothelial_high"] = spot_scores["endothelial_score"] >= cutoff

module_cols = [c for c in spot_scores.columns if c.startswith("module_") and c.endswith("_mean")]

sample_rows = []
enrich_rows = []
corr_rows = []

for (patient, sample, sample_type, grade), sub in spot_scores.groupby([patient_col, sample_col, "sample_type", "grade"], dropna=False):
    high = sub[sub["endothelial_high"]]
    other = sub[~sub["endothelial_high"]]

    sample_row = {
        "patient": patient,
        "sample": sample,
        "sample_type": sample_type,
        "grade": grade,
        "total_spot_n": len(sub),
        "endothelial_high_spot_n": len(high),
        "endothelial_high_fraction": len(high) / len(sub),
        "endothelial_score_mean": sub["endothelial_score"].mean(),
        "endothelial_high_score_mean": high["endothelial_score"].mean(),
    }

    for c in module_cols:
        module = c.replace("module_", "").replace("_mean", "")
        sample_row[c] = high[c].mean()

        high_mean = high[c].mean()
        other_mean = other[c].mean()
        enrich_rows.append({
            "patient": patient,
            "sample": sample,
            "sample_type": sample_type,
            "grade": grade,
            "module": module,
            "total_spot_n": len(sub),
            "endothelial_high_spot_n": len(high),
            "other_spot_n": len(other),
            "endothelial_high_mean": high_mean,
            "other_mean": other_mean,
            "difference_high_minus_other": high_mean - other_mean,
            "ratio_high_over_other": high_mean / other_mean if other_mean != 0 else np.nan,
        })

        if sub["endothelial_score"].nunique() > 1 and sub[c].nunique() > 1:
            rho, p = spearmanr(sub["endothelial_score"], sub[c], nan_policy="omit")
        else:
            rho, p = np.nan, np.nan
        corr_rows.append({
            "patient": patient,
            "sample": sample,
            "sample_type": sample_type,
            "grade": grade,
            "module": module,
            "spearman_rho_endothelial_vs_module": rho,
            "spearman_p_spot_level_descriptive_only": p,
        })

    sample_rows.append(sample_row)

sample_summary = pd.DataFrame(sample_rows)
enrichment = pd.DataFrame(enrich_rows)
correlation = pd.DataFrame(corr_rows)

sample_path = out_dir / "expanded_nonzero_q75_endothelial_sample_summary.csv"
enrich_path = out_dir / "expanded_endothelial_high_vs_other_module_enrichment.csv"
corr_path = out_dir / "expanded_spatial_correlation_by_sample.csv"
sample_summary.to_csv(sample_path, index=False)
enrichment.to_csv(enrich_path, index=False)
correlation.to_csv(corr_path, index=False)

comparison_rows = []
for module, sub in enrichment.groupby("module"):
    mild = sub.loc[sub["grade"] == "Mild", "difference_high_minus_other"].dropna()
    severe = sub.loc[sub["grade"] == "Severe", "difference_high_minus_other"].dropna()
    if len(mild) > 0 and len(severe) > 0:
        stat, pval = mannwhitneyu(mild, severe, alternative="two-sided")
    else:
        stat, pval = np.nan, np.nan
    comparison_rows.append({
        "module": module,
        "mild_n": len(mild),
        "severe_n": len(severe),
        "mild_mean_enrichment": mild.mean(),
        "severe_mean_enrichment": severe.mean(),
        "mean_diff_severe_minus_mild": severe.mean() - mild.mean(),
        "mild_median_enrichment": mild.median(),
        "severe_median_enrichment": severe.median(),
        "mannwhitney_u": stat,
        "p_value": pval,
    })

comparison = pd.DataFrame(comparison_rows).sort_values("p_value", na_position="last")
comparison_path = out_dir / "expanded_enrichment_grade_comparison.csv"
comparison.to_csv(comparison_path, index=False)

heat = enrichment.pivot_table(index="module", columns="sample", values="difference_high_minus_other", aggfunc="mean")
sample_grade = sample_summary.set_index("sample")["grade"].to_dict()
ordered_samples = sample_summary.sort_values(["grade", "sample_type", "sample"])["sample"].tolist()
heat = heat[ordered_samples]

plt.figure(figsize=(10, max(5, 0.35 * len(heat))))
sns.heatmap(heat, cmap="vlag", center=0, linewidths=0.3, linecolor="white", cbar_kws={"label": "Endothelial-high minus other"})
plt.title("Expanded module enrichment in endothelial-marker-high spots")
plt.xlabel("Sample")
plt.ylabel("Module")
plt.tight_layout()
heat_png = out_dir / "expanded_module_enrichment_heatmap.png"
heat_pdf = out_dir / "expanded_module_enrichment_heatmap.pdf"
plt.savefig(heat_png, dpi=300, bbox_inches="tight")
plt.savefig(heat_pdf, bbox_inches="tight")
plt.close()

plot = comparison.copy().sort_values("mild_mean_enrichment", ascending=False)
plt.figure(figsize=(9, 6))
y = np.arange(len(plot))
plt.scatter(plot["mild_mean_enrichment"], y, label="Mild", color="#2E86AB")
plt.scatter(plot["severe_mean_enrichment"], y, label="Severe", color="#D1495B")
for i, r in plot.reset_index(drop=True).iterrows():
    plt.plot([r["mild_mean_enrichment"], r["severe_mean_enrichment"]], [i, i], color="#BBBBBB", linewidth=0.8)
plt.yticks(y, plot["module"])
plt.axvline(0, color="black", linestyle="--", linewidth=0.8)
plt.xlabel("Mean within-sample enrichment: endothelial-high minus other")
plt.ylabel("Module")
plt.title("Expanded endothelial-associated module enrichment by grade")
plt.legend(frameon=False)
plt.tight_layout()
comp_png = out_dir / "expanded_enrichment_grade_dotplot.png"
comp_pdf = out_dir / "expanded_enrichment_grade_dotplot.pdf"
plt.savefig(comp_png, dpi=300, bbox_inches="tight")
plt.savefig(comp_pdf, bbox_inches="tight")
plt.close()

print("cutoff", cutoff)
print(qc_path)
print(sample_path)
print(enrich_path)
print(corr_path)
print(comparison_path)
print(heat_png)
print(comp_png)
print("Top grade comparison rows:")
print(comparison.head(10).to_string(index=False))
print("完成 expanded module enrichment analysis")

