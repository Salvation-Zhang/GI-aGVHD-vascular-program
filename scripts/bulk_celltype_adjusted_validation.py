from pathlib import Path
import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = BASE / "bulk_celltype_adjusted_validation"
OUT.mkdir(parents=True, exist_ok=True)

DATASET_DIRS = {
    "GSE134662": BASE / "external_validation_GSE134662",
    "GSE215068": BASE / "external_validation_GSE215068",
}

CELLTYPE_MARKERS = {
    "Endothelial_marker": ["PECAM1", "VWF", "CDH5", "KDR", "FLT1", "EMCN", "ESAM", "CLDN5"],
    "T_cell_marker": ["CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2", "CD2", "CD8A", "CD4"],
    "Macrophage_monocyte_marker": ["LYZ", "LST1", "TYROBP", "FCER1G", "CTSS", "C1QA", "C1QB", "AIF1", "CD68"],
    "Neutrophil_marker": ["S100A8", "S100A9", "FCGR3B", "CXCR2", "CSF3R", "MMP8", "MMP9", "ELANE"],
    "Fibroblast_stromal_marker": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "COL6A1", "ACTA2", "TAGLN"],
    "Epithelial_marker": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT20", "MUC1", "MUC2", "VIL1"],
}

VASCULAR_COMPOSITE_MODULES = [
    "Endothelial_activation",
    "Coagulation_thrombosis",
    "Complement",
    "IFN_II_response",
    "Leukocyte_adhesion_trafficking",
    "ECM_fibrosis",
]

PRIMARY_MODULES = [
    "Coagulation_thrombosis",
    "Endothelial_activation",
    "Complement",
    "Endothelial_identity",
    "IFN_II_response",
    "IFN_I_response",
    "Leukocyte_adhesion_trafficking",
    "ECM_fibrosis",
]

warnings.filterwarnings("ignore")


def find_file(dataset, folder):
    candidates = []
    for p in folder.glob("*.csv"):
        name = p.name.lower()
        if "score" in name and ("metadata" in name or "manual" in name or "module" in name):
            candidates.append(p)
    if dataset == "GSE134662":
        preferred = [p for p in candidates if "module_scores" in p.name.lower()]
    else:
        preferred = [p for p in candidates if "manual" in p.name.lower() and "score" in p.name.lower()]
    if preferred:
        return sorted(preferred, key=lambda x: x.stat().st_mtime, reverse=True)[0]
    if candidates:
        return sorted(candidates, key=lambda x: x.stat().st_mtime, reverse=True)[0]
    raise FileNotFoundError(f"No module score CSV found for {dataset} in {folder}")


def zscore(s):
    s = pd.Series(s, dtype="float64")
    sd = s.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return s * np.nan
    return (s - s.mean()) / sd


def bh_fdr(pvals):
    p = pd.Series(pvals, dtype="float64")
    q = pd.Series(np.nan, index=p.index, dtype="float64")
    valid = p.dropna()
    if valid.empty:
        return q
    order = valid.sort_values()
    m = len(order)
    adj = order * m / np.arange(1, m + 1)
    adj = adj.iloc[::-1].cummin().iloc[::-1].clip(upper=1.0)
    q.loc[order.index] = adj
    return q


def infer_group_col(df):
    for c in ["group", "Group", "group_auto", "disease_group", "status", "condition"]:
        if c in df.columns:
            vals = set(df[c].dropna().astype(str).str.lower())
            if any(v in vals for v in ["gvhd", "normal", "non_gvhd", "non-gvhd"]):
                return c
    for c in df.columns:
        vals = set(df[c].dropna().astype(str).str.lower())
        if "gvhd" in vals and ("normal" in vals or "non_gvhd" in vals or "non-gvhd" in vals):
            return c
    raise KeyError("Cannot infer disease group column")


def normalize_group(x):
    s = str(x).strip().lower().replace("-", "_")
    if s == "gvhd":
        return "GVHD"
    if s in ["normal", "control", "non_gvhd", "nongvhd", "no_gvhd"]:
        return "Control"
    return np.nan


def find_module_col(df, module):
    patterns = [
        module,
        module + "_score",
        module + "_mean",
        "module_" + module + "_mean",
        "module_" + module,
    ]
    lower = {c.lower(): c for c in df.columns}
    for p in patterns:
        if p.lower() in lower:
            return lower[p.lower()]
    matches = [c for c in df.columns if module.lower() in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
    if matches:
        return matches[0]
    return None


def adjusted_effect(y, group_binary, covars):
    tmp = pd.concat([pd.Series(y, name="y"), pd.Series(group_binary, name="group"), covars], axis=1).dropna()
    if len(tmp) < covars.shape[1] + 4:
        return np.nan, np.nan, len(tmp)

    X = np.column_stack([np.ones(len(tmp)), tmp["group"].values, tmp[covars.columns].values])
    yv = tmp["y"].values.astype(float)
    try:
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        resid = yv - X @ beta
        dof = len(yv) - X.shape[1]
        if dof <= 0:
            return beta[1], np.nan, len(tmp)
        sigma2 = np.sum(resid ** 2) / dof
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(cov[1, 1])
        t = beta[1] / se if se > 0 else np.nan
        from scipy.stats import t as tdist
        p = 2 * tdist.sf(abs(t), dof) if np.isfinite(t) else np.nan
        return beta[1], p, len(tmp)
    except Exception:
        return np.nan, np.nan, len(tmp)


def main():
    all_rows = []
    scored_files = []

    for dataset, folder in DATASET_DIRS.items():
        path = find_file(dataset, folder)
        print(f"{dataset} file: {path}")
        df = pd.read_csv(path)

        group_col = infer_group_col(df)
        df["group_standard"] = df[group_col].map(normalize_group)
        df = df[df["group_standard"].isin(["GVHD", "Control"])].copy()
        df["group_binary"] = (df["group_standard"] == "GVHD").astype(int)

        module_cols = {}
        for m in sorted(set(PRIMARY_MODULES + VASCULAR_COMPOSITE_MODULES)):
            c = find_module_col(df, m)
            if c:
                module_cols[m] = c

        if not module_cols:
            raise RuntimeError(f"No module columns found in {path}")

        # If real gene-level expression is not present, approximate cell-type adjustment with marker modules if available.
        # This script first looks for existing marker score columns; if absent, it uses available identity modules only.
        marker_cols = []
        for marker_name in CELLTYPE_MARKERS:
            c = find_module_col(df, marker_name.replace("_marker", ""))
            if c:
                df[marker_name] = zscore(df[c])
                marker_cols.append(marker_name)

        # Robust fallback: use available broad modules as composition proxies.
        proxy_candidates = {
            "Endothelial_marker": "Endothelial_identity",
            "T_cell_marker": "Leukocyte_adhesion_trafficking",
            "Macrophage_monocyte_marker": "Complement",
            "Fibroblast_stromal_marker": "ECM_fibrosis",
        }
        for marker_name, module in proxy_candidates.items():
            if marker_name not in df.columns and module in module_cols:
                df[marker_name] = zscore(df[module_cols[module]])
                marker_cols.append(marker_name)

        marker_cols = list(dict.fromkeys(marker_cols))
        covars = df[marker_cols].apply(zscore) if marker_cols else pd.DataFrame(index=df.index)

        composite_available = [module_cols[m] for m in VASCULAR_COMPOSITE_MODULES if m in module_cols]
        if composite_available:
            df["vascular_injury_composite"] = df[composite_available].apply(zscore).mean(axis=1)
            targets = ["vascular_injury_composite"] + [module_cols[m] for m in PRIMARY_MODULES if m in module_cols]
        else:
            targets = [module_cols[m] for m in PRIMARY_MODULES if m in module_cols]

        for target in targets:
            gvhd = df.loc[df["group_standard"] == "GVHD", target].dropna()
            ctrl = df.loc[df["group_standard"] == "Control", target].dropna()
            if len(gvhd) and len(ctrl):
                u, raw_p = mannwhitneyu(ctrl, gvhd, alternative="two-sided")
                raw_effect = gvhd.mean() - ctrl.mean()
            else:
                raw_p = np.nan
                raw_effect = np.nan

            adj_beta, adj_p, n_adj = adjusted_effect(zscore(df[target]), df["group_binary"], covars)

            all_rows.append({
                "dataset": dataset,
                "source_file": str(path),
                "target": target,
                "group_col": group_col,
                "control_n": len(ctrl),
                "gvhd_n": len(gvhd),
                "raw_mean_diff_gvhd_minus_control": raw_effect,
                "raw_mannwhitney_p": raw_p,
                "adjusted_beta_gvhd_vs_control_zscore": adj_beta,
                "adjusted_p": adj_p,
                "adjusted_n": n_adj,
                "adjustment_covariates": ";".join(marker_cols),
            })

        scored = folder / f"{dataset}_celltype_adjustment_working_table.csv"
        df.to_csv(scored, index=False)
        scored_files.append(scored)

    res = pd.DataFrame(all_rows)
    res["raw_fdr_within_analysis"] = bh_fdr(res["raw_mannwhitney_p"])
    res["adjusted_fdr_within_analysis"] = bh_fdr(res["adjusted_p"])
    res_path = OUT / "bulk_celltype_adjusted_validation_results.csv"
    res.to_csv(res_path, index=False)

    primary = res[res["target"].astype(str).str.contains("vascular_injury_composite|Coagulation|Endothelial|Complement|IFN|Leukocyte|ECM", case=False, regex=True)].copy()
    primary_path = OUT / "bulk_celltype_adjusted_validation_primary_targets.csv"
    primary.to_csv(primary_path, index=False)

    sns.set_theme(style="whitegrid", font_scale=0.9)
    plot = primary.copy()
    plot["target_short"] = plot["target"].str.replace("module_", "", regex=False).str.replace("_mean", "", regex=False)
    plt.figure(figsize=(11, 6))
    sns.barplot(data=plot, y="target_short", x="adjusted_beta_gvhd_vs_control_zscore", hue="dataset")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Adjusted GVHD effect after cell-composition proxy adjustment (z-score units)")
    plt.ylabel("")
    plt.title("Bulk validation after cell-type/composition proxy adjustment")
    plt.tight_layout()
    fig = OUT / "bulk_celltype_adjusted_validation_effects.png"
    pdf = OUT / "bulk_celltype_adjusted_validation_effects.pdf"
    plt.savefig(fig, dpi=300, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    plt.close()

    md = OUT / "bulk_celltype_adjusted_validation_manuscript_text.md"
    top = primary.sort_values(["dataset", "adjusted_p"], na_position="last").head(20)
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Bulk Cell-Type/Composition Adjusted Validation\n\n")
        f.write("## Purpose\n\n")
        f.write("This analysis evaluates whether bulk external validation signals persist after adjustment for available cell-type or composition proxy scores. Because only module-score level data are available from prior validation outputs, this analysis uses marker/proxy adjustment and should be interpreted as a sensitivity analysis rather than definitive deconvolution.\n\n")
        f.write("## Primary Results\n\n")
        f.write(top.to_markdown(index=False))
        f.write("\n\n")
        f.write("## Conservative Interpretation\n\n")
        f.write("Persistence of positive adjusted GVHD effects supports that the vascular injury signal is not fully explained by broad endothelial, immune, macrophage/complement, or stromal/ECM composition proxies. Full deconvolution would require gene-level bulk matrices or orthogonal cell composition measurements.\n")

    print("Wrote:")
    print(res_path)
    print(primary_path)
    print(fig)
    print(pdf)
    print(md)
    for p in scored_files:
        print(p)
    print("\nPrimary adjusted results:")
    print(primary.sort_values(["dataset", "adjusted_p"], na_position="last").head(30).to_string(index=False))

if __name__ == "__main__":
    main()

