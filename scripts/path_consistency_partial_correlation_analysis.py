from pathlib import Path
import os
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, ttest_1samp
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = BASE / "mechanism_path_consistency"
OUT.mkdir(parents=True, exist_ok=True)

SPOT = BASE / "expanded_spot_scores_for_mechanism_path.csv"
CORR = BASE / "expanded_spatial_correlation_by_sample.csv"
ENRICH = BASE / "expanded_endothelial_high_vs_other_module_enrichment.csv"

PATH_EDGES = [
    ("IFN_II_response", "Endothelial_activation", "IFN-II -> endothelial activation"),
    ("IFN_I_response", "Endothelial_activation", "IFN-I -> endothelial activation"),
    ("TNF_NFKB", "Endothelial_activation", "TNF/NFKB -> endothelial activation"),
    ("Endothelial_activation", "Coagulation_thrombosis", "endothelial activation -> coagulation"),
    ("Endothelial_activation", "Complement", "endothelial activation -> complement"),
    ("Endothelial_activation", "Leukocyte_adhesion_trafficking", "endothelial activation -> leukocyte adhesion"),
    ("Endothelial_activation", "ECM_fibrosis", "endothelial activation -> ECM/fibrosis"),
    ("IFN_II_response", "Coagulation_thrombosis", "IFN-II -> coagulation"),
    ("IFN_II_response", "Complement", "IFN-II -> complement"),
    ("Leukocyte_adhesion_trafficking", "Coagulation_thrombosis", "leukocyte adhesion -> coagulation"),
]

CONTROL = "Endothelial_identity"
CORE_MODULES = sorted(set([x for a,b,_ in PATH_EDGES for x in [a,b]] + [CONTROL]))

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

def partial_spearman(x, y, z):
    tmp = pd.DataFrame({"x": x, "y": y, "z": z}).dropna()
    if len(tmp) < 4:
        return np.nan, np.nan, len(tmp)
    rx = tmp["x"].rank()
    ry = tmp["y"].rank()
    rz = tmp["z"].rank()
    zx = np.polyfit(rz, rx, 1)
    zy = np.polyfit(rz, ry, 1)
    x_res = rx - (zx[0] * rz + zx[1])
    y_res = ry - (zy[0] * rz + zy[1])
    r, p = pearsonr(x_res, y_res)
    return r, p, len(tmp)

def module_col(df, module):
    candidates = [
        f"{module}_score",
        f"module_{module}_score",
        f"{module}",
        f"module_{module}",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    matches = [c for c in df.columns if c.lower() == f"{module.lower()}_score"]
    if matches:
        return matches[0]
    raise KeyError(f"Cannot find score column for module {module}. Available columns include: {list(df.columns)[:30]}")

def main():
    if not SPOT.exists():
        raise FileNotFoundError(SPOT)
    spot = pd.read_csv(SPOT)

    sample_col = "sample" if "sample" in spot.columns else None
    if sample_col is None:
        raise KeyError("spatial_spot_scores_for_maps.csv must contain sample column")

    colmap = {m: module_col(spot, m) for m in CORE_MODULES}
    rows = []

    for sample, sub in spot.groupby(sample_col):
        for src, dst, label in PATH_EDGES:
            x = sub[colmap[src]]
            y = sub[colmap[dst]]
            z = sub[colmap[CONTROL]]
            rho, p = spearmanr(x, y, nan_policy="omit")
            prho, pp, n = partial_spearman(x, y, z)
            rows.append({
                "sample": sample,
                "path_edge": label,
                "source_module": src,
                "target_module": dst,
                "control_module": CONTROL,
                "spot_n": n,
                "spearman_rho": rho,
                "spearman_p": p,
                "partial_spearman_rho_control_endothelial_identity": prho,
                "partial_spearman_p": pp,
            })

    edge = pd.DataFrame(rows)
    edge["spearman_fdr_within_all_edges"] = bh_fdr(edge["spearman_p"])
    edge["partial_spearman_fdr_within_all_edges"] = bh_fdr(edge["partial_spearman_p"])

    edge_path = OUT / "spatial_mechanism_path_edges_by_sample.csv"
    edge.to_csv(edge_path, index=False)

    summary_rows = []
    for label, sub in edge.groupby("path_edge"):
        vals = sub["partial_spearman_rho_control_endothelial_identity"].dropna()
        raw = sub["spearman_rho"].dropna()
        t_p = ttest_1samp(vals, 0, alternative="greater").pvalue if len(vals) >= 2 else np.nan
        raw_t_p = ttest_1samp(raw, 0, alternative="greater").pvalue if len(raw) >= 2 else np.nan
        summary_rows.append({
            "path_edge": label,
            "sample_n": len(vals),
            "mean_spearman_rho": raw.mean(),
            "median_spearman_rho": raw.median(),
            "one_sample_p_spearman_gt0": raw_t_p,
            "mean_partial_rho_control_endothelial_identity": vals.mean(),
            "median_partial_rho_control_endothelial_identity": vals.median(),
            "one_sample_p_partial_gt0": t_p,
            "positive_partial_rho_sample_n": int((vals > 0).sum()),
        })
    summary = pd.DataFrame(summary_rows)
    summary["partial_path_fdr"] = bh_fdr(summary["one_sample_p_partial_gt0"])
    summary["spearman_path_fdr"] = bh_fdr(summary["one_sample_p_spearman_gt0"])
    summary = summary.sort_values(["mean_partial_rho_control_endothelial_identity", "partial_path_fdr"], ascending=[False, True])

    summary_path = OUT / "spatial_mechanism_path_consistency_summary.csv"
    summary.to_csv(summary_path, index=False)

    sns.set_theme(style="whitegrid", font_scale=0.9)
    plt.figure(figsize=(10, 6))
    plot_df = summary.copy()
    plot_df["edge_short"] = plot_df["path_edge"].str.replace("endothelial activation", "endo act", regex=False)
    sns.barplot(data=plot_df, y="edge_short", x="mean_partial_rho_control_endothelial_identity", color="#3B7EA1")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Mean partial Spearman rho after controlling endothelial identity")
    plt.ylabel("")
    plt.title("Path-consistent spatial module coupling independent of endothelial identity")
    plt.tight_layout()
    fig_path = OUT / "spatial_mechanism_path_partial_correlation.png"
    pdf_path = OUT / "spatial_mechanism_path_partial_correlation.pdf"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    md = OUT / "mechanism_path_consistency_manuscript_text.md"
    top = summary.head(10)
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Mechanism Path Consistency Analysis\n\n")
        f.write("## Purpose\n\n")
        f.write("This analysis tests whether inflammatory, endothelial activation, coagulation/complement, leukocyte adhesion, and ECM programs show path-consistent spatial coupling beyond endothelial identity alone.\n\n")
        f.write("## Top Path Edges\n\n")
        f.write(top.to_markdown(index=False))
        f.write("\n\n")
        f.write("## Conservative Interpretation\n\n")
        f.write("Positive partial correlations after controlling endothelial identity support the interpretation that vascular injury module coupling is not solely explained by endothelial marker abundance. These analyses are association-based and should be described as path-consistent rather than causal.\n")

    print("Wrote:")
    print(edge_path)
    print(summary_path)
    print(fig_path)
    print(pdf_path)
    print(md)
    print("\nTop path-consistent edges:")
    print(summary.head(12).to_string(index=False))

if __name__ == "__main__":
    main()


