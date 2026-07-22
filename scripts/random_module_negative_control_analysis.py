from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, percentileofscore
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = BASE / "random_module_negative_control"
OUT.mkdir(parents=True, exist_ok=True)

EVIDENCE = BASE / "multicohort_evidence_rank_fdr_corrected.csv"
MODULES = Path(__file__).resolve().parents[1] / "modules" / "locked_module_definitions.csv"
N_PERM = 10000
SEED = 20260720

PRIMARY_AXIS = [
    "Coagulation_thrombosis",
    "Endothelial_activation",
    "Complement",
    "Endothelial_identity",
    "IFN_II_response",
    "IFN_I_response",
    "Leukocyte_adhesion_trafficking",
    "ECM_fibrosis",
]

CORE_TIER1 = [
    "Coagulation_thrombosis",
    "Endothelial_activation",
    "Complement",
    "Endothelial_identity",
]

NEGATIVE_CONTROL_HINTS = [
    "Hypoxia",
    "Apoptosis",
    "Oxidative_stress",
    "Angiogenesis",
    "MHC_I_antigen_presentation",
    "MHC_II_antigen_presentation",
]


def score_column(df):
    for c in ["evidence_score_0_to_6", "evidence_score", "score"]:
        if c in df.columns:
            return c
    raise KeyError("No evidence score column found")


def p_column(df):
    for c in ["bulk_meta_fdr", "meta_fdr", "bulk_meta_p", "meta_p"]:
        if c in df.columns:
            return c
    raise KeyError("No meta p/FDR column found")


def signed_strength(df, pcol):
    p = pd.to_numeric(df[pcol], errors="coerce").clip(lower=1e-300)
    z = -np.log10(p)
    direction_cols = [c for c in ["mean_spearman_rho", "spatial_mean_endo_high_enrichment", "GSE134662_effect", "GSE215068_effect"] if c in df.columns]
    if direction_cols:
        sign = np.sign(df[direction_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1))
        sign = sign.replace(0, np.nan).fillna(1)
        return z * sign
    return z


def summarize_set(df, modules, score_col, pcol):
    sub = df[df["module"].isin(modules)].copy()
    return {
        "module_set": ";".join(modules),
        "module_n": len(sub),
        "mean_evidence_score": sub[score_col].mean(),
        "median_evidence_score": sub[score_col].median(),
        "mean_neglog10_meta_fdr_or_p": (-np.log10(pd.to_numeric(sub[pcol], errors="coerce").clip(lower=1e-300))).mean(),
        "median_neglog10_meta_fdr_or_p": (-np.log10(pd.to_numeric(sub[pcol], errors="coerce").clip(lower=1e-300))).median(),
        "direction_consistent_all_layers_n": int(sub.get("direction_consistent_all_layers", pd.Series(False, index=sub.index)).fillna(False).sum()),
        "tier1_or_tier2_n": int(sub.get("evidence_tier", pd.Series("", index=sub.index)).astype(str).str.contains("Tier 1|Tier 2", regex=True).sum()),
    }


def main():
    if not EVIDENCE.exists():
        raise FileNotFoundError(EVIDENCE)

    ev = pd.read_csv(EVIDENCE)
    if "module" not in ev.columns:
        raise KeyError("Evidence file must contain module column")

    sc = score_column(ev)
    pc = p_column(ev)
    ev["signed_strength"] = signed_strength(ev, pc)
    ev["neglog10_meta_fdr_or_p"] = -np.log10(pd.to_numeric(ev[pc], errors="coerce").clip(lower=1e-300))

    available_modules = ev["module"].dropna().astype(str).tolist()
    primary = [m for m in PRIMARY_AXIS if m in available_modules]
    tier1 = [m for m in CORE_TIER1 if m in available_modules]
    neg = [m for m in NEGATIVE_CONTROL_HINTS if m in available_modules]

    if len(primary) < 4:
        raise RuntimeError(f"Too few primary modules found: {primary}")

    rng = np.random.default_rng(SEED)
    pool = np.array(available_modules)

    observed_rows = []
    for name, mods in [("primary_vascular_axis", primary), ("core_tier1_axis", tier1), ("predefined_negative_control_modules", neg)]:
        row = summarize_set(ev, mods, sc, pc)
        row["set_name"] = name
        observed_rows.append(row)
    observed = pd.DataFrame(observed_rows)

    perm_rows = []
    for set_name, k in [("primary_vascular_axis", len(primary)), ("core_tier1_axis", len(tier1))]:
        for i in range(N_PERM):
            mods = rng.choice(pool, size=k, replace=False).tolist()
            row = summarize_set(ev, mods, sc, pc)
            row["set_name"] = set_name
            row["perm_id"] = i + 1
            perm_rows.append(row)
    perm = pd.DataFrame(perm_rows)

    empirical = []
    for set_name, mods in [("primary_vascular_axis", primary), ("core_tier1_axis", tier1)]:
        obs = observed.loc[observed["set_name"] == set_name].iloc[0]
        null = perm[perm["set_name"] == set_name]
        for metric in ["mean_evidence_score", "mean_neglog10_meta_fdr_or_p", "tier1_or_tier2_n", "direction_consistent_all_layers_n"]:
            obs_val = obs[metric]
            null_vals = null[metric].dropna().values
            p_emp = (np.sum(null_vals >= obs_val) + 1) / (len(null_vals) + 1)
            pct = percentileofscore(null_vals, obs_val, kind="weak")
            empirical.append({
                "set_name": set_name,
                "metric": metric,
                "observed": obs_val,
                "null_mean": np.mean(null_vals),
                "null_median": np.median(null_vals),
                "empirical_p_greater_equal": p_emp,
                "observed_percentile_vs_random": pct,
                "module_set": ";".join(mods),
            })
    empirical = pd.DataFrame(empirical)

    observed_path = OUT / "observed_module_set_scores.csv"
    perm_path = OUT / "random_module_set_permutation_null.csv"
    emp_path = OUT / "random_module_negative_control_empirical_pvalues.csv"
    module_rank_path = OUT / "module_evidence_with_negative_control_annotation.csv"

    ev["primary_vascular_axis"] = ev["module"].isin(primary)
    ev["core_tier1_axis"] = ev["module"].isin(tier1)
    ev["negative_control_hint"] = ev["module"].isin(neg)

    observed.to_csv(observed_path, index=False)
    perm.to_csv(perm_path, index=False)
    empirical.to_csv(emp_path, index=False)
    ev.to_csv(module_rank_path, index=False)

    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for ax, set_name, title in [
        (axes[0], "primary_vascular_axis", "Primary vascular axis"),
        (axes[1], "core_tier1_axis", "Core Tier 1 axis"),
    ]:
        null = perm[perm["set_name"] == set_name]
        obs_val = observed.loc[observed["set_name"] == set_name, "mean_neglog10_meta_fdr_or_p"].iloc[0]
        sns.histplot(null["mean_neglog10_meta_fdr_or_p"], bins=40, ax=ax, color="#8A8F98")
        ax.axvline(obs_val, color="#C43B3B", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Mean -log10(meta FDR/P) across random module sets")
        ax.set_ylabel("Permutation count")

    plt.tight_layout()
    fig_png = OUT / "random_module_negative_control_permutation.png"
    fig_pdf = OUT / "random_module_negative_control_permutation.pdf"
    plt.savefig(fig_png, dpi=300, bbox_inches="tight")
    plt.savefig(fig_pdf, bbox_inches="tight")
    plt.close()

    md = OUT / "random_module_negative_control_manuscript_text.md"
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Random Module Negative-Control Analysis\n\n")
        f.write("## Purpose\n\n")
        f.write("This analysis compares the predefined vascular injury module set against randomly selected module sets of the same size from the expanded module universe. It tests whether the observed multi-cohort evidence is stronger than expected from arbitrary module selection.\n\n")
        f.write("## Empirical Results\n\n")
        f.write(empirical.to_markdown(index=False))
        f.write("\n\n")
        f.write("## Conservative Interpretation\n\n")
        f.write("If the predefined vascular module sets rank in the extreme upper tail of random module-set evidence, this supports specificity of the vascular injury axis relative to arbitrary module selection. This is a negative-control sensitivity analysis and does not replace independent experimental validation.\n")

    print("Wrote:")
    print(observed_path)
    print(perm_path)
    print(emp_path)
    print(module_rank_path)
    print(fig_png)
    print(fig_pdf)
    print(md)
    print("\nObserved module set scores:")
    print(observed.to_string(index=False))
    print("\nEmpirical p-values:")
    print(empirical.to_string(index=False))

if __name__ == "__main__":
    main()

