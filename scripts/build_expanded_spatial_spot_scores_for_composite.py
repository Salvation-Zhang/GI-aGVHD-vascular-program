
from pathlib import Path
import os
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

h5ad_path = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve() / "downloaded_project_data" / "GSE307215" / "GSE307215_adata_integrate.h5ad"
modules_path = Path(__file__).resolve().parents[1] / "modules" / "locked_module_definitions.csv"
out_dir = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
out_path = out_dir / "expanded_spatial_spot_scores_for_composite.csv"

chunk_size = 5000
nonzero_quantile = 0.75
patient_col = "patient"
sample_col = "sample"

endothelial_markers = [
    "PECAM1", "VWF", "KDR", "ENG", "ESAM", "CDH5", "CLDN5",
    "RAMP2", "EMCN", "ACKR1", "SELE", "ICAM1", "VCAM1"
]

print("读取 h5ad...")
adata = ad.read_h5ad(h5ad_path, backed="r")
obs_cols = [patient_col, sample_col, "sample_type", "grade"]
for c in ["pxl_row_in_fullres", "pxl_col_in_fullres", "array_row", "array_col"]:
    if c in adata.obs.columns:
        obs_cols.append(c)
obs = adata.obs[obs_cols].copy()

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

endo_idx = [gene_to_col[g] for g in endothelial_markers if g in gene_to_col]
if not endo_idx:
    raise ValueError("没有 endothelial marker 匹配到 var_names。")

print("模块匹配 QC:")
print(pd.DataFrame(qc_rows)[["module", "input_gene_n", "matched_gene_n", "missing_gene_n"]].to_string(index=False))

rows = []
for start in range(0, adata.n_obs, chunk_size):
    end = min(start + chunk_size, adata.n_obs)
    print(f"计算 expanded spot scores {start}:{end} / {adata.n_obs}")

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
        chunk[f"{module}_score"] = m.A1 if hasattr(m, "A1") else np.asarray(m).ravel()

    rows.append(chunk)

scores = pd.concat(rows, ignore_index=True)
nonzero = scores.loc[scores["endothelial_score"] > 0, "endothelial_score"]
cutoff = nonzero.quantile(nonzero_quantile)
scores["endothelial_high"] = scores["endothelial_score"] >= cutoff
scores["endothelial_nonzero_q75_cutoff"] = cutoff

scores.to_csv(out_path, index=False)
pd.DataFrame(qc_rows).to_csv(out_dir / "expanded_spatial_spot_score_gene_match_qc.csv", index=False)

print("cutoff", cutoff)
print(out_path)
print("完成 expanded spatial spot scores")

