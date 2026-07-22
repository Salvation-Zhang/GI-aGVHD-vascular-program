from pathlib import Path
import os
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp

BASE = Path(os.environ.get("GVHD_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
H5AD = BASE / "downloaded_project_data" / "GSE307215" / "GSE307215_adata_integrate.h5ad"
MODULES_CSV = Path(__file__).resolve().parents[1] / "modules" / "locked_module_definitions.csv"
OUT = BASE / "expanded_spot_scores_for_mechanism_path.csv"

NEEDED = [
    "Endothelial_identity",
    "Endothelial_activation",
    "IFN_II_response",
    "IFN_I_response",
    "TNF_NFKB",
    "Coagulation_thrombosis",
    "Complement",
    "Leukocyte_adhesion_trafficking",
    "ECM_fibrosis",
]

CHUNK = 5000

mods = pd.read_csv(MODULES_CSV)
mods.columns = [c.strip() for c in mods.columns]

module_col = "module" if "module" in mods.columns else mods.columns[0]
gene_col = "gene" if "gene" in mods.columns else mods.columns[1]

module_genes = {}
for m in NEEDED:
    genes = mods.loc[mods[module_col].astype(str) == m, gene_col].astype(str).str.upper().tolist()
    module_genes[m] = genes

print("读取 h5ad...")
x = ad.read_h5ad(H5AD, backed="r")
var_upper = pd.Index([str(v).upper() for v in x.var_names])
gene_to_idx = {}
for i, g in enumerate(var_upper):
    gene_to_idx.setdefault(g, i)

module_idx = {}
qc = []
for m, genes in module_genes.items():
    idx = [gene_to_idx[g] for g in genes if g in gene_to_idx]
    missing = [g for g in genes if g not in gene_to_idx]
    module_idx[m] = idx
    qc.append({"module": m, "input_gene_n": len(genes), "matched_gene_n": len(idx), "missing_gene_n": len(missing), "missing_genes": ";".join(missing)})

qc_df = pd.DataFrame(qc)
qc_df.to_csv(BASE / "expanded_mechanism_spot_score_gene_match_qc.csv", index=False)
print("Gene match QC:")
print(qc_df.to_string(index=False))

obs_cols = [c for c in ["patient", "sample", "sample_type", "grade", "pxl_row_in_fullres", "pxl_col_in_fullres"] if c in x.obs.columns]
obs = x.obs[obs_cols].copy().reset_index(drop=True)

score_blocks = []
n = x.n_obs
for start in range(0, n, CHUNK):
    end = min(start + CHUNK, n)
    print(f"计算 expanded spot scores {start}:{end} / {n}")
    block = pd.DataFrame(index=range(start, end))
    for m, idx in module_idx.items():
        if not idx:
            block[m + "_score"] = np.nan
            continue
        mat = x.X[start:end, idx]
        if sp.issparse(mat):
            vals = np.asarray(mat.mean(axis=1)).ravel()
        else:
            vals = np.asarray(mat).mean(axis=1)
        block[m + "_score"] = vals
    score_blocks.append(block.reset_index(drop=True))

scores = pd.concat(score_blocks, ignore_index=True)
out = pd.concat([obs, scores], axis=1)
out.to_csv(OUT, index=False)

print("完成:", OUT)
print("shape:", out.shape)
print("columns:", out.columns.tolist())

