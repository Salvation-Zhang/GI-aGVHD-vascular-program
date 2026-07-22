# GI-aGVHD vascular inflammatory program

Reproducibility package for a secondary analysis of public gastrointestinal acute graft-versus-host disease (GI-aGVHD) spatial and bulk transcriptomic datasets. The package contains locked gene modules, analysis scripts, and non-identifying derived summary tables. Raw or controlled source data are not redistributed.

## Contents

- `scripts/`: spatial preprocessing, bulk validation, meta-analysis, permutation analyses, and robustness audits.
- `modules/locked_module_definitions.csv`: locked module-to-gene mapping used by the analyses.
- `data/derived_summary_tables/`: selected patient-level or cohort-level results.
- `data/dataset_manifest.csv`: source accessions and expected local inputs.
- `docs/`: workflow, multiplicity, and software documentation.

## Environment

The confirmed execution environment was Python 3.12.13 with NumPy 2.5.1, pandas 3.0.1, SciPy 1.18.0, h5py 3.16.0, and Matplotlib 3.11.1. The lock files also include `anndata` and `seaborn`, which are required by specific scripts but were not revalidated in the final local environment. See `docs/software_versions.md`.

```bash
conda env create -f environment.yml
conda activate gi-agvhd-vascular
```

Alternatively, create a Python 3.12 virtual environment and run `pip install -r requirements.txt`.

## Data setup

Download source data from the repositories listed in `data/dataset_manifest.csv`. By default, scripts resolve paths relative to the repository root. For an external analysis staging directory, set:

```powershell
$env:GVHD_ANALYSIS_ROOT = "D:\path\to\analysis_staging"
```

The staging directory must reproduce the relative input paths documented in the manifest. Locked modules are always read from this repository.

## Reproduction order

1. Generate spatial module scores with `build_expanded_spatial_spot_scores_for_composite.py` and `make_expanded_spot_scores_for_mechanism_path.py`.
2. Run spatial enrichment and overlap analyses.
3. Run bulk cohort validation and cross-cohort synthesis.
4. Run `run_robustness_audit.py` and `run_additional_robustness.py`.

Detailed inputs and outputs are listed in `docs/analysis_workflow.md`. Analyses using individual spots are descriptive or intermediate; confirmatory inference is aggregated at the patient level as specified in the manuscript.

## Data governance

This release excludes raw H5AD files, raw expression matrices, DCC files, clinical records, credentials, and direct identifiers. Users must comply with the terms of the original data repositories.

## Citation and license

See `CITATION.cff`. Replace the placeholder author metadata before creating the public GitHub/Zenodo release. Code is released under the MIT License; source datasets remain governed by their original terms.
