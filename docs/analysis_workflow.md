# Analysis workflow

## Path convention

Scripts derive the repository root from `Path(__file__).resolve().parents[1]`. Input and intermediate analysis paths default to that root and can be redirected with `GVHD_ANALYSIS_ROOT`. Locked module definitions remain repository-local.

## Main stages

| Stage | Script | Principal input | Principal output |
|---|---|---|---|
| Spatial scoring | `build_expanded_spatial_spot_scores_for_composite.py` | GSE307215 H5AD, locked modules | spot-level module score table |
| Mechanism scoring | `make_expanded_spot_scores_for_mechanism_path.py` | GSE307215 H5AD, locked modules | mechanism-path score table |
| Spatial enrichment | `run_expanded_module_enrichment.py` | H5AD, locked modules | sample-level enrichment summaries |
| Spatial overlap | `run_spatial_composite_overlap_permutation.py` | spot score table | overlap/permutation summaries |
| Residual associations | `path_consistency_partial_correlation_analysis.py` | mechanism score table | sample-level partial correlations |
| Bulk sensitivity | `bulk_celltype_adjusted_validation.py` | bulk score tables | marker-abundance-adjusted models |
| Cross-cohort synthesis | `run_cross_cohort_meta_analysis_and_auc.py` | bulk and spatial summaries | meta-analysis and AUROC summaries |
| Random-set control | `random_module_negative_control_analysis.py` | evidence table, locked modules | empirical null comparisons |
| Statistical audit | `run_robustness_audit.py` | spatial intermediates and H5AD | patient-level exact, LOPO, overlap, bootstrap results |
| Additional sensitivity | `run_additional_robustness.py` | spatial and bulk intermediates | leave-one-module-out, threshold, and composition sensitivities |

## Inferential hierarchy

The primary spatial cohort contains five patients and eight patient-sample units. Spot-level calculations are used to construct sample summaries. Confirmatory directional tests aggregate to the patient level. Leave-one-patient-out results are stability analyses and should not be represented as an independent replication.

## Interpretation limits

Random module-set analyses test whether the locked set performs unusually relative to its null construction; they do not establish biological specificity. Marker-abundance adjustment is an independent rank-based marker sensitivity analysis and must not be described as official MCP-counter. The GeoMx sampling table establishes validation feasibility only.
