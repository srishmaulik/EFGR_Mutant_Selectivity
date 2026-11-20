# H3 Decisions Skeleton

Evidence filled in by scripts; decisions remain TODO for Srish.

## Base Dataset

- Evidence: active dataset path is `modeling_prep_mtl_20261108_204359 2/measurements_genotype_named.csv`.
- Evidence: the active and reference measurement CSV sha256 hashes matched when reports were generated.
- Evidence: eligible row count and endpoint breakdown are in `outputs/coverage_report.txt`.
- Decision: Use modeling_prep_mtl_20261108_204359 2/measurements_genotype_named.csv filtered strictly to endpoint == "IC50", genotype_label != "AMBIGUOUS_PANEL", and quarantine_hit == False, holdout_doc_overlap == False, holdout_compound_overlap == False. Exact sides require primary_status == "eligible" (9,883 rows across 326 documents and 4,618 compounds); censored sides (> or <) are drawn exclusively from primary_status == "censored" under the same exclusion flags. On each (compound, genotype, document) side, exact measurements take precedence over censored rows (collapsed via median); if only censored rows exist, use the tightest bound (largest nM for >, smallest nM for <); mixed > and < without an exact row are marked CONFLICT and skipped (delta = NaN).

## Split Rule

- Evidence: split file is `h1_real_data/split_assignments.csv`.
- Evidence: split row/document counts and missing-document checks are in `outputs/coverage_report.txt` and `outputs/split_join_report.txt`.
- Decision: Keep h1_real_data/split_assignments.csv frozen as the single document-grouped train/val/test split (no re-splitting). Exclude the 2 documents missing from split_assignments.csv (CHEMBL3286125 and CHEMBL3739296), as they contain only SKIP pairs. Because 20% of test compounds (119/588) also appear in training documents, report all test metrics both on the full test set and on an unseen-compound subset.

## Primary Mapping And Sensitivity Check

- Evidence: primary rule-based map is `egfr_clean/genotype_to_class.csv`.
- Evidence: class-mapper sensitivity counts are in `outputs/mapping_sensitivity_summary.txt`.
- Decision: Use the shared rule-based mapping egfr_clean/genotype_to_class.csv as the primary structural classification (leaving blank-class genotypes excluded from class-level aggregations). Run a sensitivity check using the catalog-exact mapping (which alters 291 rows across 31 documents, primarily C797S+T790M and Ex19del) to verify that main conclusions do not depend on those mapping boundary choices.

## Minimum Paired Documents Per Class

- Evidence: exact and any-delta-kind paired document counts by class are in `outputs/coverage_report.txt` and `outputs/split_join_report.txt`.
- Decision: Require at least 5 paired test documents per class to make standalone class-level evaluation claims. Consequently, PACC (16 exact pairs across 2 documents, both in train, 0 in val/test) is treated as a thin class that contributes training data only and is excluded from test evaluation claims. Because test document counts for Classical (7 docs) and T790M-like-3R (8 docs) are small, report document counts alongside every metric, use document-level bootstrap confidence intervals, and consider grouped k-fold across all paired documents for final class-level estimates.
## Held-Out Genotypes

- Evidence: genotype-level row/compound/document coverage is in `outputs/coverage_report.txt`.
- Decision: Standard document-grouped splitting tests generalization to unseen papers, not unseen mutations (e.g., C797S+T790M appears in 5 train and 4 test documents). To evaluate zero-shot generalization to a held-out genotype, explicitly strip all training rows for that target genotype before training rather than relying on the document split.

## Primary Metric

- Evidence: delta-kind counts and censored-bound share are in `outputs/delta_pic50_summary.txt`.
- Decision: Use MAE (with RMSE as secondary) on EXACT $\Delta\text{pIC}_{50}$ pairs (delta_pic50_pairs_v2.csv, $n = 1,656$), stratified by structural class and aggregated via document-level bootstrap, treating the leave-one-document-out inter-lab disagreement ($\text{MAE} \approx 0.45\text{–}0.50$) as an optimistic lower bound on achievable error due to duplicated reference values across papers. Retain the 523 usable bound pairs (LOWER_BOUND_ON_SELECTIVITY and UPPER_BOUND_ON_SELECTIVITY) for censored-loss training and directional evaluation, and strictly exclude all 163 SKIP rows (delta = NaN).
