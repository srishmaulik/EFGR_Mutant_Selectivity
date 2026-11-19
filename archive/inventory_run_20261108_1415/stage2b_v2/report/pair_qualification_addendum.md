# Pair Qualification Addendum

Outputs were written to versioned directory `/Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage2b_v2` because a requested output path already existed.
No split was assigned, no encoder was fitted, no matrices or model code were created, and no training was run.

## Candidate Counts By Gate Category
| candidate_category | mutant_genotype | rows |
| --- | --- | --- |
| incompatible_or_rejected | C797S+L858R+T790M | 3 |
| incompatible_or_rejected | L858R+T790M | 1 |
| pending | C797S+L858R+T790M | 1 |
| pending | Ex19del | 2 |
| pending | L858R | 3 |
| pending | L858R+T790M | 6 |
| qualified | C797S+Ex19del+T790M | 25 |
| qualified | C797S+L858R | 13 |
| qualified | C797S+L858R+T790M | 95 |
| qualified | C797S+T790M | 30 |
| qualified | Ex19del | 19 |
| qualified | Ex19del+T790M | 5 |
| qualified | L858R | 148 |
| qualified | L858R+T790M | 459 |
| qualified | L861Q | 13 |
| qualified | T790M | 57 |
| screening_candidate | C797S+Ex19del+T790M | 31 |
| screening_candidate | C797S+L858R+T790M | 68 |
| screening_candidate | Ex19del | 13 |
| screening_candidate | Ex19del+T790M | 2 |
| screening_candidate | L858R | 44 |
| screening_candidate | L858R+T790M | 130 |
| screening_candidate | T790M | 26 |

Qualified candidates carrying `value_not_checked`: 864.
Incompatible/rejected: 4; screening candidates: 314; pending: 12.
Gate evidence is recorded per row in `catalogue/delta_pair_candidates_qualified.csv`: per-arm value checks, Gate A WT corroboration, Gate B protocol/readout match, Gate C tierB value coverage, quarantine status, condition evidence, and failing/unknown reason fields.

## Reconciliation And Contamination Flags
Stage-2 pending rows: 3109; re-found under strict keys/roles: 1194; dropped by strict role rules: 1915; stage-2 rows with missing key: 0.
dup_of_original_train candidates: 1194; heldout_contamination_risk candidates: 0; scaffold_in_old_heldout candidates: 134.

## Sign Convention Check
Status: CHECKABLE; rows checked: 1247; fraction sign agrees: 1.0; median absolute difference: 3.3306690738754696e-16. Test-row target values were never converted or retained; test-row split metadata was read only to skip non-train/val rows.

## L858M Evidence Summary
Genotype spellings containing `L858` found locally:
| file | genotype_string | rows |
| --- | --- | --- |
| modeling_prep_v3/modeling_pairs_primary.csv | C797S+L858R | 13 |
| modeling_prep_v3/modeling_pairs_primary.csv | C797S+L858R+T790M | 168 |
| modeling_prep_v3/modeling_pairs_primary.csv | C797S,L858R | 13 |
| modeling_prep_v3/modeling_pairs_primary.csv | L858M+T790M | 30 |
| modeling_prep_v3/modeling_pairs_primary.csv | L858R | 209 |
| modeling_prep_v3/modeling_pairs_primary.csv | L858R+T790M | 643 |
| modeling_prep_v3/modeling_pairs_primary.csv | L858R,T790M | 633 |
| modeling_prep_v3/modeling_pairs_primary.csv | L858R,T790M,C797S | 168 |
| modeling_prep_v3/modeling_pairs_primary.csv | T790M,L858M | 30 |
| Data/egfr_downloadable_claude/A_ic50_biochem_exact_labeled_genotype.csv | C797S+L858R | 15 |
| Data/egfr_downloadable_claude/A_ic50_biochem_exact_labeled_genotype.csv | C797S+L858R+T790M | 496 |
| Data/egfr_downloadable_claude/A_ic50_biochem_exact_labeled_genotype.csv | Ex19del+L858R+T790M | 4 |
| Data/egfr_downloadable_claude/A_ic50_biochem_exact_labeled_genotype.csv | L858R | 478 |
| Data/egfr_downloadable_claude/A_ic50_biochem_exact_labeled_genotype.csv | L858R+T790M | 2258 |
| Data/egfr_downloadable_claude/B_ic50_cellular_exact_labeled_genotype.csv | C797S+L858R | 27 |
| Data/egfr_downloadable_claude/B_ic50_cellular_exact_labeled_genotype.csv | C797S+L858R+T790M | 143 |
| Data/egfr_downloadable_claude/B_ic50_cellular_exact_labeled_genotype.csv | Ex19del+L858R | 1 |
| Data/egfr_downloadable_claude/B_ic50_cellular_exact_labeled_genotype.csv | L858R | 241 |
| Data/egfr_downloadable_claude/B_ic50_cellular_exact_labeled_genotype.csv | L858R+T790M | 508 |
| Data/egfr_downloadable_claude/C_ic50_biochem_censored_labeled_genotype.csv | C797S+L858R+T790M | 58 |
| Data/egfr_downloadable_claude/C_ic50_biochem_censored_labeled_genotype.csv | Ex19del+L858R+T790M | 66 |
| Data/egfr_downloadable_claude/C_ic50_biochem_censored_labeled_genotype.csv | L858R | 67 |
| Data/egfr_downloadable_claude/C_ic50_biochem_censored_labeled_genotype.csv | L858R+T790M | 773 |
| Data/egfr_downloadable_claude/D_ki_exact_labeled_genotype_SEPARATE_TASK.csv | C797S+L858R+T790M | 35 |
| Data/egfr_downloadable_claude/D_ki_exact_labeled_genotype_SEPARATE_TASK.csv | L858R | 34 |
| Data/egfr_downloadable_claude/D_ki_exact_labeled_genotype_SEPARATE_TASK.csv | L858R+T790M | 191 |
| Data/egfr_downloadable_claude/E_kd_exact_labeled_genotype_SEPARATE_TASK.csv | C797S+L858R+T790M | 2 |
| Data/egfr_downloadable_claude/E_kd_exact_labeled_genotype_SEPARATE_TASK.csv | L858R | 94 |
| Data/egfr_downloadable_claude/E_kd_exact_labeled_genotype_SEPARATE_TASK.csv | L858R+T790M | 63 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | 1-999,L858R | 2 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | 668-1210,T790M,L858R | 26 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | 671-1210,L858R | 10 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | 695-1022,T790M,C797S,L858R | 149 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | 696-1022,L858R | 7 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [1-999,L858R] | 2 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [668-1210,T790M,L858R] | 26 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [671-1210,L858R] | 10 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [695-1022,T790M,C797S,L858R] | 149 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [696-1022,L858R] | 7 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [L858R,C797S] | 684 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [L858R,T790M,C797S] | 686 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [L858R] | 648 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [T790M,C797S,L858R] | 275 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | Epidermal growth factor receptor [T790M,L858R] | 1511 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | L858R | 648 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | L858R,C797S | 684 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | L858R,T790M,C797S | 686 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | T790M,C797S,L858R | 275 |
| inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | T790M,L858R | 1511 |
Original val rows labeled `L858M+T790M` traced: 30. The trace file records local genotype_source, assay_description, document, activity, assay, and audit evidence fields where present. This addendum makes no claim that the label is or is not a typo and proposes no relabeling.

## Audit Limits
Counts were reconciled against stage-2 candidate outputs, but measurement-level eligibility was not independently re-verified against raw sources. Context or BAO matches alone are not quality proof. tierB assay-level statuses are assay-level reports, not per-row value verifications. A WT arm with Gate A UNKNOWN remains `wt_unverified` even if a candidate is retained for screening/manual review.
