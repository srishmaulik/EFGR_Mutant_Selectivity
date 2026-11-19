# EGFR Mutant Selectivity Inventory Report

This inventory run assigned no final split and did not build model inputs. All outputs were written inside this run directory only.

## Phase 0 Discovery
Environment path: `/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv` used read-only. No dependency installation was performed.
Original pair file: `modeling_prep_v3/modeling_pairs_primary.csv`; split counts: `{'test': 70, 'train': 1176, 'val': 71}`.
Claude pool paths:
- POOL_A: ['Data/egfr_downloadable_claude/A_ic50_biochem_exact_labeled_genotype.csv']
- POOL_B: ['Data/egfr_downloadable_claude/B_ic50_cellular_exact_labeled_genotype.csv']
- POOL_C: ['Data/egfr_downloadable_claude/C_ic50_biochem_censored_labeled_genotype.csv']
- POOL_D: ['Data/egfr_downloadable_claude/D_ki_exact_labeled_genotype_SEPARATE_TASK.csv']
- POOL_E: ['Data/egfr_downloadable_claude/E_kd_exact_labeled_genotype_SEPARATE_TASK.csv']
- POOL_F: ['Data/egfr_downloadable_claude/F_ic50_biochem_exact_genotype_UNLABELED_auxiliary_head_only.csv']
PubChem ZIP paths: `['instinct_expansion/egfr_pubchem_acquisition.zip']`.

## Eligibility Funnel
Claude pools:
| source | stage | reason | rows |
| --- | --- | --- | --- |
| POOL_A | eligible | passed_endpoint_relation_value_smiles_genotype_gates | 5408 |
| POOL_A | excluded | quarantined_activity_id | 20 |
| POOL_A | quarantine | quarantined_activity_id | 20 |
| POOL_A | rows_in | input_rows | 5428 |
| POOL_B | eligible | passed_endpoint_relation_value_smiles_genotype_gates | 1963 |
| POOL_B | quarantine | quarantined_activity_id | 0 |
| POOL_B | rows_in | input_rows | 1963 |
| POOL_C | eligible | passed_endpoint_relation_value_smiles_genotype_gates | 1378 |
| POOL_C | excluded | invalid_or_missing:data_validity_flag | 7 |
| POOL_C | quarantine | quarantined_activity_id | 0 |
| POOL_C | rows_in | input_rows | 1385 |
| POOL_D | eligible | passed_endpoint_relation_value_smiles_genotype_gates | 415 |
| POOL_D | quarantine | quarantined_activity_id | 0 |
| POOL_D | rows_in | input_rows | 415 |
| POOL_E | eligible | passed_endpoint_relation_value_smiles_genotype_gates | 497 |
| POOL_E | quarantine | quarantined_activity_id | 0 |
| POOL_E | rows_in | input_rows | 497 |
| POOL_F | eligible | passed_endpoint_relation_value_smiles_genotype_gates | 7563 |
| POOL_F | excluded | invalid_or_missing:missing_or_unparseable_smiles | 9 |
| POOL_F | excluded | quarantined_activity_id | 12 |
| POOL_F | quarantine | quarantined_activity_id | 12 |
| POOL_F | rows_in | input_rows | 7584 |

PubChem package:
| source | stage | reason | rows |
| --- | --- | --- | --- |
| PUBCHEM | pending | binning_status_unresolved;paper_provenance_unresolved_from_local_evidence | 3602 |
| PUBCHEM | pending | cellular_or_mixed_context;binning_status_unresolved;paper_provenance_unresolved_from_local_evidence | 494 |
| PUBCHEM | pending | deletion_or_range_not_mapped_to_clinical_genotype;binning_status_unresolved;paper_provenance_unresolved_from_local_evidence | 3025 |
| PUBCHEM | pending | deletion_or_range_not_mapped_to_clinical_genotype;cellular_or_mixed_context;binning_status_unresolved;paper_provenance_unresolved_from_local_evidence | 832 |
| PUBCHEM | pending | genotype_unresolved;binning_status_unresolved;paper_provenance_unresolved_from_local_evidence | 6455 |
| PUBCHEM | pending | genotype_unresolved;cellular_or_mixed_context;binning_status_unresolved;paper_provenance_unresolved_from_local_evidence | 996 |
| pubchem_extract/egfr_pubchem_acquisition/outputs/candidate_pairs_v2.csv | table_screen | not_activity_table_or_missing_required_columns | 2994 |
| pubchem_extract/egfr_pubchem_acquisition/outputs/inputs_manifest.csv | table_screen | not_activity_table_or_missing_required_columns | 264 |
| pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | rows_in | candidate_pubchem_activity_rows | 15404 |
| pubchem_extract/egfr_pubchem_acquisition/pubchem_nonchembl_manifest_v2.csv | table_screen | not_activity_table_or_missing_required_columns | 262 |
| pubchem_extract/egfr_pubchem_acquisition/pubchem_sid_structures_v2.csv | table_screen | not_activity_table_or_missing_required_columns | 9599 |

Data size by label/end-point type:
| endpoint_class | source_pool | rows |
| --- | --- | --- |
| unspecified_ic50_exact | POOL_F | 7563 |
| biochem_ic50_exact | POOL_A | 5408 |
| cellular_ic50_exact | POOL_B | 1963 |
| biochem_ic50_censored | POOL_C | 1378 |
| kd_exact | POOL_E | 497 |
| ki_exact | POOL_D | 415 |

Original delta-pair candidates retained as provisional references: 1317.
New qualified same-paper delta candidates: 0.
Pending same-paper delta candidates: 3109.

## Genotype Inventory
Eligible measurements by genotype, endpoint, and source:
| genotype | endpoint_class | source_pool | rows |
| --- | --- | --- | --- |
| UNLABELED | unspecified_ic50_exact | POOL_F | 7563 |
| L858R+T790M | biochem_ic50_exact | POOL_A | 2249 |
| WT | biochem_ic50_exact | POOL_A | 1505 |
| L858R+T790M | biochem_ic50_censored | POOL_C | 773 |
| WT | cellular_ic50_exact | POOL_B | 555 |
| L858R+T790M | cellular_ic50_exact | POOL_B | 508 |
| C797S+L858R+T790M | biochem_ic50_exact | POOL_A | 493 |
| L858R | biochem_ic50_exact | POOL_A | 470 |
| WT | biochem_ic50_censored | POOL_C | 353 |
| T790M | biochem_ic50_exact | POOL_A | 252 |
| L858R | cellular_ic50_exact | POOL_B | 241 |
| Ex20ins | cellular_ic50_exact | POOL_B | 205 |
| L858R+T790M | ki_exact | POOL_D | 191 |
| C797S+L858R+T790M | cellular_ic50_exact | POOL_B | 143 |
| C797S+Ex19del+T790M | biochem_ic50_exact | POOL_A | 115 |
| WT | ki_exact | POOL_D | 110 |
| Ex19del | cellular_ic50_exact | POOL_B | 107 |
| L858R | kd_exact | POOL_E | 94 |
| C797S+T790M | biochem_ic50_exact | POOL_A | 86 |
| Ex20ins | biochem_ic50_exact | POOL_A | 78 |
| Ex19del | biochem_ic50_exact | POOL_A | 71 |
| WT | kd_exact | POOL_E | 69 |
| L858R | biochem_ic50_censored | POOL_C | 67 |
| Ex19del+T790M | cellular_ic50_exact | POOL_B | 67 |
| Ex19del+L858R+T790M | biochem_ic50_censored | POOL_C | 66 |
| G719C | kd_exact | POOL_E | 65 |
| L858R+T790M | kd_exact | POOL_E | 63 |
| L861Q | kd_exact | POOL_E | 60 |
| C797S+L858R+T790M | biochem_ic50_censored | POOL_C | 56 |
| G719S | kd_exact | POOL_E | 56 |
| T790M | cellular_ic50_exact | POOL_B | 55 |
| Ex19del | kd_exact | POOL_E | 49 |
| L861Q | biochem_ic50_exact | POOL_A | 44 |
| T790M | kd_exact | POOL_E | 39 |
| C797S+L858R+T790M | ki_exact | POOL_D | 35 |
| L858R | ki_exact | POOL_D | 34 |
| Ex19del+T790M | ki_exact | POOL_D | 31 |
| T790M | biochem_ic50_censored | POOL_C | 27 |
| C797S+L858R | cellular_ic50_exact | POOL_B | 27 |
| C797S+T790M | cellular_ic50_exact | POOL_B | 22 |
| C797S+Ex19del+T790M | cellular_ic50_exact | POOL_B | 22 |
| Ex19del+T790M | biochem_ic50_exact | POOL_A | 19 |
| C797S+L858R | biochem_ic50_exact | POOL_A | 15 |
| Ex19del | ki_exact | POOL_D | 13 |
| Ex20ins+T790M | cellular_ic50_exact | POOL_B | 10 |
| C797S+T790M | biochem_ic50_censored | POOL_C | 9 |
| L861Q | biochem_ic50_censored | POOL_C | 7 |
| C797S | biochem_ic50_exact | POOL_A | 6 |
| Ex19del+T790M | biochem_ic50_censored | POOL_C | 5 |
| Ex19del | biochem_ic50_censored | POOL_C | 5 |
| C797S+Ex19del+T790M | biochem_ic50_censored | POOL_C | 4 |
| Ex20ins | biochem_ic50_censored | POOL_C | 4 |
| Ex19del+L858R+T790M | biochem_ic50_exact | POOL_A | 4 |
| C797S+L858R+T790M | kd_exact | POOL_E | 2 |
| G719S | biochem_ic50_censored | POOL_C | 1 |
| G719C | biochem_ic50_exact | POOL_A | 1 |
| G719C | biochem_ic50_censored | POOL_C | 1 |
| T790M | ki_exact | POOL_D | 1 |
| Ex19del+L858R | cellular_ic50_exact | POOL_B | 1 |

Original 1,176/71/70 rows by genotype, using metadata only and no target columns:
| split | genotype | rows |
| --- | --- | --- |
| train | L858R+T790M | 591 |
| train | L858R | 193 |
| train | C797S+L858R+T790M | 157 |
| train | T790M | 83 |
| train | C797S+Ex19del+T790M | 55 |
| test | L858R+T790M | 41 |
| train | Ex19del | 34 |
| val | L858M+T790M | 30 |
| train | C797S+T790M | 30 |
| train | C797S+L858R | 13 |
| train | L861Q | 13 |
| test | L858R | 12 |
| val | T790M | 11 |
| val | L858R+T790M | 11 |
| val | C797S+L858R+T790M | 7 |
| train | Ex19del+T790M | 7 |
| val | C797S+T790M | 6 |
| test | T790M | 5 |
| val | L858R | 4 |
| test | C797S+L858R+T790M | 4 |
| test | Ex19del | 3 |
| test | C797S | 3 |
| test | C797S+Ex19del+T790M | 1 |
| val | C797S | 1 |
| test | L861Q | 1 |
| val | Ex20ins | 1 |

Thin eligible genotype/endpoints (<5 rows):
| genotype | endpoint_class | rows |
| --- | --- | --- |
| C797S+Ex19del+T790M | biochem_ic50_censored | 4 |
| Ex20ins | biochem_ic50_censored | 4 |
| Ex19del+L858R+T790M | biochem_ic50_exact | 4 |
| C797S+L858R+T790M | kd_exact | 2 |
| G719S | biochem_ic50_censored | 1 |
| G719C | biochem_ic50_exact | 1 |
| G719C | biochem_ic50_censored | 1 |
| T790M | ki_exact | 1 |
| Ex19del+L858R | cellular_ic50_exact | 1 |

Original genotypes with zero eligible measurement coverage in this catalogue: `['L858M+T790M']`.

## Quarantine Disposition
Rows removed by 32-ID quarantine list: 32.
| source_pool | quarantine_status | rows |
| --- | --- | --- |
| POOL_A | unverified | 20 |
| POOL_F | unverified | 12 |

0 original pairs hit the 32 quarantined activity IDs.

## Overlap And Group Integrity
Candidate-vs-old-heldout overlap counts:
- doc_in_old_heldout: `{'false': 17224}`
- mol_in_old_heldout: `{'false': 16845, 'true': 379}`
- pair_in_old_heldout: `{'false': 17194, 'true': 30}`
- scaffold_in_old_heldout: `{'false': 15065, 'true': 2159}`
Original split overlap as found:
```json
{
  "old_split_counts_no_targets_loaded": {
    "test": 70,
    "train": 1176,
    "val": 71
  },
  "paper_check_status": "EVALUATED",
  "paper_evidence": [
    "original_pairs:document_chembl_id:26",
    "original_pairs:mut_lab_document_chembl_id:26",
    "original_pairs:ref_lab_document_chembl_id:26",
    "modeling_prep_v1/split_assignment.csv:document_chembl_id:26",
    "modeling_prep_v3/split_assignment.csv:document_chembl_id:26",
    "modeling_prep_v2/split_assignment.csv:document_chembl_id:26"
  ],
  "train_vs_heldout_molecule_overlap_count": 7,
  "train_vs_heldout_pair_key_overlap_count": 0,
  "train_vs_heldout_paper_overlap_count": 0,
  "train_vs_heldout_scaffold_overlap_count": 10
}
```

## Pair Comparability
Qualified new pair candidates: 0.
Pending pair candidates: 3109.
Evidence fields used or required: document_chembl_id, molecule InChIKey, endpoint_class, ctx, bao_label, assay_description, assay_chembl_id, explicit WT evidence, and unresolved ATP/readout-time conflicts.
Pending reasons:
| pending_reason | rows |
| --- | --- |
| wt_construct_evidence_or_condition_compatibility_not_fully_corroborated_from_local_audit | 3109 |
Delta sign convention for future labels: `pchembl_mutant - pchembl_WT`; positive means more potent against mutant. Original sign convention check is UNKNOWN because target columns were not loaded to protect test targets.

## Exactness And Provenance
Exactness counts among eligible measurements: `{'censored': 1378, 'exact': 15846}`.
Genotype confidence counts among eligible measurements: `{'cell_context': 1963, 'labeled_construct_or_description': 7698, 'unknown_unlabeled_not_wt': 7563}`.
Pending measurements: 15404. Pending rows are in `catalogue/measurements_pending.csv`.
UNKNOWN or PENDING statuses were not recorded as passed or clean.

## Existing Pipeline Notes
# Existing Pipeline Notes

existing .venv used read-only; rdkit, numpy, and pandas import successfully; no packages installed

The existing scripts were read as text only. They were never executed, imported, modified, moved, or deleted.

## fingerprint.py

Read only. It was not executed or imported.

Actual observed convention: reads `modeling_prep_v3/modeling_pairs_primary.csv`; uses train and val rows only; builds Morgan fingerprints with `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)`; stores arrays as `np.int8`; writes `fingerprint_matrix.npy` and `fingerprint_matrix_val.npy` in the current working directory.

Key write statements found:
- line 39: `with open("fingerprint_matrix.npy", "wb") as f:`
- line 40: `np.save(f, fp_matrix) #save fingerprint matrix to file`
- line 42: `with open("fingerprint_matrix_val.npy", "wb") as f:`
- line 43: `np.save(f, fp_matrix_val) #save validation fingerprint matrix to file`

## one_hot_encoder.py

Read only. It was not executed or imported.

Actual observed convention: reads `modeling_prep_v3/modeling_pairs_primary.csv`; fits `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` on train genotypes only; transforms val genotypes, so unseen genotypes become all-zero rows; combines fingerprints with one-hot genotypes; writes `train_genotype_onehot.npy`, `val_genotype_onehot.npy`, `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy` in the current working directory.

Key write statements found:
- line 17: `np.save("train_genotype_onehot.npy", encoded_genes)`
- line 18: `np.save("val_genotype_onehot.npy", encoded_val_genes)`
- line 39: `np.save("X_train.npy", X_train)`
- line 40: `np.save("y_train.npy", y_train)`
- line 41: `np.save("X_val.npy", X_val)`
- line 42: `np.save("y_val.npy", y_val)`

## baseline.py

Read only. It was not executed or imported.

Actual observed convention: reads `modeling_prep_v3/modeling_pairs_primary.csv`; computes train-mean `delta_pchembl`; scores validation MAE/RMSE only; writes `baseline_results.txt` in the current working directory.

Key write statements found:
- line 22: `with open("baseline_results.txt", "w") as f:`
- line 23: `f.write(f"Average training delta score: {avg_training_delta_score}\n")`
- line 24: `f.write(f"Validation mean absolute error: {mean_abs_error}\n")`
- line 25: `f.write(f"Validation root mean squared error: {rmse}\n")`
- line 26: `f.write("Predictor: training mean; target: delta_pchembl\n")`
- line 27: `f.write("Split counts: train=1176, val=71, test=70; test not evaluated\n")`


## Reproducibility Manifest
Scripts created:
- `/Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage0_discover.py`
- `/Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage1_quarantine_eligibility.py`
- `/Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage1b_pubchem_qualify.py`
- `/Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage2_pair_candidates.py`
- `/Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage3_catalogue.py`
- `/Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage4_report.py`

Ordered rerun commands:
```bash
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage0_discover.py --project-root /Users/srishmaulik/EFGR_Mutant_Selectivity --run-dir /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage1_quarantine_eligibility.py --project-root /Users/srishmaulik/EFGR_Mutant_Selectivity --run-dir /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage1b_pubchem_qualify.py --project-root /Users/srishmaulik/EFGR_Mutant_Selectivity --run-dir /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage2_pair_candidates.py --project-root /Users/srishmaulik/EFGR_Mutant_Selectivity --run-dir /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage3_catalogue.py --project-root /Users/srishmaulik/EFGR_Mutant_Selectivity --run-dir /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/stage4_report.py --project-root /Users/srishmaulik/EFGR_Mutant_Selectivity --run-dir /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415
```
Source dependencies: the required original pair file, the six classified Claude pool CSVs, the two tierB audit CSVs, and the local PubChem ZIP listed in `audit/phase0_summary.json`. Configuration constants include the 32 quarantined ChEMBL activity IDs embedded in `stage1_quarantine_eligibility.py`.
Exclusion and traceability logs: `audit/stage1_funnel.csv`, `audit/stage1b_pubchem_funnel.csv`, `audit/quarantined_rows.csv`, `audit/measurements_excluded.csv`, `audit/duplicate_activity_ids.csv`, `audit/replicate_groups.csv`, `audit/delta_pair_candidates_pending.csv`, `audit/scaffold_failures.csv`, and `audit/mol_in_vt_disagreements.csv`.

## Honest Caveats
Genotype labels from cell-line context and depositor constructs are lower confidence. Censored and auxiliary endpoints are not the primary selectivity objective. Additional unverified rows may exist beyond the quarantined IDs. No clinical generalization is claimed.

## STOP
This run assigned no split, fitted no encoder, built no fingerprint matrices, one-hot matrices, graph inputs, or model code, and ran no training. The train/train-dev/dev/test assignment is the next decision, made with the user from this inventory.
