# Combined EGFR MTL Preparation Summary

STATUS: COMBINED-COMPLETE
No model training, downloads, network access, external APIs, paid compute, or remote compute were used.
RDKit/array status: RDKit available; arrays produced.

## Step 0 Diagnosis
- Previous timestamped script is a wrapper over `modeling_prep_mtl/prepare_mtl_inputs.py`; it loaded ChEMBL labeled rows, Claude inventory pools, PubChem local rows, and attempted generic ZIP normalization. It deduplicated by projected document/compound/genotype/endpoint/relation/value/assay/condition keys, excluded val/test document or compound overlaps, defined tasks as genotype_status|genotype_label|endpoint|assay_format, and built radius-2 2048-bit Morgan arrays when RDKit was available.
- Previous discovery searched ZIPs by broad content/name heuristics. Now that `EGFR_patents_pack.zip`, `EGFR_articles_docs_pack.zip`, and `EGFR_chembl_imported_pack.zip` are in the project root, exact-path loading finds them. Why the previous run missed them is unknown from code alone; its manifest recorded them as not found at that time.
- `claude_zip.zip` members: HANDOFF_SUMMARY.md, normalize_bindingdb_pack.py, compare_candidates_v3_corrected.py, summary.json, pending_pairs_unknown.csv, provenance_log.csv, exclusion_log.csv. These are processing scripts plus comparison/provenance/exclusion logs. They do not contain full raw BindingDB endpoint-wide measurement TSVs, so this run treats them as reference/provenance and loads raw measurements from the three BindingDB packs instead.
- Patent-pack README states the files are coarse EGFR candidate pools from BindingDB; target-name matches need strict EGFR gating, BindingDB endpoint columns are nM, and unbracketed target rows are not confirmed WT.
- Fresh pipeline path chosen: the previous substantive loader was useful for fingerprint conventions and broad policy, but it conflicted with this prompt by treating BindingDB ZIPs generically, rejecting header-based nM evidence, using projected-field duplicate collapse, and lacking one-primary-status accounting. This run writes fresh pipeline code in the new output folder.
- GATE-REPAIR: EGFR-CONFIRMED; evidence used: Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull.

## Pool Target Provenance And Rescue
POOL_PROVENANCE: EGFR-CONFIRMED
Row-level corroboration: non-null assay_variant_mutation rows = 11687.
Assay confidence score distribution:
| assay_confidence_score | rows |
| --- | --- |
| 9 | 36600 |
| 8 | 18515 |
Original-pool non_target rescue classes from the previous 202106 ledger:
| rescue_class | rows | evidence |
| --- | --- | --- |
| STAY_EXCLUDED_different_single_target | 0 | none under confirmed CHEMBL203 package provenance |
| STAY_EXCLUDED_genuine_panel_measurement | 0 | none; panel/counter-screen mentions are not treated as row-level panel measurements |
| RESCUE_package_EGFR_confirmed | 10359 | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
Sample rescued rows:
| source_record_id | measurement_key | standard_type_raw | endpoint | primary_status | target_gate_reason | rescue_class | rescue_evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7615262 | chembl37:7615262:KI:1 | Ki | KI | invalid_value_or_units | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
| 26749654 | chembl37:26749654:K_OFF:1 | k_off | K_OFF | unsupported_endpoint | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
| 26749727 | chembl37:26749727:IC50:1 | IC50 | IC50 | eligible | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
| 26768619 | chembl37:26768619:K_OFF:1 | k_off | K_OFF | unsupported_endpoint | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
| 27459939 | chembl37:27459939:KON:1 | kon | KON | unsupported_endpoint | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
| 28744207 | chembl37:28744207:K_OFF:1 | k_off | K_OFF | unsupported_endpoint | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
| 12035260 | chembl37:12035260:INHIBITION:1 | Inhibition | INHIBITION | unsupported_endpoint | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
| 15130212 | chembl37:15130212:INHIBITION:1 | Inhibition | INHIBITION | unsupported_endpoint | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
| 26750340 | chembl37:26750340:KON:1 | kon | KON | unsupported_endpoint | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |
| 9610366 | chembl37:9610366:KI:1 | Ki | KI | eligible | package_provenance_CHEMBL203_EGFR_confirmed | RESCUE_package_EGFR_confirmed | Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull. |

## Unsupported Endpoint Repair
Original-pool unsupported standard_type breakdown before and after exact pX rescue:
| standard_type | before_rows | after_rows |
| --- | --- | --- |
| INHIBITION | 10001 | 10131 |
| KON | 4563 | 6802 |
| K_OFF | 4563 | 6802 |
| RATIO IC50 | 161 | 175 |
| KINACT | 78 | 78 |
| RESIDUAL ACTIVITY | 36 | 36 |
| KM | 1 | 1 |
Excluded original-pool rows carrying non-null pchembl_value after this repair: 2340. pChEMBL was not used for rescue in this run.

## Input Manifest
| source | path | loaded | raw_rows | measurement_rows_after_expansion | role | zip_members_read | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| previous_prepare_script | /Users/srishmaulik/EFGR_Mutant_Selectivity/modeling_prep_mtl_20261108_200418/prepare_mtl_inputs.py | True | 0 | 0 | read_reference |  | read before writing fresh pipeline |
| previous_summary | /Users/srishmaulik/EFGR_Mutant_Selectivity/modeling_prep_mtl_20261108_200418/summary.md | True | 0 | 0 | read_reference |  |  |
| previous_manifest | /Users/srishmaulik/EFGR_Mutant_Selectivity/modeling_prep_mtl_20261108_200418/input_manifest.csv | True | 0 | 0 | read_reference |  |  |
| claude_zip | /Users/srishmaulik/EFGR_Mutant_Selectivity/claude_zip.zip | True |  | 0 | provenance_only | HANDOFF_SUMMARY.md;normalize_bindingdb_pack.py;compare_candidates_v3_corrected.py;summary.json;pending_pairs_unknown.csv;provenance_log.csv;exclusion_log.csv |  |
| original_labeled_pool | /Users/srishmaulik/EFGR_Mutant_Selectivity/Data/00-egfr_capstone_data_package_v2/egfr_chembl37_labeled.csv | True | 55115 | 55115 | measurement_source |  |  |
| chembl_docs | /Users/srishmaulik/EFGR_Mutant_Selectivity/EGFR_articles_docs_pack.zip | True | 101100 | 0 | document_bridge | chembl_docs.csv |  |
| bindingdb_patents | /Users/srishmaulik/EFGR_Mutant_Selectivity/EGFR_patents_pack.zip | True | 14789 | 14789 | measurement_source | EGFR_BindingDB_patents.tsv;README_EGFR_acquisition_pack.txt |  |
| bindingdb_articles | /Users/srishmaulik/EFGR_Mutant_Selectivity/EGFR_articles_docs_pack.zip | True | 1293 | 1330 | measurement_source | EGFR_BindingDB_articles.tsv;chembl_docs.csv |  |
| bindingdb_chembl_imported | /Users/srishmaulik/EFGR_Mutant_Selectivity/EGFR_chembl_imported_pack.zip | True | 16163 | 0 | comparison_only | EGFR_BindingDB_chembl_imported.tsv | expanded comparison measurements=16163 not added to training ledger |

## Measurement Accounting
Total measurement rows after endpoint expansion: 71234.
Per-source measurement rows:
| source_db | measurement_rows_after_expansion |
| --- | --- |
| bindingdb_articles | 1330 |
| bindingdb_patents | 14789 |
| chembl37 | 55115 |
Primary status counts:
| primary_status | rows |
| --- | --- |
| non_target | 12 |
| unsupported_endpoint | 24025 |
| invalid_value_or_units | 2447 |
| censored | 10511 |
| ambiguous_genotype | 10 |
| quarantined | 1531 |
| holdout_excluded | 880 |
| duplicate_collapsed | 0 |
| smiles_parse_failed | 17 |
| eligible | 31801 |
Training-eligible rows: 31801.
same_fields_distinct_ids groups: 1103. These were not collapsed.
possible_overlap groups: 904. These were flagged, not collapsed.

## Holdout Protection
Val/test benchmark documents: 26. Val/test compound identity groups resolved in ledger: 111.
Existing benchmark train vs val/test compound overlap under current identity bridge: 7; benchmark split was not modified.

## Tasks And Arrays
Task count: 136. Tasks with under 50 rows: 81.
Top tasks:
| task_key | task_file | genotype_status | genotype_label | endpoint | assay_format | row_count |
| --- | --- | --- | --- | --- | --- | --- |
| UNANNOTATED\|UNANNOTATED\|IC50\|biochemical | potency_UNANNOTATED_UNANNOTATED_IC50_biochemical.csv | UNANNOTATED | UNANNOTATED | IC50 | biochemical | 6361 |
| UNANNOTATED\|UNANNOTATED\|IC50\|unknown | potency_UNANNOTATED_UNANNOTATED_IC50_unknown.csv | UNANNOTATED | UNANNOTATED | IC50 | unknown | 6098 |
| UNANNOTATED\|UNANNOTATED\|IC50\|cellular | potency_UNANNOTATED_UNANNOTATED_IC50_cellular.csv | UNANNOTATED | UNANNOTATED | IC50 | cellular | 3893 |
| MUTANT\|L858R+T790M\|IC50\|biochemical | potency_MUTANT_L858R+T790M_IC50_biochemical.csv | MUTANT | L858R+T790M | IC50 | biochemical | 1777 |
| WT\|WT\|IC50\|biochemical | potency_WT_WT_IC50_biochemical.csv | WT | WT | IC50 | biochemical | 1202 |
| MUTANT\|L858R+T790M\|IC50\|unknown | potency_MUTANT_L858R+T790M_IC50_unknown.csv | MUTANT | L858R+T790M | IC50 | unknown | 1150 |
| MUTANT\|C797S+L858R+T790M\|IC50\|unknown | potency_MUTANT_C797S+L858R+T790M_IC50_unknown.csv | MUTANT | C797S+L858R+T790M | IC50 | unknown | 823 |
| MUTANT\|L858R\|IC50\|unknown | potency_MUTANT_L858R_IC50_unknown.csv | MUTANT | L858R | IC50 | unknown | 688 |
| MUTANT\|C797S+L858R\|IC50\|unknown | potency_MUTANT_C797S+L858R_IC50_unknown.csv | MUTANT | C797S+L858R | IC50 | unknown | 668 |
| MUTANT_CONSTRUCT\|1-745,751-1210,C797S\|IC50\|unknown | potency_MUTANT_CONSTRUCT_1-745_751-1210_C797S_IC50_unknown.csv | MUTANT_CONSTRUCT | 1-745,751-1210,C797S | IC50 | unknown | 659 |
| WT\|WT\|IC50\|cellular | potency_WT_WT_IC50_cellular.csv | WT | WT | IC50 | cellular | 548 |
| MUTANT\|L858R+T790M\|IC50\|cellular | potency_MUTANT_L858R+T790M_IC50_cellular.csv | MUTANT | L858R+T790M | IC50 | cellular | 536 |
| MUTANT\|AMBIGUOUS_PANEL\|IC50\|biochemical | potency_MUTANT_AMBIGUOUS_PANEL_IC50_biochemical.csv | MUTANT | AMBIGUOUS_PANEL | IC50 | biochemical | 503 |
| MUTANT\|C797S+L858R+T790M\|IC50\|biochemical | potency_MUTANT_C797S+L858R+T790M_IC50_biochemical.csv | MUTANT | C797S+L858R+T790M | IC50 | biochemical | 444 |
| MUTANT_CONSTRUCT\|1-18,20-1210,T790M,C797S\|IC50\|unknown | potency_MUTANT_CONSTRUCT_1-18_20-1210_T790M_C797S_IC50_unknown.csv | MUTANT_CONSTRUCT | 1-18,20-1210,T790M,C797S | IC50 | unknown | 439 |
| CONSTRUCT_ONLY\|1-770,'NPG',771-1210\|IC50\|unknown | potency_CONSTRUCT_ONLY_1-770_NPG_771-1210_IC50_unknown.csv | CONSTRUCT_ONLY | 1-770,'NPG',771-1210 | IC50 | unknown | 385 |
| MUTANT_CONSTRUCT\|1-18,20-1210,C797S\|IC50\|unknown | potency_MUTANT_CONSTRUCT_1-18_20-1210_C797S_IC50_unknown.csv | MUTANT_CONSTRUCT | 1-18,20-1210,C797S | IC50 | unknown | 323 |
| CONSTRUCT_ONLY\|1-770,'SVD',771-1210\|IC50\|unknown | potency_CONSTRUCT_ONLY_1-770_SVD_771-1210_IC50_unknown.csv | CONSTRUCT_ONLY | 1-770,'SVD',771-1210 | IC50 | unknown | 282 |
| WT\|WT\|IC50\|unknown | potency_WT_WT_IC50_unknown.csv | WT | WT | IC50 | unknown | 265 |
| CONSTRUCT_ONLY\|1-745,751-1210\|IC50\|unknown | potency_CONSTRUCT_ONLY_1-745_751-1210_IC50_unknown.csv | CONSTRUCT_ONLY | 1-745,751-1210 | IC50 | unknown | 235 |
| MUTANT\|L858R\|IC50\|cellular | potency_MUTANT_L858R_IC50_cellular.csv | MUTANT | L858R | IC50 | cellular | 230 |
| MUTANT\|L858R\|IC50\|biochemical | potency_MUTANT_L858R_IC50_biochemical.csv | MUTANT | L858R | IC50 | biochemical | 209 |
| UNANNOTATED\|UNANNOTATED\|KD\|biochemical | potency_UNANNOTATED_UNANNOTATED_KD_biochemical.csv | UNANNOTATED | UNANNOTATED | KD | biochemical | 204 |
| MUTANT\|Ex20ins\|IC50\|cellular | potency_MUTANT_Ex20ins_IC50_cellular.csv | MUTANT | Ex20ins | IC50 | cellular | 201 |
| MUTANT_CONSTRUCT\|695-1022,T790M,C797S,L858R\|IC50\|unknown | potency_MUTANT_CONSTRUCT_695-1022_T790M_C797S_L858R_IC50_unknown.csv | MUTANT_CONSTRUCT | 695-1022,T790M,C797S,L858R | IC50 | unknown | 151 |
Array rows: 31801. Y/M task columns: 136.

## Candidate Pairs
Candidate mutant x unannotated-reference exact IC50 pairs: 4649. Pair relationships are not training labels; component potency measurements remain individually eligible unless excluded by primary status.

## Verification Results
| check | result | detail |
| --- | --- | --- |
| primary_status_accounting | PASS | status_sum=71234; measurement_rows=71234 |
| array_row_alignment | PASS | eligible=31801; row_manifest=31801; X_rows=31801 |
| task_column_alignment | PASS | Y=(31801, 136); M=(31801, 136); tasks=136 |
| no_training_holdout_overlap | PASS | training_holdout_overlap_rows=0 |
| unique_training_measurement_keys | PASS | duplicated_training_keys=0 |
| spot_check_5_training_rows | PASS | chembl37:26749895:IC50:1:ok;bindingdb_patents:742582:IC50:1:ok;bindingdb_patents:794008:IC50:1:ok;bindingdb_patents:1058667:IC50:1:ok;bindingdb_patents:630569:IC50:1:ok |

## Previous Run Comparison
| metric | previous | current | delta | reason |
| --- | --- | --- | --- | --- |
| ledger | 55784.0 | 71234 | 15450 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| training_eligible | 18639.0 | 31801 | 13162 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| tasks | 74.0 | 136 | 62 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| duplicate_collapsed | 14035.0 | 0 | -14035 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| holdout_exclusions | nan | 880 | NA | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| still_quarantined | 2961.0 | 1531 | -1430 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| candidate_pairs | 3593.0 | 4649 | 1056 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |

## Three-Way Repair Comparison
| metric | run_200418 | run_202106 | current_repair | reason |
| --- | --- | --- | --- | --- |
| ledger | 55784 | 71234 | 71234 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| training_eligible | 18639 | 29353 | 31801 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| tasks | NA | NA | 136 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:non_target | NA | 10371 | 12 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:unsupported_endpoint | NA | 19403 | 24025 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:invalid_value_or_units | NA | 751 | 2447 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:censored | NA | 8963 | 10511 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:ambiguous_genotype | NA | 10 | 10 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:quarantined | NA | 1522 | 1531 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:holdout_excluded | NA | 852 | 880 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:duplicate_collapsed | NA | 0 | 0 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:smiles_parse_failed | NA | 9 | 17 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |
| status:eligible | NA | 29353 | 31801 | Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106. |

## Output Policy Notes
Task = genotype_status, genotype_label, endpoint, assay_format. Unknown assay format remains separate. BindingDB unbracketed rows are UNANNOTATED, not WT. BindingDB bracket signatures are preserved for construct/mixed annotations. Censored rows remain in the ledger and `excluded_censored.csv`, not exact training tables. No averaging, medianing, or projected-field duplicate collapse was performed.
