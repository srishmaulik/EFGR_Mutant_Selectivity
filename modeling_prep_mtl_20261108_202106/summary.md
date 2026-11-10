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
| non_target | 10371 |
| unsupported_endpoint | 19403 |
| invalid_value_or_units | 751 |
| censored | 8963 |
| ambiguous_genotype | 10 |
| quarantined | 1522 |
| holdout_excluded | 852 |
| duplicate_collapsed | 0 |
| smiles_parse_failed | 9 |
| eligible | 29353 |
Training-eligible rows: 29353.
same_fields_distinct_ids groups: 1103. These were not collapsed.
possible_overlap groups: 904. These were flagged, not collapsed.

## Holdout Protection
Val/test benchmark documents: 26. Val/test compound identity groups resolved in ledger: 111.
Existing benchmark train vs val/test compound overlap under current identity bridge: 7; benchmark split was not modified.

## Tasks And Arrays
Task count: 135. Tasks with under 50 rows: 82.
Top tasks:
| task_key | task_file | genotype_status | genotype_label | endpoint | assay_format | row_count |
| --- | --- | --- | --- | --- | --- | --- |
| UNANNOTATED\|UNANNOTATED\|IC50\|unknown | potency_UNANNOTATED_UNANNOTATED_IC50_unknown.csv | UNANNOTATED | UNANNOTATED | IC50 | unknown | 6095 |
| UNANNOTATED\|UNANNOTATED\|IC50\|biochemical | potency_UNANNOTATED_UNANNOTATED_IC50_biochemical.csv | UNANNOTATED | UNANNOTATED | IC50 | biochemical | 5574 |
| UNANNOTATED\|UNANNOTATED\|IC50\|cellular | potency_UNANNOTATED_UNANNOTATED_IC50_cellular.csv | UNANNOTATED | UNANNOTATED | IC50 | cellular | 3127 |
| MUTANT\|L858R+T790M\|IC50\|biochemical | potency_MUTANT_L858R+T790M_IC50_biochemical.csv | MUTANT | L858R+T790M | IC50 | biochemical | 1646 |
| WT\|WT\|IC50\|biochemical | potency_WT_WT_IC50_biochemical.csv | WT | WT | IC50 | biochemical | 1202 |
| MUTANT\|L858R+T790M\|IC50\|unknown | potency_MUTANT_L858R+T790M_IC50_unknown.csv | MUTANT | L858R+T790M | IC50 | unknown | 1150 |
| MUTANT\|C797S+L858R+T790M\|IC50\|unknown | potency_MUTANT_C797S+L858R+T790M_IC50_unknown.csv | MUTANT | C797S+L858R+T790M | IC50 | unknown | 823 |
| MUTANT\|L858R\|IC50\|unknown | potency_MUTANT_L858R_IC50_unknown.csv | MUTANT | L858R | IC50 | unknown | 688 |
| MUTANT\|C797S+L858R\|IC50\|unknown | potency_MUTANT_C797S+L858R_IC50_unknown.csv | MUTANT | C797S+L858R | IC50 | unknown | 668 |
| MUTANT_CONSTRUCT\|1-745,751-1210,C797S\|IC50\|unknown | potency_MUTANT_CONSTRUCT_1-745_751-1210_C797S_IC50_unknown.csv | MUTANT_CONSTRUCT | 1-745,751-1210,C797S | IC50 | unknown | 659 |
| WT\|WT\|IC50\|cellular | potency_WT_WT_IC50_cellular.csv | WT | WT | IC50 | cellular | 544 |
| MUTANT\|L858R+T790M\|IC50\|cellular | potency_MUTANT_L858R+T790M_IC50_cellular.csv | MUTANT | L858R+T790M | IC50 | cellular | 507 |
| MUTANT\|C797S+L858R+T790M\|IC50\|biochemical | potency_MUTANT_C797S+L858R+T790M_IC50_biochemical.csv | MUTANT | C797S+L858R+T790M | IC50 | biochemical | 444 |
| MUTANT_CONSTRUCT\|1-18,20-1210,T790M,C797S\|IC50\|unknown | potency_MUTANT_CONSTRUCT_1-18_20-1210_T790M_C797S_IC50_unknown.csv | MUTANT_CONSTRUCT | 1-18,20-1210,T790M,C797S | IC50 | unknown | 439 |
| CONSTRUCT_ONLY\|1-770,'NPG',771-1210\|IC50\|unknown | potency_CONSTRUCT_ONLY_1-770_NPG_771-1210_IC50_unknown.csv | CONSTRUCT_ONLY | 1-770,'NPG',771-1210 | IC50 | unknown | 385 |
| MUTANT_CONSTRUCT\|1-18,20-1210,C797S\|IC50\|unknown | potency_MUTANT_CONSTRUCT_1-18_20-1210_C797S_IC50_unknown.csv | MUTANT_CONSTRUCT | 1-18,20-1210,C797S | IC50 | unknown | 323 |
| CONSTRUCT_ONLY\|1-770,'SVD',771-1210\|IC50\|unknown | potency_CONSTRUCT_ONLY_1-770_SVD_771-1210_IC50_unknown.csv | CONSTRUCT_ONLY | 1-770,'SVD',771-1210 | IC50 | unknown | 282 |
| WT\|WT\|IC50\|unknown | potency_WT_WT_IC50_unknown.csv | WT | WT | IC50 | unknown | 265 |
| CONSTRUCT_ONLY\|1-745,751-1210\|IC50\|unknown | potency_CONSTRUCT_ONLY_1-745_751-1210_IC50_unknown.csv | CONSTRUCT_ONLY | 1-745,751-1210 | IC50 | unknown | 235 |
| MUTANT\|L858R\|IC50\|cellular | potency_MUTANT_L858R_IC50_cellular.csv | MUTANT | L858R | IC50 | cellular | 230 |
| MUTANT\|L858R\|IC50\|biochemical | potency_MUTANT_L858R_IC50_biochemical.csv | MUTANT | L858R | IC50 | biochemical | 209 |
| UNANNOTATED\|UNANNOTATED\|KD\|biochemical | potency_UNANNOTATED_UNANNOTATED_KD_biochemical.csv | UNANNOTATED | UNANNOTATED | KD | biochemical | 199 |
| MUTANT_CONSTRUCT\|695-1022,T790M,C797S,L858R\|IC50\|unknown | potency_MUTANT_CONSTRUCT_695-1022_T790M_C797S_L858R_IC50_unknown.csv | MUTANT_CONSTRUCT | 695-1022,T790M,C797S,L858R | IC50 | unknown | 151 |
| MUTANT\|Ex20ins\|IC50\|cellular | potency_MUTANT_Ex20ins_IC50_cellular.csv | MUTANT | Ex20ins | IC50 | cellular | 148 |
| MUTANT\|C797S+L858R+T790M\|IC50\|cellular | potency_MUTANT_C797S+L858R+T790M_IC50_cellular.csv | MUTANT | C797S+L858R+T790M | IC50 | cellular | 140 |
Array rows: 29353. Y/M task columns: 135.

## Candidate Pairs
Candidate mutant x unannotated-reference exact IC50 pairs: 4649. Pair relationships are not training labels; component potency measurements remain individually eligible unless excluded by primary status.

## Verification Results
| check | result | detail |
| --- | --- | --- |
| primary_status_accounting | PASS | status_sum=71234; measurement_rows=71234 |
| array_row_alignment | PASS | eligible=29353; row_manifest=29353; X_rows=29353 |
| task_column_alignment | PASS | Y=(29353, 135); M=(29353, 135); tasks=135 |
| no_training_holdout_overlap | PASS | training_holdout_overlap_rows=0 |
| unique_training_measurement_keys | PASS | duplicated_training_keys=0 |
| spot_check_5_training_rows | PASS | bindingdb_patents:1521896:IC50:1:ok;chembl37:3359872:IC50:1:ok;chembl37:12631701:IC50:1:ok;chembl37:29233520:IC50:1:ok;bindingdb_patents:401638:IC50:1:ok |

## Previous Run Comparison
| metric | previous | current | delta | reason |
| --- | --- | --- | --- | --- |
| ledger | 55784.0 | 71234 | 15450 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| training_eligible | 18639.0 | 29353 | 10714 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| tasks | 74.0 | 135 | 61 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| duplicate_collapsed | 14035.0 | 0 | -14035 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| holdout_exclusions | nan | 852 | NA | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| still_quarantined | 2961.0 | 1522 | -1439 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |
| candidate_pairs | 3593.0 | 4649 | 1056 | BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting. |

## Output Policy Notes
Task = genotype_status, genotype_label, endpoint, assay_format. Unknown assay format remains separate. BindingDB unbracketed rows are UNANNOTATED, not WT. BindingDB bracket signatures are preserved for construct/mixed annotations. Censored rows remain in the ledger and `excluded_censored.csv`, not exact training tables. No averaging, medianing, or projected-field duplicate collapse was performed.
