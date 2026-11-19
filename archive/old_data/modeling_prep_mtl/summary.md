# EGFR MTL Data Preparation Summary

No model was trained. No external APIs or downloads were used. Existing root scripts were not imported or executed; fingerprint conventions were read as text and reused as radius-2 Morgan fingerprints with 2048 bits when RDKit was available.
RDKit status: RDKit available; arrays produced.

## Inputs
| file | path | row_count | how_used | note |
| --- | --- | --- | --- | --- |
| egfr_chembl37_labeled.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/Data/00-egfr_capstone_data_package_v2/egfr_chembl37_labeled.csv | 55115 | source_measurements |  |
| egfr_chembl37_wt_mutant_pairs_v3c.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/Data/00-egfr_capstone_data_package_v2/egfr_chembl37_wt_mutant_pairs_v3c.csv | 2351 | split_or_benchmark_provenance |  |
| modeling_pairs_primary.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/modeling_prep_v3/modeling_pairs_primary.csv | 1317 | split_or_benchmark_provenance |  |
| quarantine.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/modeling_prep_v3/quarantine.csv | 1574 | split_or_benchmark_provenance |  |
| split_assignment.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/modeling_prep_v3/split_assignment.csv | 110 | split_or_benchmark_provenance |  |
| A_ic50_biochem_exact_labeled_genotype.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/Data/egfr_downloadable_claude/A_ic50_biochem_exact_labeled_genotype.csv | 5428 | candidate_measurements_inventory_pool |  |
| B_ic50_cellular_exact_labeled_genotype.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/Data/egfr_downloadable_claude/B_ic50_cellular_exact_labeled_genotype.csv | 1963 | candidate_measurements_inventory_pool |  |
| C_ic50_biochem_censored_labeled_genotype.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/Data/egfr_downloadable_claude/C_ic50_biochem_censored_labeled_genotype.csv | 1385 | candidate_measurements_inventory_pool |  |
| D_ki_exact_labeled_genotype_SEPARATE_TASK.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/Data/egfr_downloadable_claude/D_ki_exact_labeled_genotype_SEPARATE_TASK.csv | 415 | candidate_measurements_inventory_pool |  |
| E_kd_exact_labeled_genotype_SEPARATE_TASK.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/Data/egfr_downloadable_claude/E_kd_exact_labeled_genotype_SEPARATE_TASK.csv | 497 | candidate_measurements_inventory_pool |  |
| F_ic50_biochem_exact_genotype_UNLABELED_auxiliary_head_only.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/Data/egfr_downloadable_claude/F_ic50_biochem_exact_genotype_UNLABELED_auxiliary_head_only.csv | 7584 | candidate_measurements_inventory_pool |  |
| rows_v2.csv | /Users/srishmaulik/EFGR_Mutant_Selectivity/inventory_run_20261108_1415/pubchem_extract/egfr_pubchem_acquisition/outputs/rows_v2.csv | 15404 | candidate_pubchem_local_package |  |
| Claude_zip.zip | /Users/srishmaulik/EFGR_Mutant_Selectivity/Claude_zip.zip | 59386 | prior_claude_bindingdb_provenance_or_candidates | normalized_rows=0 |
| files (1).zip | /Users/srishmaulik/Downloads/files (1).zip | 59386 | prior_claude_bindingdb_provenance_or_candidates | normalized_rows=0 |
| files (2).zip | /Users/srishmaulik/Downloads/files (2).zip | 59386 | prior_claude_bindingdb_provenance_or_candidates | normalized_rows=0 |
| EGFR_patents_pack.zip | SEARCHED project and ~/Downloads | 0 | missing_expected_bindingdb_pack | not found by content/name search |
| EGFR_articles_docs_pack.zip | SEARCHED project and ~/Downloads | 0 | missing_expected_bindingdb_pack | not found by content/name search |
| EGFR_chembl_imported_pack.zip | SEARCHED project and ~/Downloads | 0 | missing_expected_bindingdb_pack | not found by content/name search |

## Ledger Counts
Ledger rows: 55784. Training-eligible exact rows after duplicate, quarantine, holdout, ambiguous-genotype, identity and exactness gates: 18639.
Duplicate collapsed rows: 14035. Claude inventory rows dropped as already covered by an earlier duplicate keeper: 13033.
Rows with unresolved identity: 0.
Still-quarantined rows excluded: 2961.

Endpoint/relation counts:
| endpoint | relation | rows |
| --- | --- | --- |
| EC50 | < | 10 |
| EC50 | = | 343 |
| EC50 | > | 72 |
| EC50 | ~ | 2 |
| IC50 | < | 3510 |
| IC50 | <= | 91 |
| IC50 | = | 30383 |
| IC50 | > | 5322 |
| IC50 | >= | 11 |
| IC50 | >> | 9 |
| IC50 | ~ | 12853 |
| KD | < | 1 |
| KD | = | 1295 |
| KD | > | 732 |
| KD | >= | 2 |
| KD | ~ | 33 |
| KI | < | 5 |
| KI | = | 988 |
| KI | > | 80 |
| KI | ~ | 42 |

Genotype/task-tier counts:
| genotype_status | genotype_label | endpoint | assay_format | rows |
| --- | --- | --- | --- | --- |
| UNANNOTATED | UNANNOTATED | IC50 | biochemical | 13007 |
| UNANNOTATED | UNANNOTATED | IC50 | unknown | 9562 |
| DEFINED | L858R+T790M | IC50 | biochemical | 4856 |
| UNANNOTATED | UNANNOTATED | IC50 | cellular | 3576 |
| WT | WT | IC50 | biochemical | 3210 |
| DEFINED | T790M+L858R | IC50 | unknown | 1537 |
| WT | WT | IC50 | cellular | 1348 |
| DEFINED | L858R+T790M | IC50 | cellular | 1155 |
| DEFINED | T790M+C797S+L858R | IC50 | unknown | 1110 |
| DEFINED | L858R | IC50 | unknown | 1110 |
| DEFINED | C797S | IC50 | unknown | 1092 |
| DEFINED | C797S+L858R+T790M | IC50 | biochemical | 1029 |
| DEFINED | L858R+T790M | IC50 | unknown | 839 |
| WT | WT | IC50 | unknown | 763 |
| DEFINED | L858R | IC50 | biochemical | 692 |
| DEFINED | C797S+L858R | IC50 | unknown | 684 |
| UNANNOTATED | UNANNOTATED | KD | biochemical | 617 |
| DEFINED | T790M | IC50 | unknown | 570 |
| DEFINED | L858R | IC50 | cellular | 548 |
| DEFINED | T790M+C797S | IC50 | unknown | 522 |
| DEFINED | Ex20ins | IC50 | cellular | 486 |
| DERIVED | Ex20ins[Epidermal growth factor receptor [1-770,'NPG',771-1210]] | IC50 | unknown | 410 |
| DEFINED | T790M | IC50 | biochemical | 390 |
| DEFINED | C797S+L858R+T790M | IC50 | cellular | 326 |
| DEFINED | L858R+T790M | KI | biochemical | 325 |
| DERIVED | Ex20ins[Epidermal growth factor receptor [1-770,'SVD',771-1210]] | IC50 | unknown | 298 |
| DEFINED | C797S+Ex19del+T790M | IC50 | biochemical | 248 |
| DERIVED | Ex19del[Epidermal growth factor receptor [1-745,751-1210]] | IC50 | unknown | 243 |
| DEFINED | Ex19del+T790M | IC50 | cellular | 230 |
| DEFINED | Ex19del | IC50 | cellular | 221 |
| UNANNOTATED | UNANNOTATED | KI | biochemical | 208 |
| DEFINED | C797S+T790M | IC50 | biochemical | 199 |
| WT | WT | KI | biochemical | 180 |
| DEFINED | G719C | KD | biochemical | 171 |
| DEFINED | L858R | KD | biochemical | 167 |
| DEFINED | L861Q | KD | biochemical | 165 |
| DEFINED | Ex20ins | IC50 | biochemical | 165 |
| CONSTRUCT_ONLY | CONSTRUCT_ONLY[Epidermal growth factor receptor [669-1210]] | IC50 | unknown | 164 |
| DEFINED | G719S | KD | biochemical | 164 |
| DEFINED | Ex19del | IC50 | biochemical | 158 |

Showing first 40 of 118 rows.

## Split Protection
Existing benchmark assignments preserved: expected train/val/test from `modeling_pairs_primary.csv`; no new split was created. Heldout benchmark docs: 26. Heldout compounds: 222.
Benchmark train vs val/test compound overlap count: 14. This is reported only; the benchmark was not modified.
Holdout exclusions by source:
| curation_source | rows |
| --- | --- |
| claude_inventory_pool | 375 |
| original_chembl_labeled_pool | 1004 |
| pubchem_local_package | 76 |
Scaffold overlap flags kept in training when RDKit available: 6245.

## Tasks And Arrays
Task files written: 74.
| task_id | task_file | rows | genotype_status | genotype_label | endpoint | assay_format |
| --- | --- | --- | --- | --- | --- | --- |
| UNANNOTATED\|UNANNOTATED\|IC50\|biochemical | potency_UNANNOTATED_UNANNOTATED_IC50_biochemical.csv | 7234 | UNANNOTATED | UNANNOTATED | IC50 | biochemical |
| UNANNOTATED\|UNANNOTATED\|IC50\|cellular | potency_UNANNOTATED_UNANNOTATED_IC50_cellular.csv | 2776 | UNANNOTATED | UNANNOTATED | IC50 | cellular |
| DEFINED\|L858R+T790M\|IC50\|biochemical | potency_DEFINED_L858R+T790M_IC50_biochemical.csv | 2052 | DEFINED | L858R+T790M | IC50 | biochemical |
| WT\|WT\|IC50\|biochemical | potency_WT_WT_IC50_biochemical.csv | 1385 | WT | WT | IC50 | biochemical |
| UNANNOTATED\|UNANNOTATED\|IC50\|unknown | potency_UNANNOTATED_UNANNOTATED_IC50_unknown.csv | 565 | UNANNOTATED | UNANNOTATED | IC50 | unknown |
| WT\|WT\|IC50\|cellular | potency_WT_WT_IC50_cellular.csv | 540 | WT | WT | IC50 | cellular |
| DEFINED\|L858R+T790M\|IC50\|cellular | potency_DEFINED_L858R+T790M_IC50_cellular.csv | 518 | DEFINED | L858R+T790M | IC50 | cellular |
| DEFINED\|C797S+L858R+T790M\|IC50\|biochemical | potency_DEFINED_C797S+L858R+T790M_IC50_biochemical.csv | 449 | DEFINED | C797S+L858R+T790M | IC50 | biochemical |
| WT\|WT\|IC50\|unknown | potency_WT_WT_IC50_unknown.csv | 265 | WT | WT | IC50 | unknown |
| DEFINED\|L858R\|IC50\|cellular | potency_DEFINED_L858R_IC50_cellular.csv | 235 | DEFINED | L858R | IC50 | cellular |
| DEFINED\|L858R+T790M\|IC50\|unknown | potency_DEFINED_L858R+T790M_IC50_unknown.csv | 229 | DEFINED | L858R+T790M | IC50 | unknown |
| DEFINED\|L858R\|IC50\|biochemical | potency_DEFINED_L858R_IC50_biochemical.csv | 209 | DEFINED | L858R | IC50 | biochemical |
| UNANNOTATED\|UNANNOTATED\|KD\|biochemical | potency_UNANNOTATED_UNANNOTATED_KD_biochemical.csv | 199 | UNANNOTATED | UNANNOTATED | KD | biochemical |
| DEFINED\|C797S+L858R+T790M\|IC50\|cellular | potency_DEFINED_C797S+L858R+T790M_IC50_cellular.csv | 146 | DEFINED | C797S+L858R+T790M | IC50 | cellular |
| DEFINED\|Ex20ins\|IC50\|cellular | potency_DEFINED_Ex20ins_IC50_cellular.csv | 146 | DEFINED | Ex20ins | IC50 | cellular |
| UNANNOTATED\|UNANNOTATED\|KI\|biochemical | potency_UNANNOTATED_UNANNOTATED_KI_biochemical.csv | 121 | UNANNOTATED | UNANNOTATED | KI | biochemical |
| DEFINED\|C797S+Ex19del+T790M\|IC50\|biochemical | potency_DEFINED_C797S+Ex19del+T790M_IC50_biochemical.csv | 115 | DEFINED | C797S+Ex19del+T790M | IC50 | biochemical |
| DEFINED\|T790M\|IC50\|biochemical | potency_DEFINED_T790M_IC50_biochemical.csv | 106 | DEFINED | T790M | IC50 | biochemical |
| DEFINED\|Ex19del\|IC50\|cellular | potency_DEFINED_Ex19del_IC50_cellular.csv | 105 | DEFINED | Ex19del | IC50 | cellular |
| DEFINED\|L858R+T790M\|KI\|biochemical | potency_DEFINED_L858R+T790M_KI_biochemical.csv | 90 | DEFINED | L858R+T790M | KI | biochemical |
| DEFINED\|C797S+T790M\|IC50\|biochemical | potency_DEFINED_C797S+T790M_IC50_biochemical.csv | 86 | DEFINED | C797S+T790M | IC50 | biochemical |
| DEFINED\|L858R\|IC50\|unknown | potency_DEFINED_L858R_IC50_unknown.csv | 85 | DEFINED | L858R | IC50 | unknown |
| DEFINED\|L858R+T790M\|EC50\|cellular | potency_DEFINED_L858R+T790M_EC50_cellular.csv | 80 | DEFINED | L858R+T790M | EC50 | cellular |
| DEFINED\|Ex20ins\|IC50\|biochemical | potency_DEFINED_Ex20ins_IC50_biochemical.csv | 71 | DEFINED | Ex20ins | IC50 | biochemical |
| DEFINED\|Ex19del\|IC50\|biochemical | potency_DEFINED_Ex19del_IC50_biochemical.csv | 68 | DEFINED | Ex19del | IC50 | biochemical |
| WT\|WT\|EC50\|cellular | potency_WT_WT_EC50_cellular.csv | 66 | WT | WT | EC50 | cellular |
| DEFINED\|Ex19del+T790M\|IC50\|cellular | potency_DEFINED_Ex19del+T790M_IC50_cellular.csv | 64 | DEFINED | Ex19del+T790M | IC50 | cellular |
| UNANNOTATED\|UNANNOTATED\|EC50\|biochemical | potency_UNANNOTATED_UNANNOTATED_EC50_biochemical.csv | 56 | UNANNOTATED | UNANNOTATED | EC50 | biochemical |
| DEFINED\|Ex19del\|EC50\|cellular | potency_DEFINED_Ex19del_EC50_cellular.csv | 55 | DEFINED | Ex19del | EC50 | cellular |
| DEFINED\|T790M\|IC50\|cellular | potency_DEFINED_T790M_IC50_cellular.csv | 53 | DEFINED | T790M | IC50 | cellular |
| UNANNOTATED\|UNANNOTATED\|EC50\|cellular | potency_UNANNOTATED_UNANNOTATED_EC50_cellular.csv | 46 | UNANNOTATED | UNANNOTATED | EC50 | cellular |
| DEFINED\|C797S+L858R+T790M\|IC50\|unknown | potency_DEFINED_C797S+L858R+T790M_IC50_unknown.csv | 44 | DEFINED | C797S+L858R+T790M | IC50 | unknown |
| DEFINED\|C797S+L858R\|IC50\|cellular | potency_DEFINED_C797S+L858R_IC50_cellular.csv | 27 | DEFINED | C797S+L858R | IC50 | cellular |
| DEFINED\|T790M\|IC50\|unknown | potency_DEFINED_T790M_IC50_unknown.csv | 25 | DEFINED | T790M | IC50 | unknown |
| WT\|WT\|KI\|cellular | potency_WT_WT_KI_cellular.csv | 25 | WT | WT | KI | cellular |
| DEFINED\|C797S+Ex19del+T790M\|IC50\|cellular | potency_DEFINED_C797S+Ex19del+T790M_IC50_cellular.csv | 23 | DEFINED | C797S+Ex19del+T790M | IC50 | cellular |
| DEFINED\|C797S+T790M\|IC50\|cellular | potency_DEFINED_C797S+T790M_IC50_cellular.csv | 22 | DEFINED | C797S+T790M | IC50 | cellular |
| UNANNOTATED\|UNANNOTATED\|KD\|cellular | potency_UNANNOTATED_UNANNOTATED_KD_cellular.csv | 20 | UNANNOTATED | UNANNOTATED | KD | cellular |
| WT\|WT\|KD\|unknown | potency_WT_WT_KD_unknown.csv | 19 | WT | WT | KD | unknown |
| DEFINED\|Ex19del+T790M\|IC50\|biochemical | potency_DEFINED_Ex19del+T790M_IC50_biochemical.csv | 19 | DEFINED | Ex19del+T790M | IC50 | biochemical |

Showing first 40 of 74 rows.
Array rows written: 18639. Array SMILES parse exclusions: 0. Matrix file: `mtl_training_matrices.npz` if present.

## Candidate Pairs
Candidate mutant x unannotated-reference same-document/same-compound exact IC50 pairs: 3593. These are candidates only and were not added to the benchmark.

## Soft Cross-Checks
Exact IC50 rows from BindingDB-like/PubChem candidate sources found here: 0; earlier processing mentioned about 12,438 across two BindingDB candidate packs. Difference is expected if the named BindingDB packs are absent; see input manifest.
DEFINED genotype labels observed: 23: ['A750P', 'C797S', 'C797S+Ex19del+T790M', 'C797S+L858R', 'C797S+L858R+T790M', 'C797S+T790M', 'Ex19del', 'Ex19del+L858R', 'Ex19del+T790M', 'Ex20ins', 'Ex20ins+T790M', 'G719C', 'G719S', 'L858M+T790M', 'L858R', 'L858R+T790M', 'L861Q', 'P753S', 'S768I', 'T790M', 'T790M+C797S', 'T790M+C797S+L858R', 'T790M+L858R']. Earlier processing mentioned about 11 defined labels; this run emits all observed labels, not a cap.
Candidate rows inside benchmark documents by simple document-key check: 517; earlier processing mentioned 0. Differences reflect source availability and key resolution; no count was forced.

## Policy Choices And Limits
Exact-value task tables exclude non-exact relations, holdout overlaps, quarantined rows, ambiguous genotypes, unresolved identities, and duplicate non-keepers. Censored rows remain in `excluded_censored.csv`. Ki, Kd, EC50 and IC50 are separate tasks. Unknown assay format remains `unknown`; it is not merged with biochemical or cellular. Derived construct labels retain their raw construct signature and are not collapsed to clinical labels. No averaging or median collapsing was performed.
