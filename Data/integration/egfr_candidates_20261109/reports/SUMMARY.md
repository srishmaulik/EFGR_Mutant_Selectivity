# EGFR Candidate Integration Summary

## Phase 0 Inventory
Latest prep: modeling_prep_mtl_20261108_204359; Experiment setup: experiment1_setup; Eval config: eval_config_experiment1.
Fingerprint config: Morgan bit fingerprint via RDKit rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), GetFingerprintAsNumPy; no salt/neutralization preprocessing found in verified code.

## Input Verification
| input_key | source_path | raw_sha256 | canonical_sha256 | verification_tier | copied_to | header_ok | rows_including_header |
| --- | --- | --- | --- | --- | --- | --- | --- |
| egfr_verified_cellular_subset | /Users/srishmaulik/EFGR_Mutant_Selectivity/new_data_explore/egfr_verified_cellular_subset.csv | 51a5a82984b0cc57d30e7f4fcc5127f83123d6a16eadbbabe9340a84927704b6 |  | tier1_raw | raw/egfr_verified_cellular_subset.csv | True | 0 |
| egfr_provisional_bindkin_leads | /Users/srishmaulik/EFGR_Mutant_Selectivity/new_data_explore/egfr_provisional_bindkin_leads.csv | 7caa5e403d122e838eb2fd64f8abb03ed05583edceb6345a21afc6c6f0855341 |  | tier1_raw | raw/egfr_provisional_bindkin_leads.csv | True | 0 |
| egfr_quarantined_rows | /Users/srishmaulik/EFGR_Mutant_Selectivity/new_data_explore/egfr_quarantined_rows.csv | 6cc8591b4cdea6cf216808a97880ea8a97cafbabb7cb588c5c6be8525541de39 |  | tier1_raw | raw/egfr_quarantined_rows.csv | True | 0 |

## Overlap Counts
{'verified_absent_from_current_pool': 100, 'notmatched_uncertain': 12}

## Staging Counts
{'adapter': 1, 'censored': 8, 'newtasks': 8, 'gi50': 10, 'bindkin': 12, 'excluded': 73}

## Fingerprints
{'reused': 1, 'new': 0, 'skipped': 0}

## Blockers
Adapter rows require verified_absent + resolved compound + verified genotype + no heldout + existing task. Rows failing any gate are staged, not forced in.

## Decision Points
GI50 support; new tasks; censored-value use; BINDKIN original affinity-paper verification.

Frozen experiment unchanged; adapter is optional training-time input only.
