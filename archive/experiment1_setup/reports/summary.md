# Experiment 1 Setup Summary

## Old Benchmark Protection Sets
Pair reference file found: `Data/00-egfr_capstone_data_package_v2/egfr_chembl37_wt_mutant_pairs_v3c.csv`. Split assignments used: `modeling_prep_v3/modeling_pairs_primary.csv` with columns `split`, document columns `document_chembl_id`, `mut_lab_document_chembl_id`, `ref_lab_document_chembl_id`, and compound columns `molecule_chembl_id`, `mut_lab_molecule_chembl_id`, `ref_lab_molecule_chembl_id`, plus canonical SMILES columns when present. Candidate split files found: `['modeling_prep_v1/split_assignment.csv', 'modeling_prep_v2/split_assignment.csv', 'modeling_prep_v3/split_assignment.csv']`.
Persisted old val/test protection docs: 26; compound identifiers: 333.
## Audit After AMBIGUOUS_PANEL Drop
Retained rows: 31298; retained tasks: 135; unique compounds: 13299. Previously unresolved rows bridged or minted from exact identity: 0; quarantined unresolved/conflicting rows: 0.
Per genotype_status counts:
| genotype_status | rows | distinct_compounds |
| --- | --- | --- |
| CONSTRUCT_ONLY | 1728 | 973 |
| MUTANT | 8273 | 4156 |
| MUTANT_CONSTRUCT | 2010 | 1497 |
| UNANNOTATED | 17157 | 9524 |
| WT | 2130 | 1667 |
Top compounds by row count:
| compound_group_key | rows | distinct_tasks |
| --- | --- | --- |
| CHEMBL:CHEMBL3353410 | 287 | 49 |
| CHEMBL:CHEMBL939 | 280 | 48 |
| CHEMBL:CHEMBL554 | 118 | 18 |
| CHEMBL:CHEMBL3545311 | 86 | 26 |
| CHEMBL:CHEMBL3545308 | 84 | 24 |
| CHEMBL:CHEMBL1229592 | 61 | 29 |
| CHEMBL:CHEMBL1204168CHEMBL29197 | 54 | 3 |
| CHEMBL:CHEMBL1873475 | 53 | 13 |
| CHEMBL:CHEMBL5815306 | 48 | 8 |
| CHEMBL:CHEMBL31965 | 44 | 12 |
| CHEMBL:CHEMBL24828 | 38 | 8 |
| CHEMBL:CHEMBL2110732 | 35 | 18 |
| CHEMBL:CHEMBL3545154 | 33 | 17 |
| CHEMBL:CHEMBL4642574 | 33 | 11 |
| CHEMBL:CHEMBL4517633 | 31 | 9 |
| CHEMBL:CHEMBL285063 | 29 | 8 |
| CHEMBL:CHEMBL607707 | 27 | 6 |
| CHEMBL:CHEMBL4457447 | 26 | 14 |
| CHEMBL:CHEMBL5195167 | 21 | 7 |
| CHEMBL:CHEMBL3787344 | 20 | 15 |
## Compound-Disjoint Split
Split counts:
| split | rows | compounds |
| --- | --- | --- |
| test | 3130 | 2379 |
| train | 25038 | 8955 |
| val | 3130 | 1965 |
Coverage tiers:
| tier | tasks |
| --- | --- |
| all_splits | 58 |
| train_only | 53 |
| train_plus_eval | 24 |
Coverage exceptions: 1. Per-task metrics are reportable only with at least 10 eval compounds. This split evaluates prediction for compounds not seen in training; the old 1,176/71/70 selectivity benchmark remains frozen and separate, including its known internal overlap.
Verification:
| check | result | detail |
| --- | --- | --- |
| compound_disjoint | PASS | max_splits_per_compound=1 |
| no_quarantined_rows_split | PASS | quarantine_overlap=0 |
| no_old_holdout_doc_overlap | PASS | overlap=[] |
| no_old_holdout_compound_overlap | PASS | overlap_count=0 |
| coverage_table_written | PASS | coverage_rows=135 tasks=135 exceptions=1 |
## Provisional Task Families
Family map rows: 135. Tasks with unambiguous structural_class from `Data/00-egfr_capstone_data_package_v2/robichaux_mutation_classes.csv`: 29. These families are reporting groups only, not structural classes and not model-head sharing.
| family | tasks |
| --- | --- |
| C797S_family | 4 |
| Ex20ins_family | 2 |
| L858R_family | 9 |
| T790M_family | 32 |
| UNANNOTATED_auxiliary | 12 |
| WT | 8 |
| construct | 51 |
| other_mutant | 17 |
torch missing - model code written, forward-pass smoke test not run: No module named 'torch'
## Smoke Test
smoke_test.py: PASS for numpy/split checks; torch forward/loss status: SKIPPED_TORCH. No real-data training was run.

## Proposed Defaults - User Can Change In Config
- Per-task-normalized masked loss: default, because it prevents the largest auxiliary tasks from drowning rare mutant tasks.
- Compound weighting on: default, because repeated measurements for a heavily assayed compound should not dominate the shared trunk.
- Coverage tiers 30/10: default, because tasks with fewer than 10 compounds cannot support meaningful compound-disjoint evaluation and tasks with 30+ compounds can usually cover train/val/test.
- Reporting threshold 10 eval compounds: default, because metrics on 1-2 compounds are not stable and are reported as insufficient coverage instead.
- Target split ratio 80/10/10 by rows: default diagnostic balance, subordinated to task coverage and compound grouping constraints.
- MLP trunk 2048->1024->512 with dropout 0.2: modest shared fingerprint baseline architecture; no hyperparameter search was run.

## Later Commands
- Training later, not run in this setup: `python code/train.py --data ../modeling_prep_mtl_20261108_204359 --splits splits/split_assignments.csv`
- One-time final test later, no retraining: `python code/train.py --eval-only --checkpoint checkpoints/best_val.pt --final-test`

## Framing Note
This is the baseline experiment setup, not the finished class-sharing project. The task heads are genotype/endpoint/assay-context potency heads, not structural-class heads. Structural-class evaluation and Ki/Km/ATP-direction questions remain open follow-ups.

## Blockers And Missing Packages
- `torch` is not installed in the current environment. Model code was written, but the torch forward-pass smoke test was skipped. No package installation was attempted.
- No ambiguous benchmark split source blocked the setup: `modeling_prep_v3/modeling_pairs_primary.csv` carried the 1,176/71/70 assignments and was used for authoritative old holdout protection.
- No unexpected array/drop counts blocked the setup: retained post-drop shape is 31,298 rows x 135 tasks.
