# Evaluation Config Experiment 1 Report

## Part 1 PASS/FAIL
| check                       | result   | detail                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
|:----------------------------|:---------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| original_array_shape        | PASS     | X=(31801, 2048); Y=(31801, 136); M=(31801, 136)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| retained_shape_after_drop   | PASS     | retained_X=(31298, 2048); retained_Y=(31298, 135); dropped_rows=503                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ambiguous_drop_exact        | PASS     | dropped={'MUTANT|AMBIGUOUS_PANEL|IC50|biochemical': 503}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| bijection_roundtrip         | PASS     | mapping_size=31298 retained_rows=31298                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| split_bijection_trace       | PASS     | [{"original_array_row_index": 0, "retained_position": 0, "split": "train", "task_key": "UNANNOTATED|UNANNOTATED|IC50|biochemical", "measurement_key": "chembl37:32260:IC50:1"}, {"original_array_row_index": 1, "retained_position": 1, "split": "train", "task_key": "UNANNOTATED|UNANNOTATED|IC50|cellular", "measurement_key": "chembl37:32263:IC50:1"}, {"original_array_row_index": 2, "retained_position": 2, "split": "train", "task_key": "UNANNOTATED|UNANNOTATED|IC50|cellular", "measurement_key": "chembl37:32265:IC50:1"}, {"original_array_row_index": 3, "retained_position": 3, "split": "train", "task_key": "UNANNOTATED|UNANNOTATED|IC50|biochemical", "measurement_key": "chembl37:32267:IC50:1"}, {"original_array_row_index": 4, "retained_position": 4, "split": "train", "task_key": "UNANNOTATED|UNANNOTATED|IC50|cellular", "measurement_key": "chembl37:32270:IC50:1"}] |
| mask_observed_no_nan        | PASS     | observed=31298; rows=31298                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| task_order_matches_manifest | PASS     | derived=135 manifest=135 schema=['task_key', 'task_file', 'genotype_status', 'genotype_label', 'endpoint', 'assay_format', 'row_count', 'new_task_idx']                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| masked_loss_nan_safe        | PASS     | torch.where=True; Y_times_M_pattern=False; per_task_normalized=True; compound_weighting_comment=True                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |

## Discovered Paths And Schema
- Experiment setup directory: `experiment1_setup/`
- Original prepared arrays: `modeling_prep_mtl_20261108_204359/mtl_training_matrices.npz`
- Split assignments: `experiment1_setup/splits/split_assignments.csv`; `array_row_index` refers to original 31,801-row array indices.
- Retained task manifest: `experiment1_setup/reports/retained_task_manifest.csv`; columns include `task_key, task_file, genotype_status, genotype_label, endpoint, assay_format, row_count, new_task_idx`.
- Index map recovered deterministically from the ambiguous-task drop mask and saved to `index_map.npz`.

## Population Counts
| population   |   tasks |   val_reportable |   test_reportable |
|:-------------|--------:|-----------------:|------------------:|
| auxiliary    |      12 |               11 |                10 |
| construct    |      51 |               27 |                21 |
| primary      |      64 |               34 |                24 |
| wt_arm       |       8 |                6 |                 4 |

Primary tasks reportable on val: `34`.

## Fixture Tests
| fixture          | result   | detail                                             |
|:-----------------|:---------|:---------------------------------------------------|
| bijection        | PASS     | {0: 0, 2: 1, 3: 2}                                 |
| nan_safe_loss    | PASS     | loss=2.0; Y_times_M_is_nan=True                    |
| torch_loss       | SKIPPED  | No module named 'torch'                            |
| missing_coverage | PASS     | primary val reportable tasks=0 => MISSING_COVERAGE |

## Environment Diagnostic
- python_executable: `/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python`
- python_version: `3.11.5 (main, Sep 11 2023, 08:31:25) [Clang 14.0.6 ]`
- platform: `macOS-15.3.1-arm64-arm-64bit`
- machine: `arm64`
- active_virtualenv: ``
- prefix: `/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv`
- pip_available: `True`
- pip_version: `pip 26.3 from /Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/lib/python3.11/site-packages/pip (python 3.11)`
- note: `No packages were installed. This diagnostic is for choosing the correct official torch build later.`

## Files Created
- `alignment_checks.csv`
- `build_eval_config.py`
- `env_diagnostic.py`
- `environment_diagnostic.json`
- `eval_config.json`
- `eval_runner.py`
- `fixture_test_results.csv`
- `fixture_tests.py`
- `index_map.npz`
- `population_counts.csv`
- `population_task_membership.csv`
- `row_trace_examples.csv`
- `verify_alignment.py`
- `walkthrough.md`

## Assumptions / UNKNOWN
- No separate pre-existing index-map file was found; mapping was recovered from the original mask and ambiguous-task drop deterministically.
- Data-package documentation for the new `pActivity` column was not found; the formula was verified from the prepared output convention and row values, so package-doc provenance is marked UNKNOWN in the walkthrough.
- Torch is missing; torch forward-pass fixture was skipped. No installation was attempted.
