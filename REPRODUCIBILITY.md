# EGFR Mutant-Selectivity: reproducibility notes

This is the long technical companion to [README.md](README.md). Start with the README.

**Anisha Jaiswal and Srish Maulik**

Predicting experimental EGFR inhibitor potency and mutant-versus-wild-type selectivity using molecular representations and curated mutation groups.

> **Reproduction status:** this repository contains the primary PyTorch source and configuration/result ledgers, but a fresh clone is not a self-contained reproduction package. Prepared data, Uni-Mol caches, model checkpoints and some diagnostic scripts are local/ignored. The separate H3 paired-training experiment also has unresolved local provenance. This guide identifies those dependencies rather than implying that every result can be regenerated immediately.
>
> This guide is based on the AI203 repository audit and subsequent baseline-file cleanup. Paths describe that audited layout. Commands marked **source-confirm before execution** identify audited entry points, not a newly tested end-to-end installation. Some scripts have fixed output paths and append to reports: preserve existing artifacts before rerunning them.

## Contents

- [Start here](#start-here)
- [Scientific questions and experimental tracks](#scientific-questions-and-experimental-tracks)
- [Repository map](#repository-map)
- [Read the implementation in this order](#read-the-implementation-in-this-order)
- [Model and training concepts](#model-and-training-concepts)
- [Environment and preflight](#environment-and-preflight)
- [Required inputs and local artifacts](#required-inputs-and-local-artifacts)
- [Primary H1 reproduction workflow](#primary-h1-reproduction-workflow)
- [Grouping controls](#grouping-controls)
- [Cross-validation and diagnostics](#cross-validation-and-diagnostics)
- [H3 data preparation and separate paired-training experiment](#h3-data-preparation-and-separate-paired-training-experiment)
- [Tests](#tests)
- [Expected results and interpretation](#expected-results-and-interpretation)
- [Troubleshooting and limitations](#troubleshooting-and-limitations)
- [Historical work and maintenance](#historical-work-and-maintenance)

## Start here

| Goal | Read first |
|---|---|
| Understand the recorded experiments and exclusions | [h1_cv_and_test.md](h1_cv_and_test.md) |
| Understand model architecture | [nn_models.py](h3_selectivity/models/nn_models.py), [nn_models_unimol.py](h3_selectivity/models/nn_models_unimol.py) |
| Understand features and preprocessing | [features.py](h3_selectivity/models/features.py), [features_unimol.py](h3_selectivity/models/features_unimol.py) |
| Identify selected M06/U10 recipes | [h1_search_v2.csv](h3_selectivity/outputs/models/h1_embeddings/h1_search_v2.csv) |
| Inspect ensemble reference scores | [h1_ensemble.csv](h3_selectivity/outputs/models/h1_embeddings/h1_ensemble.csv) |
| Understand final checkpoint reconstruction | [prepare_h1_final_stage3_ensembles.py](h3_selectivity/models/prepare_h1_final_stage3_ensembles.py) |
| Understand final test inference | [run_h1_final_test_eval.py](h3_selectivity/models/run_h1_final_test_eval.py) |
| Understand the 730-row random comparison | [run_h1_random_common_subset_test.py](h3_selectivity/models/run_h1_random_common_subset_test.py) |
| Understand historical tuning | [H1_SEARCH_V2_SUMMARY.md](h3_selectivity/models/H1_SEARCH_V2_SUMMARY.md) |

The audit did not identify a verified final report/poster path in the checkout. Consult the submitted deliverables separately; do not treat this results log as the submitted PDF.

## Scientific questions and experimental tracks

**H1 — potency prediction.** Predict a compound's measured potency in an EGFR mutation and assay context. Compare molecular representations and test whether curated Robichaux grouping improves predictions relative to exon or random grouping.

**H3 — selectivity.** Model the mutant-minus-WT difference, defined as mutant pIC50 minus WT pIC50. Positive differences indicate greater measured potency against the mutant under the paired measurement definition.

Do not combine the following tracks as if they used identical data or models:

| Track | Model/settings | Evaluation population |
|---|---|---|
| Selected PyTorch potency predictors | M06 Morgan, U10 frozen Uni-Mol; ten seeds per recipe; fixed 50/50 blend | Reported main validation: 1,002 rows; main test: 734 rows, 69 papers |
| Reference grouping controls | U01/M01 reference recipes; five seeds; genotype embeddings disabled | Original Robichaux/exon test: 734 rows |
| Exploratory random/exon/Robichaux comparison | Same reference control family; common supported rows | 730 test rows, 68 papers; four unsupported-genotype rows excluded |
| Training-only grouped CV | Five outer paper-grouped folds; fresh models and inner early-stopping subsets | Original training partition only; 55 OOF rows excluded in recorded run |
| Train-dev / added-decay diagnostics | Three seeds; reduced fitting set | Fit 5,669; train-dev 1,001; capped validation 733 |
| Separate H3 paired-training experiment | Starting model and exact local implementation unresolved | Reported 1,106/251/208 train/validation/test pairs |
| PyTorch subtraction-only H3 evaluation | Selected H1 ensembles applied to paired rows | 196 matched test pairs; not the separate 208-pair experiment |

The primary PyTorch split is paper-held-out and permits some compound overlap. Do not describe it as the same compound-restricted, class-balanced split used in supporting experiments.

## Repository map

| Path | Purpose / status |
|---|---|
| `h3_selectivity/models/` | **Primary PyTorch H1/H3 code.** The directory name does not mean all code is H3. |
| `h3_selectivity/models/tests/` | Model/data/feature/metric toy tests. |
| `h3_selectivity/selectivity_builder.py` | Shared selectivity-pair construction library. |
| `h3_selectivity/build_delta_pic50.py` and report scripts | Pair-building and coverage/split/mapping checks. |
| `h3_selectivity/data_checks/` | Data validation and similarity-related checks. |
| `h3_selectivity/new_data/` | Additional literature-data preparation; not automatically part of the submitted frozen evaluation. |
| `h1_real_data/` | Frozen split resources and split-generation code. Do not infer that every historical PCA script is present here. |
| `egfr_clean/genotype_to_class.csv` | Curated mutation-class mapping. |
| `batch2_curation_tools/` | Catalog validation and comparability-rule tooling. |
| `h3_selectivity/outputs/models/h1_embeddings/` | Mixed configuration ledgers, reports, local inputs and generated artifacts; inspect tracking status per file. |
| `h3_selectivity/outputs/models_run1/` | Ignored final checkpoints, predictions, CV and diagnostic artifacts. Some diagnostic source scripts also live here. |
| `Data/` | Raw/source data packages; generally ignored, although some files may already be tracked. |
| `modeling_prep_mtl_20261108_204359 2/` | Active prepared-data snapshot, including `measurements_genotype_named.csv`; local/ignored. |
| `modeling_prep_mtl_20261108_204359/` | Reference snapshot; code intentionally checks duplicate measurement copies. |
| `m0_baseline/`, `m1_baseline/`, `m3_class_aware/` | Supporting architecture ladder; historical documentation describes synthetic-fixture verification. Not the final M06/U10 workflow. |
| `fingerpprint_model.py` | Historical M2 shared-MLP script; spelling is intentional here because it matches the audited filename. |
| `archive/` | Historical work. Some legacy scripts still reference historical layouts; not a deletion list. |
| `archive/early_delta_baseline/` | Archived early baseline source and recorded output. |
| `h1_cv_and_test.md` | Detailed experiment record, audit, diagnostics and exploratory follow-ups. |

## Read the implementation in this order

### Core model and data flow

1. **`h3_selectivity/models/config.py`** — central paths, class ordering and dataset assumptions. Check this before running anything on another machine.
2. **`data_h1.py` and `data.py`** — H1 loading, endpoint/filtering behavior and assay categories. Inspect actual filters rather than assuming every affinity endpoint is pIC50.
3. **`features.py`** — Morgan fingerprints, descriptor extraction and descriptor scaling.
4. **`features_unimol.py`** — cached Uni-Mol features and downstream feature handling.
5. **`nn_data_h1.py` and `nn_data.py`** — tensors, category IDs and batching interfaces.
6. **`nn_models.py` and `nn_models_unimol.py`** — encoders, shared head, genotype embedding and group-selected readout.
7. **`train.py`** — optimizer groups, losses, early stopping and best-weight restoration.
8. **`metrics.py`** — metrics and paper-bootstrap implementations.
9. **`groupings.py`** — Robichaux/exon/random-related grouping behavior and gate ordering.

### Experiment orchestration

| File | Why read it |
|---|---|
| `tune_h1_v2.py` | Feature preparation and model-building helpers reused by later scripts; also historical search logic. |
| `tune_h1_ens.py` | Ensemble-related historical logic and helpers. |
| `tune_h1_arms.py`, `tune_h1_arms2.py` | Reference grouping experiments and group-map construction. |
| `prepare_h1_final_stage2_cache.py` | Label-free Uni-Mol cache reproducibility check and extension. |
| `prepare_h1_final_stage3_ensembles.py` | Reconstruct fixed final recipes and save best checkpoints/preprocessing. |
| `prepare_h1_final_stage4_validation_check.py` | Compare reconstructed validation predictions against saved references. |
| `run_h1_final_test_eval.py` | Final ensemble inference, unseen-genotype handling and evaluation outputs. |
| `run_h1_random_noclass_control_test.py` | Random-control reconstruction and validation parity; records no-class unavailability. |
| `run_h1_random_common_subset_test.py` | Common-subset selection, random/reference comparison and paired bootstrap. |
| `run_h1_cv_part_a.py` | Five-fold grouped CV inside original training data. |
| `run_step3.py` | Local H3 model workflow; not verified as the source of the separate 208-pair report table. |

Some experiment scripts import tuning scripts as libraries. Preserve these dependencies when reorganizing code. Do not import orchestration modules casually: inspect their main guards and side effects first.

## Model and training concepts

The molecular route is a Morgan fingerprint or a cached frozen Uni-Mol representation. A trainable downstream encoder combines molecular features with seven physicochemical descriptors. Its drug embedding is concatenated with assay indicators and, in the `class_delta` configuration, a learned genotype embedding. A shared MLP produces group-specific linear outputs; the supplied group index selects the potency output.

The class is supplied, not predicted. Genotype embeddings are learned lookup-table features, not protein-structure encoders. In final inference, the approved unknown-genotype path uses an established class gate with zero genotype contribution. It does not infer a class for an arbitrary new mutation.

M06 and U10 are configuration identifiers, not epochs or seed numbers. Read their full recipes from `h1_search_v2.csv` and saved checkpoint metadata, not constructor defaults. Final ensembles use seeds 10 through 19. Predictions are averaged within each representation, then the two ensemble predictions are blended equally. Metrics are computed after prediction averaging.

Numerical scalers in Stage 3 are fitted on training data. The audit found category maps constructed from train plus validation; do not describe all preprocessing indiscriminately as training-only. Preserve historical behavior when reproducing recorded results.

## Environment and preflight

### Existing working environment

Run commands from the repository root and use one interpreter consistently:

```bash
pwd
git branch --show-current
git status --short
.venv/bin/python --version
.venv/bin/python -m pip --version
.venv/bin/python -c "import sys; print(sys.executable)"
.venv/bin/python -c "import numpy, pandas, torch; from rdkit import Chem; print('Core imports OK')"
.venv/bin/python -c "import unimol_tools; print(unimol_tools.__file__)"
```

These are environment checks, not model execution. A missing Uni-Mol import blocks cache regeneration, but may not block Morgan-only work.

### New environment

The audit did not establish a complete pinned dependency file. Therefore an exact fresh-environment installation command cannot be guaranteed here. General environment creation is:

```bash
python3 -m venv .venv
```

Do not overwrite an existing working environment. Obtain the tested package versions before attempting numerical reproduction. Local `env_before_*` / `env_after_*` snapshots may help reconstruct versions, but are not automatically a curated lockfile.

Known package families include NumPy, pandas, PyTorch, RDKit and Uni-Mol tooling. Plotting, tests, spreadsheet/PDF ingestion and historical scripts may require additional dependencies. Install only from a verified environment specification rather than assuming the newest versions reproduce the original run.

**Portability warning:** the audit found absolute interpreter paths in `tune_h1_v2.py`, `prepare_h1_final_stage3_ensembles.py` and `run_h1_cv_part_a.py`. Inspect and resolve machine-specific launch assumptions before execution. Using `.venv/bin/python` at the shell does not automatically repair absolute paths inside a script.

## Required inputs and local artifacts

| Input/artifact | Audited location | Availability / role |
|---|---|---|
| Active measurements | `modeling_prep_mtl_20261108_204359 2/measurements_genotype_named.csv` | Committed on this branch; required prepared data. |
| Reference measurements | Corresponding no-space snapshot directory | Intentionally compared by pair-builder checks; do not delete as an apparent duplicate. |
| Frozen splits | `h1_real_data/split_assignments.csv`, `h1_real_data/row_splits.csv` | Tracked anchors; preserve identity. |
| Mutation map | `egfr_clean/genotype_to_class.csv` | Tracked anchor; class order and mapping affect predictions. |
| Selected recipes | `h3_selectivity/outputs/models/h1_embeddings/h1_search_v2.csv` | Tracked configuration ledger. |
| Ensemble references | `h3_selectivity/outputs/models/h1_embeddings/h1_ensemble.csv` | Tracked validation result ledger. |
| Prepared H1 training rows | `h3_selectivity/outputs/models/h1_embeddings/h1_train_final.csv` | Present locally but untracked at audit. |
| Prepared H1 test rows | `h3_selectivity/outputs/models/h1_embeddings/h1_test_final_capped_15pct.csv` | Present locally but untracked at audit. |
| H3 single-row input | `h3_selectivity/outputs/models/h1_embeddings/h3_test_unpivoted_exact.csv` | Present locally but untracked at audit. |
| Validation row artifact | `h3_selectivity/outputs/models/h1_embeddings/training_reports/val_rows.csv` | Required by validation-check workflow; untracked at audit. |
| Original safe Uni-Mol cache | `h3_selectivity/outputs/models/h1_embeddings/unimol/unimol_cls_safe.npz` | Local/ignored. |
| Extended Uni-Mol cache | `h3_selectivity/outputs/models_run1/h1_final_prep/unimol_cls_safe_extended_test_label_free.npz` | Local/ignored; final test molecule coverage. |
| Final ensemble checkpoints | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/` | Local/ignored; 20 fitted models and preprocessing. |
| Reference grouping artifacts | `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/` | Local/ignored; reference predictions/checkpoints. |
| Random-control artifacts | `h3_selectivity/outputs/models_run1/h1_random_noclass_control_test/` | Local/ignored; reconstructed controls. |

A fresh clone may lack these files. If a required input is absent, obtain the original artifact or establish its exact generation procedure; do not silently substitute a similarly named dataset.

### Uni-Mol provenance recorded during the project

The project recorded `unimol_tools==0.1.6`, `UniMolRepr(data_type="molecule", remove_hs=False, use_cuda=False)`, and extraction from `cls_repr`. The cached molecular vector has 512 dimensions. The local pretrained file was `mol_pre_all_h_220816.pt` under the installed package's `weights/` directory.

| Artifact | Recorded SHA256 |
|---|---|
| Pretrained checkpoint | `7f5f14bb28bf479a0b8f38ebab4bb9d7ae867383f14c4d694d056500fa3446a7` |
| Original safe cache | `6ad2d40a83c4dc8d34f843fead65b854027162881e37af9cc0c2cb217c20b37c` |
| Extended cache | `eaf3fa6e059c068a7ad38e17ddc39be9187cf0dd169ffc0240bbf52b44c31fbe` |

The original cache contained 4,016 molecules; the extended cache contained 4,437. The recorded 20-molecule re-embedding check had maximum absolute difference 0.0. These are historical recorded values, not a new verification of the current filesystem. Exact conformer-generation details must be read from the original featurization implementation/package settings; they are not fully specified by the class name alone.

## Primary H1 reproduction workflow

### Choose the appropriate route

**Inspect results only:** read `h1_cv_and_test.md`, `H1_SEARCH_V2_SUMMARY.md`, `h1_search_v2.csv` and `h1_ensemble.csv`. This requires no training.

**Re-score saved models:** requires original prepared inputs, complete saved preprocessing/maps, the extended cache and Stage 3 checkpoints. It does not require retraining if all artifacts are present.

**Reconstruct missing models:** requires training/validation inputs, selected configuration ledger, cache and compatible environment. It runs 20 training fits and must pass validation reproduction before test scoring.

### Stage 2 — cache preparation

Read `prepare_h1_final_stage2_cache.py`. Its role is to check cached representations and extend molecular coverage without using test potency labels. Preserve the original safe cache and use the recorded new cache path.

**Source-confirm before execution:** inspect its local weight/cache paths, molecule selection, output handling and main guard. Cache generation is computational work and may require RDKit/Uni-Mol resources. Do not allow an unintended download or overwrite.

### Stage 3 — fixed ensemble reconstruction

Read `prepare_h1_final_stage3_ensembles.py`, especially its config/seed constants, scaler fitting, category-map construction and checkpoint save block. It uses `tune_h1_v2.py` helpers and the selected ledger recipes.

The expected product is 20 best-validation checkpoints: ten M06 and ten U10, plus saved preprocessing, maps, metadata and validation predictions. Restore best-validation weights, not merely the last epoch.

**Source-confirm before execution:** the audited entry point is this module; its exact runtime assumptions must be checked before using:

```bash
# TRAINING: may write/append artifacts; inspect script first.
.venv/bin/python -m h3_selectivity.models.prepare_h1_final_stage3_ensembles
```

Do not rerun historical tuning scripts merely to reconstruct the fixed final models.

### Stage 4 — validation reproduction gate

The project previously invoked:

```bash
# VALIDATION CHECK: reads saved artifacts and may append report output.
.venv/bin/python -m h3_selectivity.models.prepare_h1_final_stage4_validation_check
```

Compare MAE and MSE with the matching rows in `h1_ensemble.csv`. The recorded tolerance was 0.001 per metric. Original reconstruction reproduced the reference scores to approximately numerical precision.

| Predictor | Reference validation MAE | Reference validation MSE |
|---|---:|---:|
| U10 | 0.7811712561 | 1.0630050662 |
| M06 | 0.7961347449 | 1.1024761203 |
| Fixed 50/50 blend | 0.7670379129 | 1.0195799845 |

Stop and diagnose missing inputs, preprocessing or numerical mismatch before test evaluation. Do not tune settings to force agreement.

### Final test evaluation

Read `run_h1_final_test_eval.py` before running it. It reconstructs models through current model-building APIs and depends on fixed checkpoint/cache layouts.

The project previously invoked this module:

```bash
# TEST INFERENCE: requires saved models/preprocessing/cache.
# May write predictions and append report sections; inspect first.
.venv/bin/python -m h3_selectivity.models.run_h1_final_test_eval
```

Expected original coverage: 734 H1 test rows; 456 H3 exact single rows; 196 matched H3 mutant-WT pairs. The test-only genotype `Ex19del+L858R+T790M` uses its established frozen `T790M-like-3S` class gate with zero genotype contribution. Do not invent random-map assignments for it.

Outputs are under:

```text
h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/
    h1_test_predictions.csv
    h3_test_single_row_predictions.csv
    h3_test_pair_predictions.csv
    final_test_eval_summary.json
```

These are local/ignored outputs. Preserve the original evaluation record; a rerun is a reproduction, not a new independent test set.

## Grouping controls

### Reference Robichaux versus exon

Read `tune_h1_arms.py`, `tune_h1_arms2.py` and `groupings.py`. The original reference comparison uses U01/M01 and model seeds 10-14, with genotype embeddings disabled. This differs from the tuned M06/U10 ensemble recipes.

Reconstructed reference artifacts are under `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/`. The audit did not establish a standalone reconstruction entry point for every reference artifact. Do not assume `tune_h1_arms2.py` alone recreates the complete saved test-evaluation layout.

### Random controls

Read `run_h1_random_noclass_control_test.py`. It reconstructs the original random maps (assignment seeds 0/1/2), trains five model seeds per condition and verifies validation reproduction. Original full-test scoring stopped because four rows had a genotype absent from the original random maps.

The name includes `noclass`, but the run did **not** produce a matching pooled one-output no-class control. A global grouping with WT kept separate is not equivalent to a fully pooled one-output model.

### Common supported subset

Read `run_h1_random_common_subset_test.py`. It selects rows supported by all original random maps using map coverage, not labels or errors, then compares all grouping conditions on identical rows.

Expected subset: **730 rows from 68 papers**, excluding four `Ex19del+L858R+T790M` rows. Five seed predictions are averaged within each random assignment; the combined-random predictor additionally averages predictions across assignments before scoring.

Audited entry points, **source-confirm before execution**:

```bash
# RANDOM CONTROL RECONSTRUCTION: may train if checkpoints are absent.
.venv/bin/python -m h3_selectivity.models.run_h1_random_noclass_control_test

# COMMON-SUBSET EVALUATION: requires random/reference artifacts.
.venv/bin/python -m h3_selectivity.models.run_h1_random_common_subset_test
```

Outputs are under `h3_selectivity/outputs/models_run1/h1_random_common_subset_test/`. These include subset IDs, exclusions, predictions and `h1_random_common_subset_summary.json`.

Paired paper bootstraps use 2,000 draws, seed 0, and fixed predictions. Positive control-minus-Robichaux MAE differences favor Robichaux. Do not compare a 730-row random score against a 734-row reference score.

## Cross-validation and diagnostics

### Five-fold paper-grouped CV

Read `run_h1_cv_part_a.py`. This uses the original training partition only, with five outer paper-grouped folds and paper-disjoint inner early-stopping subsets. It trains fresh fixed U10/M06 models with seeds 10-19. Original validation/test are not the outer folds.

```bash
# TRAINING: 5 folds x 2 representations x 10 seeds = 100 fits.
# Source-confirm paths/interpreter assumptions before running.
.venv/bin/python -m h3_selectivity.models.run_h1_cv_part_a
```

Recorded pooled OOF MAE: U10 0.901606, M06 0.871196, blend 0.866173. **Coverage is incomplete:** 55 S768I/PACC rows in fold 4 were excluded because the genotype was absent from the fold-fitting map. Do not present these as complete-coverage CV results. Outputs are under `h3_selectivity/outputs/models_run1/h1_cv_part_a/`.

### Train-dev and added-decay diagnostics

The audit found these scripts inside an ignored artifact directory, not the normal tracked source area:

```text
h3_selectivity/outputs/models_run1/h1_train_dev_diag/run_h1_train_dev_diag.py
h3_selectivity/outputs/models_run1/h1_train_dev_diag/run_h1_train_dev_reg_compare.py
```

They are not guaranteed to exist in a fresh clone. Preserve and obtain the original scripts and split artifacts before trying to reproduce these diagnostics. Do not silently recreate a different random split.

The recorded fit/train-dev counts are 5,669/1,001, with a separate capped validation population of 733. Train-dev shares papers and compounds with fitting data; it is not paper-held-out CV. The regularization comparison changes added head/genotype weight decay while preserving the diagnostic setup.

### Failure analysis

No standalone tracked failure-analysis entry point was identified. The analysis consumes saved final-test predictions and writes under `h3_selectivity/outputs/models_run1/h1_failure_analysis_post_test/`. Read the corresponding sections of `h1_cv_and_test.md` for definitions, populations and caveats. A new implementation would need to reproduce those definitions; the presence of saved tables alone is not an executable reproduction route.

## H3 data preparation and separate paired-training experiment

### Local pair-building code

Read these files in order:

1. `h3_selectivity/selectivity_builder.py` — shared pair-building logic and data assumptions.
2. `h3_selectivity/build_delta_pic50.py` — pair-generation entry point.
3. `h3_selectivity/coverage_report.py` — coverage reporting.
4. `h3_selectivity/mapping_sensitivity.py` — mapping sensitivity.
5. `h3_selectivity/join_split_report.py` — split join/count reporting.
6. `h3_selectivity/models/run_step3.py` — local paired-model workflow.

Top-level H3 scripts use sibling imports such as `import selectivity_builder`. Check their working-directory assumptions before execution. The audited workflow historically runs them inside `h3_selectivity/`; from the root, a subshell preserves that context:

```bash
# DATA GENERATION / REPORTS: inspect inputs and overwrite behavior first.
(cd h3_selectivity && ../.venv/bin/python build_delta_pic50.py)
(cd h3_selectivity && ../.venv/bin/python coverage_report.py)
(cd h3_selectivity && ../.venv/bin/python mapping_sensitivity.py)
(cd h3_selectivity && ../.venv/bin/python join_split_report.py)
```

Do not rerun these against changed data and assume the submitted frozen splits remain comparable.

### Important unresolved provenance

The separate report table with **1,106/251/208 pairs**, inference-only test MSE **0.790** and fine-tuned test MSE **0.776**, has not been matched to an exact local script/configuration and pair-ID set.

The audit instead identified local exact-pair counts of 1,167/264/225 for one workflow. Another filter produced 1,102/258/208. Matching the test count alone does not establish the same experiment. The 196-pair PyTorch subtraction evaluation is also different.

To reproduce the separate table, obtain its exact starting model, implementation, pair IDs, filters, hyperparameters and saved predictions from the experiment owner. Do not substitute a different dataset or calculate a baseline from mismatched training pairs.

## Tests

The audit identified the following lightweight test sources:

| Test file | Scope |
|---|---|
| `h3_selectivity/tests/test_selectivity_builder.py` | Pair/censor/exclusion logic on toy data |
| `h3_selectivity/data_checks/tests/test_data_checks.py` | Data-check and similarity logic |
| `h3_selectivity/models/tests/test_data.py` | Assay categories |
| `h3_selectivity/models/tests/test_features.py` | Descriptor/scaler behavior |
| `h3_selectivity/models/tests/test_metrics.py` | Metrics/bootstrap toy behavior |
| `h3_selectivity/models/tests/test_baselines.py` | Baseline fallback logic |
| `h3_selectivity/new_data/test_new_literature_dataset.py` | New-data parsing/gating |
| `batch2_curation_tools/task1_catalog_validator/test_catalog_validator.py` | Catalog validation |
| `batch2_curation_tools/task2_comparability_rules/test_comparability.py` | Comparability rules |

If pytest is installed and the files use a compatible test style, targeted invocations from the root are:

```bash
# TESTS ONLY; these commands have not been newly executed for this guide.
.venv/bin/python -m pytest h3_selectivity/models/tests/test_data.py h3_selectivity/models/tests/test_features.py h3_selectivity/models/tests/test_metrics.py h3_selectivity/models/tests/test_baselines.py
.venv/bin/python -m pytest h3_selectivity/tests/test_selectivity_builder.py h3_selectivity/data_checks/tests/test_data_checks.py
```

Inspect remaining test modules for their intended runner and prerequisites. Do not run a repository-wide test discovery indiscriminately: historical scripts may have side effects or unrelated dependencies. The audit also identified `h3_selectivity.models.data.verify_frozen_files()` as a hash/path check; inspect its current signature and required inputs before invoking it.

## Expected results and interpretation

### Selected H1 predictors: original main test

| Predictor | Validation MAE | Test MAE | Test MSE | Test Pearson r |
|---|---:|---:|---:|---:|
| Training-mean predictor | 0.961 | 0.940 | 1.292 | Undefined |
| Morgan M06 | 0.796 | 0.801 | 1.000 | 0.482 |
| Frozen Uni-Mol U10 | 0.781 | 0.853 | 1.201 | 0.382 |
| Fixed 50/50 blend | 0.767 | 0.805 | 1.037 | 0.468 |

The blend was selected on validation. Morgan scored best numerically on test; do not retrospectively describe Morgan as the original validation-selected predictor. The blend reduced test MAE by approximately 14% relative to the mean baseline.

### Exploratory grouping comparison: common 730-row subset

| Representation | Robichaux MAE | Exon MAE | Combined-random MAE |
|---|---:|---:|---:|
| Morgan | 0.820200 | 0.857327 | 0.829677 |
| Frozen Uni-Mol | 0.851289 | 0.887538 | 0.863159 |

| Representation | Difference | MAE difference | Paired paper-bootstrap 95% interval |
|---|---|---:|---|
| Morgan | Random minus Robichaux | 0.009476 | [-0.012631, 0.033475] |
| Morgan | Exon minus Robichaux | 0.037127 | [-0.002803, 0.086243] |
| Uni-Mol | Random minus Robichaux | 0.011871 | [-0.011364, 0.035582] |
| Uni-Mol | Exon minus Robichaux | 0.036249 | [-0.004677, 0.077191] |

Robichaux has lower observed error, but all intervals include zero. These post-primary-test analyses do not establish a statistically clear grouping advantage. No matching pooled no-class PyTorch score was produced.

### Failure-analysis highlights

Recorded analyses found substantial paper-associated error, WT underprediction and a seen/unseen compound error gap that narrowed within papers containing both categories. These are descriptive diagnostics, not causal proof that assay conditions caused the errors. Per-paper residual centering uses measured labels and is not an available correction for a new paper.

## Troubleshooting and limitations

| Symptom | Check |
|---|---|
| Package imports fail despite previous successful runs | Confirm `.venv/bin/python`, not another conda/Homebrew interpreter. |
| A module starts another Python executable | Inspect hard-coded interpreter constants in orchestration scripts. |
| Prepared dataset is missing | Required snapshots are ignored; a clone may not include them. Obtain exact original inputs. |
| A path with `204359 2` fails | Preserve the space and quote shell paths. Do not rename snapshots without updating checks. |
| Uni-Mol cache cannot load with `allow_pickle=False` | Use the safe cache; do not enable pickle indiscriminately. |
| Missing test molecule embedding | Check extended-cache coverage; do not silently omit rows. |
| Unknown genotype | Distinguish established class fallback from absent random-map support. Do not invent a random assignment after seeing results. |
| Validation scores differ | Verify exact recipe, seed list, preprocessing, maps, row IDs, cache and checkpoint restoration. |
| Validation counts are 733 versus 1,002 | These populations occur in different workflows; trace filtering/capping and report denominators. |
| H3 test counts are 196, 208 or 225 | Different populations; identify pair IDs and filters before comparison. |
| CV looks worse than validation | Different training sizes, paper folds and coverage; do not interpret as the same benchmark. |
| A README link works locally but not on GitHub | Target may be untracked/ignored or not committed on that branch. |
| Results appear twice in the audit log | Some runners append report sections; preserve historical sections and distinguish reruns. |

The main PyTorch test population contains no PACC rows according to the recorded report. It does not establish performance for that class. A class fallback permits computation for some unseen genotypes but is not a held-out-genotype validation study.

## Historical work and maintenance

`archive/early_delta_baseline/` preserves the early baseline source and recorded output. It requires `modeling_prep_v3/modeling_pairs_primary.csv`, which was absent at that path in the audited checkout. It is not part of the primary report-reproduction workflow. The script uses current-working-directory-relative paths and writes `baseline_results.txt` there.

The M0-M3 folders and historical scripts should not be presented as final real-data results merely because their names resemble baseline labels. Read their own loaders, fixture generation and documentation before use. The audit did not locate the previously described PCA/NumPy experiment scripts; their reproduction route remains unverified in this checkout.

Preserve frozen split/mapping identities, configuration ledgers and original results. Avoid moving the dense model package or ignored artifact directories until imports, fixed paths and checkpoint reconstruction have been checked. Keep post-submission packaging changes distinguishable from the original experiment history.

### Remaining reproducibility work

A complete fresh-clone release still requires a tested dependency specification, distributable or exactly regenerable prepared inputs, preservation of diagnostic source outside ignored outputs, and verified provenance for the separate H3 paired-training experiment. This README documents the current workflow and its gaps; it does not claim those gaps have been repaired.
