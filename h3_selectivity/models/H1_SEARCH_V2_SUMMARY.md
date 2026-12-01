# H1 Morgan and Uni-Mol Search V2 Summary

## Objective

This experiment compared H1 potency models using two molecular feature types:

- Morgan fingerprints with seven physicochemical descriptors.
- Frozen Uni-Mol molecular embeddings with the same seven physicochemical descriptors.

The biological model structure was kept constant where applicable: assay input, genotype/class grouping, optional genotype delta, and class-gated H1 potency prediction.

## Data Boundary

All model selection and analysis used train and validation rows only.

- H1 train rows: 6,670.
- H1 validation rows: 1,002.
- Train/validation unique `ik14`: 4,016.
- Test rows were not used for fitting or scoring in these scripts.

## Uni-Mol Inputs

The Uni-Mol path used a precomputed safe cache:

```text
h3_selectivity/outputs/models/h1_embeddings/unimol/unimol_cls_safe.npz
```

Cache details:

- Shape: `(4016, 512)`.
- SHA256: `6ad2d40a83c4dc8d34f843fead65b854027162881e37af9cc0c2cb217c20b37c`.
- Embeddings were z-scored with train-only molecule statistics for the default Uni-Mol setting.

## Search Scripts

The search and evaluation code is organized as follows:

```text
h3_selectivity/models/tune_h1_v2.py
h3_selectivity/models/tune_h1_ens.py
h3_selectivity/models/tune_h1_arms.py
h3_selectivity/models/tune_h1_arms2.py
```

Supporting Uni-Mol modules:

```text
h3_selectivity/models/features_unimol.py
h3_selectivity/models/nn_models_unimol.py
```

The hyperparameters were controlled as configuration values in the scripts and CSV rows. The code was not edited manually for each hyperparameter run.

## Result Files

Two result CSV files summarize the runs:

```text
h3_selectivity/outputs/models/h1_embeddings/h1_search_v2.csv
h3_selectivity/outputs/models/h1_embeddings/h1_ensemble.csv
```

`h1_search_v2.csv` is the hyperparameter ledger. It contains one row per search or confirmation run with full hyperparameter columns, including encoder, projection widths, dropout, optimizer, learning rate, scheduler, loss, paper offset, genotype penalty, target standardization, and validation metrics.

`h1_ensemble.csv` contains ensemble, blend, baseline, shrinkage, fixed-delta, bootstrap, and arm-comparison evaluations.

## Search Summary

The best search run in `h1_search_v2.csv` was:

```text
U10: Uni-Mol, val_mae_mean = 0.8118058048
```

Key settings for `U10` are recorded in `h1_search_v2.csv`. It was derived from the Uni-Mol reference by promoted regularization/scheduler changes.

## Ensemble Summary

The 10-seed ensemble evaluation found:

```text
Best single-feature ensemble: U10, MAE = 0.7811712561
Best Morgan + Uni-Mol blend: U10 + M06 at w_morgan = 0.5, MAE = 0.7670379129
```

Blend weights were not fitted on validation data; fixed weights were evaluated for sensitivity.

## Delta pIC50 Fix

The original delta-pair evaluation had an index mismatch in the WT lookup. The fixed delta rows use WT index labels from the full ordered validation dataframe and assert matching `document_key`, `ik14`, and WT class.

Fixed delta results are appended with:

```text
kind = DELTA_FIXED
kind = BOOT_FIXED
```

The fixed Morgan single-seed debug check reproduced the expected Step 1 delta behavior:

```text
M01 seed 0 validation MAE = 0.8405902457
M01 seed 0 fixed delta MAE = 0.857915
M01 seed 0 fixed delta Pearson = 0.505448
M01 seed 0 fixed delta bias = -0.097239
```

## Arm Comparisons

Arm comparison rows were appended as:

```text
kind = ARM
kind = BOOT_ARM
```

Arms evaluated:

- `class_delta`: class gates plus per-genotype delta.
- `class`: class gates with genotype delta off.
- `random`: random group maps with class sizes preserved and genotype delta off.
- `exon`: exon-based groups with WT kept as its own group and genotype delta off.
- `singleton`: one group per genotype and genotype delta off.

The best pooled validation ARM row observed was:

```text
unimol_singleton: MAE = 0.8015116643
```

## Reproduction Commands

Run from the repository root with the project virtual environment:

```bash
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python -m h3_selectivity.models.tune_h1_v2 --stage first
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python -m h3_selectivity.models.tune_h1_v2 --stage regularize
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python -m h3_selectivity.models.tune_h1_ens
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python -m h3_selectivity.models.tune_h1_ens --stage delta_debug
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python -m h3_selectivity.models.tune_h1_arms
/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python -m h3_selectivity.models.tune_h1_arms2
```

The long-running commands were executed under a Perl `alarm` one-liner and `caffeinate`; no wrapper file is required.

## Model Checkpoints

The v2 search, ensemble, and arm stages intentionally kept fitted weights and predictions in memory and did not write checkpoints. The result CSVs are the durable artifacts for those stages.
