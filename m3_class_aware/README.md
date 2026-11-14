# M3 — shared network + Robichaux mutation class

One shared network across all retained tasks (same as M2), but each row's
fingerprint is concatenated with a one-hot vector of its task's Robichaux
structural class before the network sees it. That's the *only*
architectural difference from M2 — same depth, same hidden widths
([2048(+classes), 256, 190, 135]), same masked multi-task loss. Keeping
everything else identical means an M2-vs-M3 gap traces to the class
information itself, not to an incidental architecture change (unlike
M1-vs-M2, where M1 deliberately uses ridge regression instead — see
`m1_baseline/README.md`).

- **M0** — predict the training mean, no learning
- **M1** — one specialist model per task, zero sharing
- **M2** — one shared network, no class information (already trained)
- **M3** — *this* — same shared network + class information

## Files

- `class_mapper.py` — genotype → Robichaux class bucket. Reuses the Task 1
  catalog validator (`batch2_curation_tools/task1_catalog_validator/`)
  rather than re-parsing genotypes — that code is already tested and
  cross-checked. **Two things it currently guesses, flagged in its
  docstring, not silently assumed:** (1) how to pull a genotype out of a
  `task_key` string (defaults to splitting on `|` and taking field 1 — the
  only real evidence is `EXCLUDED_TASK`'s shape; pass `--genotype-column`
  if `task_manifest.csv` turns out to carry its own genotype column
  instead), and (2) the exact spelling of "WT" / "C797S-only" sentinel
  genotypes, since Robichaux's own catalog doesn't contain them.
- `model_class_aware.py` — the shared MLP: manual numpy forward/backward
  + Adam (no torch — same reason as M1, torch isn't installed here).
- `train_class_aware.py` — training/eval script. Imports
  `m1_baseline/data_loader.py` directly (sibling folder) so M1/M2/M3 all
  load data through the identical contract.
- `make_synthetic_fixture.py` — a fake dataset + fake catalog with the same
  file shapes as the real ones, for testing before real files exist.

## Class buckets

`Classical-Like`, `PACC`, `Ex20ins_NearLoop`, `Ex20ins_FarLoop`,
`T790Mlike_3S`, `T790Mlike_3R`, `C797S_only`, `WT_reference`,
`Other_Unresolved` (catalog UNKNOWN/AMBIGUOUS, or no subdivision recorded
for a class that has one). Order is fixed in `class_mapper.CLASS_BUCKETS`
and must not change once a model is trained — it fixes which one-hot
column is which.

## Status: not yet run on real data

Needs two things neither of which exist in the repo yet:
1. The same four files M1 is waiting on (`mtl_training_matrices.npz`,
   `row_manifest.csv`, `task_manifest.csv`, `split_assignments.csv`).
2. `batch2_curation_tools/` merged into `main` (for `catalog_validator.py`
   and `st4_catalog.csv`).

Validated end-to-end against `make_synthetic_fixture.py`'s fake data
instead: class assignment, augmented-input construction, masked training
loop, early stopping, and checkpointing all run correctly. One resolved
task was deliberately left out of the fake catalog to confirm
`Other_Unresolved` gets assigned (not silently misclassified or crashed
on) for a genotype the catalog has never seen.

## Running it

```bash
python3 make_synthetic_fixture.py --out synthetic_data
python3 train_class_aware.py \
    --data-dir synthetic_data \
    --split-file synthetic_data/split_assignments.csv \
    --catalog synthetic_data/synthetic_st4_catalog.csv \
    --output-dir run1 \
    --allow-nonstandard-split-sizes
```

Against the real data, once both dependencies land:

```bash
python3 train_class_aware.py \
    --data-dir modeling_prep_mtl_20261108_204359 \
    --split-file experiment1_setup/splits/split_assignments.csv \
    --catalog ../batch2_curation_tools/task1_catalog_validator/st4_catalog.csv \
    --output-dir m3_run
```

## Output

- `task_class_assignments.csv` — every task's resolved class bucket. Check
  `Other_Unresolved` count first — a lot of unresolved tasks means the
  task_key→genotype parsing guess is probably wrong for the real data and
  needs `--genotype-column` instead.
- `metrics.csv` — per-epoch train/val masked MSE.
- `summary.json` — `best_val_masked_mse`, directly comparable to M1's
  `pooled_val_masked_mse` and M2's `val_masked_mse`.
- `checkpoint_best.npz` — the best-val-epoch weights.
