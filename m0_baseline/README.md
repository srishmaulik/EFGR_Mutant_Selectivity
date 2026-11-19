# M0 — trivial baseline

For each task, predicts that task's own training-set mean for every row —
no learning, no input used at all. This is the floor everything else has
to clear to be worth anything:

- **M0** — *this* — predict the training mean, no learning
- **M1** — one specialist model per task, zero sharing
- **M2** — one shared network across all retained tasks
- **M3** — same shared network + Robichaux mutation-class info

## Files

- `train_m0_baseline.py` — the whole thing. Imports `m1_baseline/data_loader.py`
  directly (sibling folder) so M0/M1/M2/M3 all load data through the
  identical contract — same files, same validation checks, same frozen
  split, so a comparison across all four is on matched data.

There's no separate synthetic-fixture generator here — `m0_baseline` reuses
`m1_baseline/make_synthetic_fixture.py`'s output directly, since M0 needs
nothing M1 doesn't already have a fixture for.

## Status: not yet run on real data

Same blocker as M1 and M3: the real data files
(`mtl_training_matrices.npz`, `row_manifest.csv`, `task_manifest.csv`,
`split_assignments.csv`) aren't in the repo yet. Validated end-to-end
against `m1_baseline`'s synthetic fixture instead — handles the same edge
cases correctly: a task with zero train rows is skipped and reported
(nothing to average), a task with zero val rows is reported but excluded
from the pooled metric (nothing to score against), rather than either
case crashing or silently counting as zero error.

## Running it

```bash
python3 ../m1_baseline/make_synthetic_fixture.py --out ../m1_baseline/synthetic_data
python3 train_m0_baseline.py \
    --data-dir ../m1_baseline/synthetic_data \
    --split-file ../m1_baseline/synthetic_data/split_assignments.csv \
    --output-dir run1 \
    --allow-nonstandard-split-sizes
```

Against the real data, once it exists (drop `--allow-nonstandard-split-sizes`):

```bash
python3 train_m0_baseline.py \
    --data-dir ../modeling_prep_mtl_20261108_204359 \
    --split-file ../experiment1_setup/splits/split_assignments.csv \
    --output-dir m0_run
```

## Output

- `per_task_metrics.csv` — one row per task: n_train, n_val, the training
  mean used as the prediction, val_mse, and a status flag (`OK`,
  `NO_TRAIN_ROWS`, or `NO_VAL_ROWS`).
- `summary.json` — `pooled_val_masked_mse`: the same pooled-SSE-over-
  observed-entries quantity M1/M2/M3 all report, for one comparable table.
