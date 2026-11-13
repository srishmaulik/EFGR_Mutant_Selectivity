# M1 — single-task baseline

One independent ridge-regression model per task (135 of them, once real
data is available), each trained only on its own task's rows. This is the
"no sharing at all" rung directly below M2 (multi-task MLP):

- **M0** — predict the training mean, no learning
- **M1** — *this* — one specialist model per task, zero sharing
- **M2** — one shared network across all 135 tasks (already trained)
- **M3** — shared network + Robichaux mutation-class info

## Why ridge regression, not a neural net

Each task typically has only a few hundred training rows against a
2048-dim fingerprint — an n ≪ p regime. An unregularized model (a small
MLP included) has more free parameters than data points and will just
memorize the rows. Ridge is the textbook-correct baseline here: linear
(can't overfit via depth), with its one hyperparameter (L2 penalty α)
chosen per task from that task's own held-out val MSE. It's also pure
numpy — no torch/CUDA dependency, which matters since torch isn't
installed in this sandbox and M1 is meant to be the piece that doesn't
need a different GPU anyway.

## Files

- `data_loader.py` — loads the dataset using the *exact same* contract as
 `fingerpprint_model.py` (same files, same validation asserts,
  same frozen 25038/3130/3130 split check), so M1 and M2 are compared on
  identical data. Parameterized by `data_dir`/`split_file` rather than
  hardcoded, and returns plain numpy arrays.
- `single_task_baseline.py` — the actual M1 training/eval script.
- `make_synthetic_fixture.py` — builds a tiny fake dataset with the exact
  same file layout/shape contract as the real one, for testing this code
  before the real files exist in the repo.

## Status: real data not yet available!!!!!!!!

`mtl_training_matrices.npz`, `row_manifest.csv`,
`task_manifest.csv`, and `experiment1_setup/splits/split_assignments.csv`
are **not** present in `srishmaulik/efgr_mutant_selectivity` — only the
training script is committed. So this has been validated end-to-end
against a synthetic fixture instead (see below), and is ready to run on
the real data the moment those files are pushed.

## Running it

Against a synthetic fixture (works right now):

```bash
python3 make_synthetic_fixture.py --out synthetic_data
python3 single_task_baseline.py \
    --data-dir synthetic_data \
    --split-file synthetic_data/split_assignments.csv \
    --output-dir run1 \
    --allow-nonstandard-split-sizes
```

Against the real data, once it exists (drop `--allow-nonstandard-split-sizes`
so the script enforces the real frozen split sizes and 135-task count):

```bash
python3 single_task_baseline.py \
    --data-dir modeling_prep_mtl_20261108_204359 \
    --split-file experiment1_setup/splits/split_assignments.csv \
    --output-dir m1_run
```

## Output

- `per_task_metrics.csv` — one row per task: n_train, n_val, val_mse,
  chosen α, and a status flag (`OK`, `NO_TRAIN_ROWS`, or `NO_VAL_ROWS` —
  tasks with no rows in one split are reported, not silently skipped or
  scored as zero error).
- `summary.json` — `pooled_val_masked_mse`: the single number directly
  comparable to M2's `val_masked_mse` in Table 1 (same pooled-SSE-over-
  observed-entries quantity, assembled from 135 models instead of one
  shared one).
- `weights_<task>.npy` — the fitted `[intercept, 2048 coefficients]` for
  each task that had training rows.

## Validated against the synthetic fixture

Confirmed:
- Loader correctly enforces the same structural checks
  (exactly-one-observed-task-per-row, shape alignment, excluded-task
  handling) and can skip the frozen-size checks for a smaller test fixture.
- Edge cases handled, not crashed on: a task with zero val rows is fit
  (with a default α, since there's no held-out data to pick one) but
  excluded from the pooled metric; a task with zero train rows is skipped
  and reported, not silently dropped.
- Ridge's α-selection does the sensible thing: on synthetic tasks with
  weak true signal relative to noise, it picks the strongest regularization
  offered and the model's val MSE comes out close to the trivial mean
  predictor (M0) — i.e., it isn't overfitting the noise, which is exactly
  what should happen with n≪p and little real signal.
