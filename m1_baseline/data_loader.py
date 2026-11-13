"""
data_loader.py

Loads the frozen EGFR multi-task potency dataset. this is the SAME data
contract as fingerpprint_model.py, re-implemented
here so M1 (single-task baseline) reads the exact same files, with the
exact same validation checks, so a comparison between M1 and M2 is on
matched data, not two scripts that quietly disagree about row order,
excluded tasks, or split sizes.

Differences from the loader (deliberate, both are just more permissive):
  - Parameterized by data_dir/split_file instead of hardcoded paths, so
    this can run against the real repo data OR a synthetic test fixture.
  - Returns numpy arrays, not torch tensors, and never requires CUDA.

"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDED_TASK = "MUTANT|AMBIGUOUS_PANEL|IC50|biochemical"
EXPECTED_SPLIT_SIZES = {"train": 25038, "val": 3130, "test": 3130}


def die(message: str):
    raise SystemExit(f"STOP: {message}")


def require(ok: bool, message: str):
    if not ok:
        die(message)


def load_training_data(data_dir: Path, split_file: Path,
                        expected_split_sizes=EXPECTED_SPLIT_SIZES,
                        expected_n_retained_tasks=135):
    """
    expected_split_sizes: the exact (train, val, test) row counts to require.
    Defaults to the real frozen split (25038/3130/3130) -- pass None to skip
    this one check, which exists only to catch loading a different dataset
    than the frozen one by accident. Skip it deliberately when running
    against a smaller synthetic fixture for testing.

    expected_n_retained_tasks: same idea, for the 135-retained-tasks check.
    Pass None to skip it (synthetic fixtures use fewer tasks for speed).
    """
    data_dir = Path(data_dir)
    split_file = Path(split_file)

    arrays = np.load(data_dir / "mtl_training_matrices.npz", allow_pickle=True)
    X, Y, M = arrays["X"], arrays["Y"], arrays["M"]
    task_keys = [str(x) for x in arrays["task_keys"]]

    row_manifest = pd.read_csv(data_dir / "row_manifest.csv")
    task_manifest = pd.read_csv(data_dir / "task_manifest.csv")
    splits = pd.read_csv(split_file)

    require(X.shape[1] == 2048, f"expected 2048 features, got {X.shape[1]}")
    require(Y.shape == M.shape == (X.shape[0], len(task_keys)), "X/Y/M/task_keys shapes do not align")
    require(np.isfinite(X).all(), "X contains non-finite values")
    require(np.isfinite(M).all() and set(np.unique(M)) <= {0, 1}, "M must be finite binary 0/1")
    require(np.isfinite(Y[M.astype(bool)]).all(), "observed Y entries contain non-finite values")
    require(set(task_manifest["task_key"]) == set(task_keys), "task_manifest disagrees with npz task_keys")
    require(len(row_manifest) == X.shape[0], "row_manifest row count disagrees with arrays")

    row_manifest = row_manifest.sort_values("array_row_index")
    row_idx = row_manifest["array_row_index"].to_numpy()
    require(np.array_equal(np.sort(row_idx), np.arange(X.shape[0])), "row_manifest row indices are not 0..N-1")
    require(np.all(M.sum(axis=1) == 1), "expected exactly one observed task per row")
    row_tasks = row_manifest["task_key"].astype(str).to_numpy()
    mask_tasks = np.array(task_keys, dtype=object)[np.argmax(M[row_idx], axis=1)]
    require(np.array_equal(row_tasks, mask_tasks), "row_manifest task_key does not match mask/task_keys order")

    drop_col = task_keys.index(EXCLUDED_TASK)
    keep_cols = [i for i in range(len(task_keys)) if i != drop_col]
    kept_tasks = [task_keys[i] for i in keep_cols]
    if expected_n_retained_tasks is not None:
        require(len(kept_tasks) == expected_n_retained_tasks,
                 f"expected {expected_n_retained_tasks} retained tasks, got {len(kept_tasks)}")

    require(set(splits["split"]) == {"train", "val", "test"}, "split labels must be train/val/test")
    require(not (splits["task_key"] == EXCLUDED_TASK).any(), "split file includes excluded ambiguous-panel rows")
    rows = {name: splits.loc[splits["split"] == name, "array_row_index"].to_numpy(dtype=np.int64)
            for name in ("train", "val", "test")}
    sizes = tuple(len(rows[name]) for name in ("train", "val", "test"))
    if expected_split_sizes is not None:
        require(sizes == tuple(expected_split_sizes.values()),
                f"frozen split sizes are not {tuple(expected_split_sizes.values())}, got {sizes}")

    # Single-observed-task-per-row means: for task t, the rows where that
    # task is observed partition cleanly by split. Precompute once per task
    # rather than recomputing a boolean mask scan inside the training loop.
    task_col = {t: i for i, t in enumerate(kept_tasks)}
    Y_kept = Y[:, keep_cols]
    M_kept = M[:, keep_cols].astype(bool)

    return {
        "X": X.astype(np.float32),
        "Y": Y_kept.astype(np.float32),
        "M": M_kept,
        "task_keys": kept_tasks,
        "task_col": task_col,
        "rows": {name: rows[name] for name in ("train", "val", "test")},
    }


def rows_for_task(data: dict, split: str, task_key: str) -> np.ndarray:
    """Row indices in `split` where `task_key` is the row's one observed task."""
    split_rows = data["rows"][split]
    col = data["task_col"][task_key]
    observed = data["M"][split_rows, col]
    return split_rows[observed]
