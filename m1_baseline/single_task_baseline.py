#!/usr/bin/env python3
"""
single_task_baseline.py — M1: one small model per task, no sharing at all.

For each of the 135 retained tasks, fits an independent model on just that
task's own training rows (fingerprint -> scalar potency), using only that
task's own data -- nothing learned on one task transfers to any other.
This is the "specialist" rung directly below M2 (the shared MLP
trained) in the comparison ladder:

    M0: predict the training mean, no learning at all
    M1: this script -- one specialist model per task, no sharing
    M2: one shared network across all 135 tasks (already trained)
    M3: shared network + Robichaux mutation-class information

Why ridge regression, not a small neural net:
Per task, n_train is typically a few hundred rows (see per_task_metrics.csv)
against a 2048-dim fingerprint -- an n << p regime. An unregularized model
(including an unregularized small MLP) has more free parameters than data
points and will just memorize the training rows. Ridge regression is the
textbook-correct baseline for exactly this regime: it's linear (so it can't
overfit via depth/nonlinearity), and its one hyperparameter (the L2 penalty
alpha) is chosen per task by the task's own held-out val MSE. This also
means M1 does not depend on torch/CUDA at all -- it's pure numpy, which
matters here since this environment has numpy but not torch installed.

The output metric (overall masked MSE on val, pooled across every task) is
directly comparable to the "val_masked_mse" column in M2's metrics.csv,
because it's the same pooled-SSE-over-observed-entries quantity, just
assembled from 135 separate models instead of one shared one.

Data contract: identical to fingerpprint_model.py (see data_loader.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_training_data, rows_for_task, require

DEFAULT_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """
    Closed-form ridge regression with an explicit intercept (the intercept
    is not penalized -- only the 2048 fingerprint-weight coefficients are).
    Solved via SVD rather than the normal equations directly, since
    n_train << 2048 makes X^T X singular; SVD is the numerically stable way
    to solve this regardless of which dimension is larger.
    """
    n, d = X.shape
    x_mean = X.mean(axis=0)
    y_mean = y.mean()
    Xc = X - x_mean
    yc = y - y_mean

    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    d_mat = s / (s ** 2 + alpha)
    coef = (Vt.T * d_mat) @ (U.T @ yc)
    intercept = y_mean - x_mean @ coef
    return np.concatenate([[intercept], coef])


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return w[0] + X @ w[1:]


def fit_one_task(X, y, train_idx, val_idx, alphas):
    """
    Returns (weights, best_val_mse, chosen_alpha, history) for one task.
    If there are zero train rows: (None, None, None, []).
    If there are train rows but zero val rows: fits with the middle default
    alpha (no way to select one without held-out data) and returns
    val_mse=None -- excluded from the pooled metric rather than counted as
    perfect or zero error.
    """
    if len(train_idx) == 0:
        return None, None, None, []

    Xt, yt = X[train_idx], y[train_idx]
    history = []

    if len(val_idx) == 0:
        fallback_alpha = alphas[len(alphas) // 2]
        w = fit_ridge(Xt, yt, fallback_alpha)
        return w, None, fallback_alpha, [{"alpha": fallback_alpha, "val_mse": None}]

    Xv, yv = X[val_idx], y[val_idx]
    best_w, best_mse, best_alpha = None, None, None
    for alpha in alphas:
        w = fit_ridge(Xt, yt, alpha)
        mse = float(np.mean((predict(w, Xv) - yv) ** 2))
        history.append({"alpha": alpha, "val_mse": mse})
        if best_mse is None or mse < best_mse:
            best_mse, best_w, best_alpha = mse, w, alpha

    return best_w, best_mse, best_alpha, history


def main():
    parser = argparse.ArgumentParser(description="M1: single-task-per-column ridge baseline")
    parser.add_argument("--data-dir", required=True, help="dir containing mtl_training_matrices.npz etc.")
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    parser.add_argument("--allow-nonstandard-split-sizes", action="store_true",
                         help="skip the exact-25038/3130/3130 check; for synthetic/test fixtures only")
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    require(not outdir.exists(), f"output dir already exists: {outdir}")
    outdir.mkdir(parents=True)

    from data_loader import EXPECTED_SPLIT_SIZES
    relaxed = args.allow_nonstandard_split_sizes
    data = load_training_data(
        Path(args.data_dir), Path(args.split_file),
        expected_split_sizes=None if relaxed else EXPECTED_SPLIT_SIZES,
        expected_n_retained_tasks=None if relaxed else 135,
    )

    per_task_rows = []
    pooled_sse = 0.0
    pooled_n = 0
    skipped_no_train = []
    skipped_no_val = []

    for i, task_key in enumerate(data["task_keys"]):
        train_idx = rows_for_task(data, "train", task_key)
        val_idx = rows_for_task(data, "val", task_key)

        w, val_mse, chosen_alpha, history = fit_one_task(
            data["X"], data["Y"][:, i], train_idx, val_idx, args.alphas,
        )

        if w is None:
            skipped_no_train.append(task_key)
            per_task_rows.append({
                "task_key": task_key, "n_train": 0, "n_val": len(val_idx),
                "val_mse": None, "chosen_alpha": None, "status": "NO_TRAIN_ROWS",
            })
            continue

        np.save(outdir / f"weights_{task_key.replace('|', '_').replace('/', '_')}.npy", w)

        if val_mse is None:
            skipped_no_val.append(task_key)
            status = "NO_VAL_ROWS"
        else:
            status = "OK"
            pooled_sse += val_mse * len(val_idx)
            pooled_n += len(val_idx)

        per_task_rows.append({
            "task_key": task_key, "n_train": len(train_idx), "n_val": len(val_idx),
            "val_mse": val_mse, "chosen_alpha": chosen_alpha, "status": status,
        })

        if (i + 1) % 20 == 0 or (i + 1) == len(data["task_keys"]):
            print(f"[{i + 1}/{len(data['task_keys'])}] {task_key}: "
                  f"n_train={len(train_idx)} n_val={len(val_idx)} "
                  f"val_mse={val_mse} alpha={chosen_alpha}", flush=True)

    per_task_df = pd.DataFrame(per_task_rows)
    per_task_df.to_csv(outdir / "per_task_metrics.csv", index=False)

    require(pooled_n > 0, "no task had both train and val rows -- cannot compute a pooled metric")
    pooled_val_masked_mse = pooled_sse / pooled_n

    summary = {
        "model": "M1_single_task_ridge",
        "n_tasks": len(data["task_keys"]),
        "n_tasks_no_train_rows": len(skipped_no_train),
        "n_tasks_no_val_rows": len(skipped_no_val),
        "n_tasks_contributing_to_pooled_metric": len(data["task_keys"]) - len(skipped_no_train) - len(skipped_no_val),
        "pooled_val_observed": pooled_n,
        "pooled_val_masked_mse": pooled_val_masked_mse,
        "alphas_tried": args.alphas,
        "tasks_with_no_train_rows": skipped_no_train,
        "tasks_with_no_val_rows": skipped_no_val,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("tasks_with")}, indent=2))


if __name__ == "__main__":
    main()
