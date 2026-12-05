#!/usr/bin/env python3
"""
train_class_aware.py - M3: shared network + Robichaux mutation class.

Trains ONE shared network across all retained tasks (like M2), but with
each row's fingerprint concatenated to a one-hot vector of its task's
Robichaux structural class (via class_mapper.py). Reports the same pooled
masked-MSE metric as M1 and M2, for a single comparable table.

Reuses m1_baseline/data_loader.py directly (sibling folder in the repo) so
M1/M2/M3 all load data through the identical contract -- no duplicated,
possibly-drifting copy of that loading/validation logic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m1_baseline"))
from data_loader import load_training_data, require  # noqa: E402

from class_mapper import build_task_class_map, one_hot_matrix, CLASS_BUCKETS


def build_augmented_inputs(data: dict, task_class_map: dict) -> np.ndarray:
    """
    X (n_rows, 2048) -> X_aug (n_rows, 2048 + len(CLASS_BUCKETS)), where each
    row's class one-hot comes from its own one observed task (every row has
    exactly one, per data_loader's require(M.sum(axis=1)==1,...) check).
    """
    task_keys = data["task_keys"]
    class_onehot_by_task = one_hot_matrix(task_keys, task_class_map)  # (n_tasks, n_classes)

    # Each row's task index = argmax over M's columns (exactly one 1 per row).
    row_task_idx = np.argmax(data["M"], axis=1)
    row_class_onehot = class_onehot_by_task[row_task_idx]  # (n_rows, n_classes)
    return np.concatenate([data["X"], row_class_onehot], axis=1).astype(np.float32)


def iterate_minibatches(n: int, batch_size: int, rng: np.random.Generator):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def main():
    parser = argparse.ArgumentParser(description="M3: shared network + mutation class")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--catalog", required=True,
                         help="path to st4_catalog.csv (Task 1 validator's parsed catalog)")
    parser.add_argument("--genotype-column", default=None,
                         help="column in task_manifest.csv holding genotype strings, "
                              "if available -- skips the task_key-parsing guess")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hidden1", type=int, default=256)
    parser.add_argument("--hidden2", type=int, default=190)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=15, help="early-stop patience; 0 disables")
    parser.add_argument("--allow-nonstandard-split-sizes", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    require(not outdir.exists(), f"output dir already exists: {outdir}")
    outdir.mkdir(parents=True)

    relaxed = args.allow_nonstandard_split_sizes
    from data_loader import EXPECTED_SPLIT_SIZES
    data = load_training_data(
        Path(args.data_dir), Path(args.split_file),
        expected_split_sizes=None if relaxed else EXPECTED_SPLIT_SIZES,
        expected_n_retained_tasks=None if relaxed else 135,
    )

    task_manifest = None
    if args.genotype_column is not None:
        task_manifest = pd.read_csv(Path(args.data_dir) / "task_manifest.csv")

    task_class_map = build_task_class_map(
        data["task_keys"], args.catalog,
        genotype_column=args.genotype_column, task_manifest=task_manifest,
    )
    pd.DataFrame(
        {"task_key": list(task_class_map.keys()), "class_bucket": list(task_class_map.values())}
    ).to_csv(outdir / "task_class_assignments.csv", index=False)

    unresolved = sum(1 for v in task_class_map.values() if v == "Other_Unresolved")
    print(f"Class assignment: {len(task_class_map) - unresolved}/{len(task_class_map)} "
          f"tasks resolved to a Robichaux class, {unresolved} Other_Unresolved.")

    X_aug = build_augmented_inputs(data, task_class_map)
    Y, M = data["Y"], data["M"].astype(np.float32)
    n_classes = len(CLASS_BUCKETS)
    input_dim = X_aug.shape[1]
    require(input_dim == data["X"].shape[1] + n_classes, "augmented input dim is wrong")

    from model_class_aware import (
        init_params, forward, masked_loss_and_grads, init_adam_state, adam_step, masked_mse_eval,
    )

    params = init_params(input_dim, args.hidden1, args.hidden2, len(data["task_keys"]), args.seed)
    adam_state = init_adam_state(params)
    rng = np.random.default_rng(args.seed)

    train_idx, val_idx = data["rows"]["train"], data["rows"]["val"]
    Xtr, Ytr, Mtr = X_aug[train_idx], Y[train_idx], M[train_idx]
    Xval, Yval, Mval = X_aug[val_idx], Y[val_idx], M[val_idx]

    best_val, best_params, epochs_since_improve = None, None, 0
    history = []

    for epoch in range(1, args.epochs + 1):
        epoch_losses = []
        for batch in iterate_minibatches(len(train_idx), args.batch_size, rng):
            cache = forward(params, Xtr[batch])
            loss, grads = masked_loss_and_grads(params, cache, Ytr[batch], Mtr[batch])
            adam_step(params, grads, adam_state, args.lr)
            epoch_losses.append(loss)

        val_mse = masked_mse_eval(params, Xval, Yval, Mval)
        row = {"epoch": epoch, "train_mse": float(np.mean(epoch_losses)), "val_masked_mse": val_mse}
        history.append(row)
        print(f"[epoch {epoch}/{args.epochs}] train_mse={row['train_mse']:.5f} "
              f"val_masked_mse={val_mse:.5f}", flush=True)

        if best_val is None or val_mse < best_val:
            best_val = val_mse
            best_params = {k: v.copy() for k, v in params.items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
        if args.patience and epochs_since_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (no val improvement for {args.patience} epochs).")
            break

    pd.DataFrame(history).to_csv(outdir / "metrics.csv", index=False)
    np.savez(outdir / "checkpoint_best.npz", **best_params)

    summary = {
        "model": "M3_shared_class_aware",
        "architecture": [input_dim, args.hidden1, args.hidden2, len(data["task_keys"])],
        "class_buckets": CLASS_BUCKETS,
        "n_tasks_unresolved_class": unresolved,
        "n_tasks": len(data["task_keys"]),
        "best_val_masked_mse": best_val,
        "epochs_run": len(history),
        "hyperparams": {"lr": args.lr, "batch_size": args.batch_size, "seed": args.seed},
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
