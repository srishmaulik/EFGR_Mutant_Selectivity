#!/usr/bin/env python3
"""
train_m0_baseline.py - M0: the trivial baseline, no learning at all.

For each task, predicts that task's own training-set mean for every row,
no matter what the input molecule is. This is the floor every other model
(M1, M2, M3) has to beat to be worth anything:

    M0: this script -- predict the training mean, no learning
    M1: one specialist model per task, no sharing
    M2: one shared network across all retained tasks
    M3: same shared network + mutation class information

Reuses m1_baseline/data_loader.py directly (sibling folder in the repo),
so M0/M1/M2/M3 all load data through the identical contract -- no
duplicated, possibly-drifting copy of that loading/validation logic.

Pure numpy, no dependencies beyond pandas for the output table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m1_baseline"))
from data_loader import load_training_data, rows_for_task, require  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="M0: trivial training-mean baseline")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--output-dir", required=True)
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

    per_task_rows = []
    pooled_sse = 0.0
    pooled_n = 0
    skipped_no_train = []
    skipped_no_val = []

    for i, task_key in enumerate(data["task_keys"]):
        train_idx = rows_for_task(data, "train", task_key)
        val_idx = rows_for_task(data, "val", task_key)

        if len(train_idx) == 0:
            skipped_no_train.append(task_key)
            per_task_rows.append({
                "task_key": task_key, "n_train": 0, "n_val": len(val_idx),
                "train_mean": None, "val_mse": None, "status": "NO_TRAIN_ROWS",
            })
            continue

        train_mean = float(data["Y"][train_idx, i].mean())

        if len(val_idx) == 0:
            skipped_no_val.append(task_key)
            per_task_rows.append({
                "task_key": task_key, "n_train": len(train_idx), "n_val": 0,
                "train_mean": train_mean, "val_mse": None, "status": "NO_VAL_ROWS",
            })
            continue

        val_y = data["Y"][val_idx, i]
        val_mse = float(np.mean((val_y - train_mean) ** 2))
        pooled_sse += val_mse * len(val_idx)
        pooled_n += len(val_idx)
        per_task_rows.append({
            "task_key": task_key, "n_train": len(train_idx), "n_val": len(val_idx),
            "train_mean": train_mean, "val_mse": val_mse, "status": "OK",
        })

    pd.DataFrame(per_task_rows).to_csv(outdir / "per_task_metrics.csv", index=False)

    require(pooled_n > 0, "no task had both train and val rows -- cannot compute a pooled metric")
    pooled_val_masked_mse = pooled_sse / pooled_n

    summary = {
        "model": "M0_training_mean_baseline",
        "n_tasks": len(data["task_keys"]),
        "n_tasks_no_train_rows": len(skipped_no_train),
        "n_tasks_no_val_rows": len(skipped_no_val),
        "n_tasks_contributing_to_pooled_metric": len(data["task_keys"]) - len(skipped_no_train) - len(skipped_no_val),
        "pooled_val_observed": pooled_n,
        "pooled_val_masked_mse": pooled_val_masked_mse,
        "tasks_with_no_train_rows": skipped_no_train,
        "tasks_with_no_val_rows": skipped_no_val,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("tasks_with")}, indent=2))


if __name__ == "__main__":
    main()
