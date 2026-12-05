#!/usr/bin/env python3
"""
make_synthetic_fixture.py - builds a tiny fake dataset with EXACTLY the same
file layout and shape contract as the real frozen dataset, so M1's code can
be run and checked end-to-end

Mimics (at reduced scale -- real: 25038/3130/3130 rows, 135 tasks, 2048-dim):
  <out>/mtl_training_matrices.npz   -- X, Y, M, task_keys
  <out>/row_manifest.csv            -- row_id, array_row_index, task_key
  <out>/task_manifest.csv           -- task_key, task_index
  <out>/split_assignments.csv       -- row_id, array_row_index, task_key, split

Preserves every structural constraint data_loader.py checks:
  - M.sum(axis=1) == 1 for every row (each row belongs to exactly one task)
  - task_keys includes the EXCLUDED_TASK string, which the real loader drops
  - rows whose task is EXCLUDED_TASK are absent from split_assignments.csv
    entirely (mirrors how the real pipeline filters them out before split)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import EXCLUDED_TASK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-tasks", type=int, default=6,
                         help="number of RETAINED tasks (excluded task is added on top)")
    parser.add_argument("--n-train", type=int, default=240)
    parser.add_argument("--n-val", type=int, default=30)
    parser.add_argument("--n-test", type=int, default=30)
    parser.add_argument("--n-excluded-rows", type=int, default=15,
                         help="rows belonging to the excluded ambiguous-panel task")
    parser.add_argument("--fp-dim", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    n_split_rows = args.n_train + args.n_val + args.n_test
    n_rows = n_split_rows + args.n_excluded_rows

    # Retained tasks first, excluded task last -- order doesn't matter to
    # the loader (it looks it up by name), but keeping it last makes this
    # fixture's structure easy to read.
    task_keys = np.array([f"TASK_{i:03d}" for i in range(args.n_tasks)] + [EXCLUDED_TASK])
    n_all_tasks = args.n_tasks + 1

    # Assign each row to exactly one task. The last n_excluded_rows rows are
    # forced onto the excluded task; everything else is assigned among the
    # retained tasks.
    task_assignment = np.empty(n_rows, dtype=np.int64)
    task_assignment[:n_split_rows] = rng.integers(0, args.n_tasks, size=n_split_rows)
    task_assignment[n_split_rows:] = args.n_tasks  # the excluded task's column index

    X = rng.normal(size=(n_rows, args.fp_dim)).astype(np.float32)
    # Each task has its own linear signal so a per-task model can actually
    # learn something non-trivial (sanity check that fitting works at all).
    true_w = rng.normal(size=(n_all_tasks, args.fp_dim)).astype(np.float32) * 0.01
    Y = np.zeros((n_rows, n_all_tasks), dtype=np.float32)
    M = np.zeros((n_rows, n_all_tasks), dtype=np.float32)
    for r in range(n_rows):
        t = task_assignment[r]
        Y[r, t] = X[r] @ true_w[t] + rng.normal(scale=0.1)
        M[r, t] = 1.0

    assert np.all(M.sum(axis=1) == 1)

    split = np.empty(n_rows, dtype=object)
    split[:n_split_rows] = (
        ["train"] * args.n_train + ["val"] * args.n_val + ["test"] * args.n_test
    )
    split[n_split_rows:] = "EXCLUDED"  # sentinel; these rows are dropped below
    rng.shuffle(split[:n_split_rows])  # shuffle split labels among the kept rows only

    row_ids = np.array([f"row_{i:05d}" for i in range(n_rows)])

    # Edge case: force TASK_000 to have zero val rows, TASK_001 zero train
    # rows -- so the M1 script's edge-case handling (reported, not crashed
    # on) actually gets exercised.
    for r in range(n_split_rows):
        if task_assignment[r] == 0 and split[r] == "val":
            split[r] = "test"
        if task_assignment[r] == 1 and split[r] == "train":
            split[r] = "val"

    np.savez(
        out / "mtl_training_matrices.npz",
        X=X, Y=Y, M=M, task_keys=task_keys,
    )

    row_manifest = pd.DataFrame({
        "row_id": row_ids,
        "array_row_index": np.arange(n_rows),
        "task_key": task_keys[task_assignment],
    })
    row_manifest.to_csv(out / "row_manifest.csv", index=False)

    task_manifest = pd.DataFrame({
        "task_key": task_keys,
        "task_index": np.arange(n_all_tasks),
    })
    task_manifest.to_csv(out / "task_manifest.csv", index=False)

    # Excluded-task rows never appear in split_assignments.csv at all --
    # mirrors the real pipeline, which filters them out before splitting.
    keep = split != "EXCLUDED"
    split_assignments = pd.DataFrame({
        "row_id": row_ids[keep],
        "array_row_index": np.arange(n_rows)[keep],
        "task_key": task_keys[task_assignment[keep]],
        "split": split[keep],
    })
    split_file = out / "split_assignments.csv"
    split_assignments.to_csv(split_file, index=False)

    kept_split = split[keep]
    kept_assignment = task_assignment[keep]
    print(f"Wrote synthetic fixture to {out}")
    print(f"  rows: {n_split_rows} split + {args.n_excluded_rows} excluded-task "
          f"(train={np.sum(kept_split=='train')}, val={np.sum(kept_split=='val')}, "
          f"test={np.sum(kept_split=='test')})")
    print(f"  retained tasks: {args.n_tasks} (+1 excluded: {EXCLUDED_TASK})")
    print(f"  TASK_000 val rows: {np.sum((kept_assignment==0)&(kept_split=='val'))} (forced 0)")
    print(f"  TASK_001 train rows: {np.sum((kept_assignment==1)&(kept_split=='train'))} (forced 0)")


if __name__ == "__main__":
    main()
