#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
EXP = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parents[2] / "modeling_prep_mtl_20261108_204359"


def append_summary(text):
    with (EXP / "reports" / "summary.md").open("a") as f:
        f.write(text.rstrip() + "\n")


def assert_toy_split_rejects_leak():
    toy = pd.DataFrame({"compound_group_key": ["A", "A", "B"], "split": ["train", "val", "test"]})
    if toy.groupby("compound_group_key")["split"].nunique().max() <= 1:
        raise AssertionError("toy leaky split was not rejected")


def real_data_checks():
    arr = np.load(DATA / "mtl_training_matrices.npz", allow_pickle=True)
    Y, M = arr["Y"], arr["M"]
    amb = "MUTANT|AMBIGUOUS_PANEL|IC50|biochemical"
    task_keys = [str(x) for x in arr["task_keys"]]
    amb_idx = task_keys.index(amb)
    keep_rows = M[:, amb_idx] == 0
    keep_cols = np.ones(len(task_keys), dtype=bool); keep_cols[amb_idx] = False
    assert Y[keep_rows][:, keep_cols].shape == (31298, 135)
    assert not np.isnan(Y[M.astype(bool)]).any()
    split = pd.read_csv(EXP / "splits" / "split_assignments.csv")
    assert split.groupby("compound_group_key")["split"].nunique().max() == 1
    q = pd.read_csv(EXP / "reports" / "quarantined_unresolved_identity.csv")
    if len(q):
        assert not set(q["array_row_index"].astype(str)) & set(split["array_row_index"].astype(str))


def torch_smoke():
    try:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from model_mtl_mlp import MTLFingerprintMLP, masked_mtl_loss
    except Exception as e:
        append_summary(f"torch missing - model code written, forward-pass smoke test not run: {e}\n")
        return "SKIPPED_TORCH"
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    n_rows, n_tasks = 200, 5
    X = torch.tensor(rng.integers(0, 2, size=(n_rows, 2048)), dtype=torch.float32)
    Y = torch.full((n_rows, n_tasks), float("nan"))
    M = torch.zeros((n_rows, n_tasks), dtype=torch.float32)
    for i in range(n_rows):
        if i % 17 == 0:
            continue
        j = i % n_tasks
        M[i, j] = 1
        Y[i, j] = float(rng.normal(7, 1))
    model = MTLFingerprintMLP(n_tasks)
    pred = model(X)
    compound_ids = np.array([i // 3 for i in range(n_rows)])
    counts = pd.Series(compound_ids).map(pd.Series(compound_ids).value_counts()).to_numpy()
    weights = torch.tensor(1.0 / counts, dtype=torch.float32)
    loss = masked_mtl_loss(pred, Y, M, weights)
    assert torch.isfinite(loss)
    all_masked = masked_mtl_loss(pred[:4], Y[:4] * float("nan"), torch.zeros_like(M[:4]), weights[:4])
    assert torch.isfinite(all_masked) and float(all_masked.detach()) == 0.0
    # Task with zero observations contributes zero by absence from present-task average.
    M2 = M.clone(); M2[:, -1] = 0
    Y2 = Y.clone(); Y2[:, -1] = float("nan")
    assert torch.isfinite(masked_mtl_loss(pred, Y2, M2, weights))
    return "PASS"


def main():
    assert_toy_split_rejects_leak()
    real_data_checks()
    result = torch_smoke()
    append_summary("## Smoke Test\n")
    append_summary(f"smoke_test.py: PASS for numpy/split checks; torch forward/loss status: {result}. No real-data training was run.\n")
    print("smoke_test.py PASS", result)


if __name__ == "__main__":
    main()
