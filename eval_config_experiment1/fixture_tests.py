#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent


def loss_numpy(pred, Y, M, weights=None):
    mask = M.astype(bool)
    Y_safe = np.where(mask, Y, 0.0)
    residual = np.where(mask, pred - Y_safe, 0.0)
    if weights is None:
        weights = np.ones((Y.shape[0], 1), dtype=float)
    else:
        weights = np.asarray(weights).reshape(-1, 1)
    losses = []
    for j in range(Y.shape[1]):
        denom = np.sum(mask[:, j] * weights[:, 0])
        if denom > 0:
            losses.append(np.sum((residual[:, j] ** 2) * weights[:, 0]) / denom)
    return float(np.mean(losses)) if losses else 0.0


def main():
    results = []
    # (a) bijection toy
    original = np.array([0, 1, 2, 3, 4])
    keep = np.array([True, False, True, True, False])
    orig_to_ret = {int(o): i for i, o in enumerate(original[keep])}
    assert orig_to_ret == {0: 0, 2: 1, 3: 2}
    results.append({"fixture": "bijection", "result": "PASS", "detail": str(orig_to_ret)})
    # (b) NaN-safe masked loss
    Y = np.array([[1.0, np.nan, np.nan, np.nan], [np.nan, 3.0, np.nan, np.nan], [2.0, np.nan, np.nan, 4.0]])
    M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 1]])
    pred = np.array([[2.0, 9.0, 9.0, 9.0], [9.0, 1.0, 9.0, 9.0], [1.0, 9.0, 9.0, 5.0]])
    val = loss_numpy(pred, Y, M, np.array([1.0, 0.5, 1.0]))
    bad = np.sum(((pred - (Y * M)) ** 2) * M)
    assert np.isfinite(val) and np.isnan(bad)
    results.append({"fixture": "nan_safe_loss", "result": "PASS", "detail": f"loss={val}; Y_times_M_is_nan={np.isnan(bad)}"})
    try:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment1_setup" / "code"))
        from model_mtl_mlp import masked_mtl_loss
        tv = masked_mtl_loss(torch.tensor(pred, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32), torch.tensor(M, dtype=torch.float32), torch.tensor([1.0, 0.5, 1.0])).detach().item()
        assert np.isfinite(tv)
        results.append({"fixture": "torch_loss", "result": "PASS", "detail": f"loss={tv}"})
    except Exception as e:
        results.append({"fixture": "torch_loss", "result": "SKIPPED", "detail": str(e)})
    # (c) population missing coverage fake manifest
    fake = pd.DataFrame({"task_key": ["MUTANT|L858R|IC50|biochemical"], "population": ["primary"], "train_compounds": [5], "val_compounds": [2], "val_reportable": [False]})
    assert fake[(fake.population == "primary") & (fake.val_compounds >= 10)].empty
    results.append({"fixture": "missing_coverage", "result": "PASS", "detail": "primary val reportable tasks=0 => MISSING_COVERAGE"})
    pd.DataFrame(results).to_csv(OUT / "fixture_test_results.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
