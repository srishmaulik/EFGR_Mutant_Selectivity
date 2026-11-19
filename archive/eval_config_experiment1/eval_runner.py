#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
PREP = PROJECT / "modeling_prep_mtl_20261108_204359"
EXP = PROJECT / "experiment1_setup"
AMBIG = "MUTANT|AMBIGUOUS_PANEL|IC50|biochemical"


def load_retained():
    arr = np.load(PREP / "mtl_training_matrices.npz", allow_pickle=True)
    X, Y, M = arr["X"], arr["Y"], arr["M"]
    task_keys = [str(x) for x in arr["task_keys"]]
    amb_idx = task_keys.index(AMBIG)
    keep_rows = M[:, amb_idx] == 0
    keep_cols = np.ones(len(task_keys), dtype=bool); keep_cols[amb_idx] = False
    retained_task_keys = [k for i, k in enumerate(task_keys) if keep_cols[i]]
    row_manifest = pd.read_csv(PREP / "row_manifest.csv").loc[keep_rows].copy().reset_index(drop=True)
    row_manifest["retained_position"] = np.arange(len(row_manifest))
    split = pd.read_csv(EXP / "splits" / "split_assignments.csv")
    row_manifest = row_manifest.merge(split[["array_row_index", "split"]], on="array_row_index", how="left")
    return X[keep_rows], Y[keep_rows][:, keep_cols], M[keep_rows][:, keep_cols], retained_task_keys, row_manifest


def train_mean_baseline(Y, M, rows, task_keys):
    train_mask = rows["split"].eq("train").to_numpy()
    means = np.zeros(Y.shape[1], dtype=np.float32)
    available = np.zeros(Y.shape[1], dtype=bool)
    for j in range(Y.shape[1]):
        idx = train_mask & M[:, j].astype(bool)
        if idx.any():
            means[j] = np.nanmean(Y[idx, j])
            available[j] = True
        else:
            means[j] = np.nan
    global_mean = np.nanmean(Y[train_mask & M.astype(bool)]) if np.any(train_mask & M.astype(bool)) else 0.0
    means = np.where(np.isfinite(means), means, global_mean)
    return means, available


def metrics_for_predictions(Y, M, rows, task_keys, pred_by_task, config, split_name="val"):
    membership = pd.read_csv(Path(__file__).resolve().parent / "population_task_membership.csv")
    task_to_idx = {t: i for i, t in enumerate(task_keys)}
    outputs = []
    pooled = []
    for pop in ["primary", "wt_arm", "construct", "auxiliary"]:
        pop_rows = membership[membership["population"].eq(pop)]
        reportable_tasks = pop_rows[(pop_rows[f"{split_name}_compounds"] >= config["reporting_threshold_eval_compounds"]) & (pop_rows["train_compounds"] > 0)]
        if pop == "primary" and reportable_tasks.empty:
            pooled.append({"population": pop, "split": split_name, "status": "MISSING_COVERAGE", "pooled_rmse": np.nan, "pooled_mae": np.nan, "n_obs": 0})
            continue
        residuals = []
        absres = []
        for _, tr in reportable_tasks.iterrows():
            t = tr["task_key"]
            j = task_to_idx[t]
            idx = rows["split"].eq(split_name).to_numpy() & M[:, j].astype(bool)
            if not idx.any() or j not in pred_by_task:
                continue
            pred = np.asarray(pred_by_task[j](idx), dtype=float)
            true = Y[idx, j].astype(float)
            rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
            mae = float(np.mean(np.abs(pred - true)))
            outputs.append({"population": pop, "split": split_name, "task_key": t, "rmse": rmse, "mae": mae, "n_rows": int(idx.sum()), "n_compounds": int(tr[f"{split_name}_compounds"])})
            residuals.extend((pred - true).tolist())
            absres.extend(np.abs(pred - true).tolist())
        if residuals:
            pooled.append({"population": pop, "split": split_name, "status": "OK", "pooled_rmse": float(np.sqrt(np.mean(np.square(residuals)))), "pooled_mae": float(np.mean(absres)), "n_obs": len(residuals)})
        else:
            pooled.append({"population": pop, "split": split_name, "status": "MISSING_COVERAGE", "pooled_rmse": np.nan, "pooled_mae": np.nan, "n_obs": 0})
    return pd.DataFrame(outputs), pd.DataFrame(pooled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="eval_config.json")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((Path(__file__).resolve().parent / args.config).read_text())
    X, Y, M, task_keys, rows = load_retained()
    means, available = train_mean_baseline(Y, M, rows, task_keys)
    pred_by_task = {j: (lambda idx, jj=j: np.full(int(idx.sum()), means[jj], dtype=float)) for j in range(len(task_keys)) if available[j]}
    per_task, pooled = metrics_for_predictions(Y, M, rows, task_keys, pred_by_task, cfg, "val")
    out = Path(__file__).resolve().parent
    per_task.to_csv(out / "baseline_val_per_task_metrics.csv", index=False)
    pooled.to_csv(out / "baseline_val_pooled_metrics.csv", index=False)
    if pooled[(pooled["population"] == "primary") & (pooled["status"] == "MISSING_COVERAGE")].shape[0]:
        print("MISSING_COVERAGE: zero primary tasks reportable on val")
    else:
        print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
