import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


EXCLUDED_TASK = "MUTANT|AMBIGUOUS_PANEL|IC50|biochemical"
DATA_DIR = Path("modeling_prep_mtl_20261108_204359")
SPLIT_FILE = Path("experiment1_setup/splits/split_assignments.csv")


def die(message):
    raise SystemExit(f"STOP: {message}")


def require(ok, message):
    if not ok:
        die(message)


def make_model(init):
    model = nn.Sequential(
        nn.Linear(2048, 256), nn.ReLU(),
        nn.Linear(256, 190), nn.ReLU(),
        nn.Linear(190, 135),
    )
    if init == "xavier":
        for layer in model:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=1.0)
    return model


def load_training_data():
    arrays = np.load(DATA_DIR / "mtl_training_matrices.npz", allow_pickle=True)
    X, Y, M = arrays["X"], arrays["Y"], arrays["M"]
    task_keys = [str(x) for x in arrays["task_keys"]]

    row_manifest = pd.read_csv(DATA_DIR / "row_manifest.csv")
    task_manifest = pd.read_csv(DATA_DIR / "task_manifest.csv")
    splits = pd.read_csv(SPLIT_FILE)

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
    require(len(kept_tasks) == 135, f"expected 135 retained tasks, got {len(kept_tasks)}")

    require(set(splits["split"]) == {"train", "val", "test"}, "split labels must be train/val/test")
    require(not (splits["task_key"] == EXCLUDED_TASK).any(), "split file includes excluded ambiguous-panel rows")
    rows = {name: splits.loc[splits["split"] == name, "array_row_index"].to_numpy(dtype=np.int64)
            for name in ("train", "val", "test")}
    require((len(rows["train"]), len(rows["val"]), len(rows["test"])) == (25038, 3130, 3130),
            "frozen split sizes are not 25038/3130/3130")

    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(Y[:, keep_cols], dtype=torch.float32),
        torch.tensor(M[:, keep_cols], dtype=torch.bool),
        torch.tensor(rows["train"], dtype=torch.long),
        torch.tensor(rows["val"], dtype=torch.long),
        kept_tasks,
    )


def masked_sse_and_count(model, x, y, m):
    pred = model(x)
    obs = m.bool()
    diff = pred[obs] - y[obs]
    return (diff * diff).sum(), int(obs.sum())


def write_task_order(outdir, task_keys):
    with (outdir / "output_tasks.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["output_index", "task_key"])
        writer.writerows(enumerate(task_keys))


def main():
    parser = argparse.ArgumentParser(description="EGFR fingerprint MTL training")
    parser.add_argument("--init", choices=["xavier", "default"], required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    require(args.epochs > 0, "--epochs must be positive")

    outdir = Path(args.output_dir)
    require(not outdir.exists(), f"output dir already exists: {outdir}")
    outdir.mkdir(parents=True)

    torch.manual_seed(args.seed)
    X, Y, M, train_rows, val_rows, task_keys = load_training_data()
    device = torch.device("cuda")
    require(torch.cuda.is_available(), "CUDA is not available")

    model = make_model(args.init).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    shuffle = torch.Generator().manual_seed(args.seed)
    metrics = []
    best_val = None

    write_task_order(outdir, task_keys)
    config = {**vars(args), "architecture": [2048, 256, 190, 135], "excluded_task": EXCLUDED_TASK}
    (outdir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_rows), generator=shuffle)
        train_sse = train_count = 0

        for start in range(0, len(train_rows), args.batch_size):
            batch_rows = train_rows[order[start:start + args.batch_size]]
            xb = X[batch_rows].to(device)
            yb = Y[batch_rows].to(device)
            mb = M[batch_rows].to(device)

            optimizer.zero_grad()
            sse, count = masked_sse_and_count(model, xb, yb, mb)
            loss = sse / count
            loss.backward()
            optimizer.step()
            train_sse += float(sse.detach())
            train_count += count

        require(train_count > 0, "no observed training entries")

        model.eval()
        with torch.no_grad():
            val_sse, val_count = masked_sse_and_count(
                model, X[val_rows].to(device), Y[val_rows].to(device), M[val_rows].to(device)
            )

        row = {
            "epoch": epoch,
            "train_masked_mse": train_sse / train_count,
            "val_masked_mse": float(val_sse) / val_count,
            "train_observed": train_count,
            "val_observed": val_count,
        }
        metrics.append(row)
        pd.DataFrame(metrics).to_csv(outdir / "metrics.csv", index=False)
        print(json.dumps(row), flush=True)

        if best_val is None or row["val_masked_mse"] < best_val:
            best_val = row["val_masked_mse"]
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict()}, outdir / "checkpoint_best.pt")

    torch.save({"epoch": args.epochs, "model_state_dict": model.state_dict()}, outdir / "checkpoint_final.pt")


if __name__ == "__main__":
    main()
