"""Training loop: seeding, AdamW optimization, early stopping and best-weight restoration."""
import copy
import random

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed):
    # Call BEFORE building the model: initial weights and dropout depend on it.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _slice(b, idx):
    return {k: v[idx] for k, v in b.items()}


def predict(model, b):
    model.eval()                      # turns dropout off
    with torch.no_grad():
        return model(b).numpy()


def fit(model, tr, va, lr=1e-3, wd=1e-2, lam=0.0, epochs=300, patience=30,
        batch=64, seed=0, loss_name="huber"):
    # Weight decay only on the encoder; embeddings and biases get none, so the explicit
    # delta penalty (lam) is the only force shrinking the per-genotype corrections.
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "weight_decay": wd},
                             {"params": rest, "weight_decay": 0.0}], lr=lr)
    loss_fn = F.huber_loss if loss_name == "huber" else F.mse_loss
    g = torch.Generator().manual_seed(seed)     # controls the shuffling order
    n = len(tr["y"])
    best = {"mae": float("inf"), "state": None, "epoch": -1}
    bad = 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            b = _slice(tr, perm[i:i + batch])
            loss = loss_fn(model(b), b["y"])
            if lam > 0 and hasattr(model, "penalty"):
                loss = loss + lam * model.penalty()
            opt.zero_grad()
            loss.backward()
            opt.step()
        # Early stopping on the SAME metric we report: pooled MAE over all val EXACT pairs.
        mae = float(np.abs(predict(model, va) - va["y"].numpy()).mean())
        if mae < best["mae"] - 1e-4:
            best = {"mae": mae, "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])        # restore the best epoch, not the last
    model.eval()
    return {"best_val_mae": best["mae"], "best_epoch": best["epoch"]}