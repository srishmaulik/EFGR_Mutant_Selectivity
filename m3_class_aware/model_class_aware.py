"""
model_class_aware.py — M3: the same shared-network architecture as M2
(fingerpprint_model.py's [2048, 256, 190, 135] stack), with one change:
the input is the 2048-dim fingerprint concatenated with a one-hot Robichaux
class vector. That's the ONLY architectural difference from M2 -- same
depth, same hidden widths, same output size, same masked multi-task loss.
Keeping everything else identical means a M2-vs-M3 gap traces to the class
information itself, not to an incidental architecture change (unlike the
M1-vs-M2 comparison, where M1 uses ridge regression for reasons explained
in m1_baseline/README.md).

Pure numpy -- no torch/CUDA, same reason as M1: this sandbox doesn't have
torch installed, and a plain MLP with manual forward/backward is simple
enough at this depth that reimplementing it isn't a real cost.
"""
from __future__ import annotations

import numpy as np


def init_params(input_dim: int, hidden1: int, hidden2: int, n_tasks: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)

    def layer(fan_in, fan_out):
        # Kaiming-style initialization (ReLU-appropriate)
        W = rng.normal(0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)).astype(np.float32)
        b = np.zeros(fan_out, dtype=np.float32)
        return W, b

    W1, b1 = layer(input_dim, hidden1)
    W2, b2 = layer(hidden1, hidden2)
    W3, b3 = layer(hidden2, n_tasks)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}


def forward(params: dict, X: np.ndarray) -> dict:
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0)
    z2 = a1 @ params["W2"] + params["b2"]
    a2 = np.maximum(z2, 0)
    z3 = a2 @ params["W3"] + params["b3"]  # linear output, no final activation
    return {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3, "pred": z3}


def masked_loss_and_grads(params: dict, cache: dict, Y: np.ndarray, M: np.ndarray) -> tuple:
    """
    Masked mean-squared-error over observed (M==1) entries only, averaged
    over the number of observed entries in this batch -- the same
    pooled-SSE-over-observed-entries quantity M1 and M2 both report.
    Returns (loss, grads_dict).
    """
    pred = cache["pred"]
    n_observed = M.sum()
    if n_observed == 0:
        raise ValueError("batch has zero observed entries -- cannot compute masked loss")

    err = (pred - Y) * M  # zero out unobserved entries' contribution entirely
    loss = float((err ** 2).sum() / n_observed)

    # d(loss)/d(pred) = 2 * err / n_observed
    dz3 = (2.0 * err / n_observed).astype(np.float32)

    a2, z2, a1, z1, X = cache["a2"], cache["z2"], cache["a1"], cache["z1"], cache["X"]
    dW3 = a2.T @ dz3
    db3 = dz3.sum(axis=0)

    da2 = dz3 @ params["W3"].T
    dz2 = da2 * (z2 > 0)
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)

    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)

    grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
    return loss, grads


def init_adam_state(params: dict) -> dict:
    return {
        "m": {k: np.zeros_like(v) for k, v in params.items()},
        "v": {k: np.zeros_like(v) for k, v in params.items()},
        "t": 0,
    }


def adam_step(params: dict, grads: dict, state: dict, lr: float,
               beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
    """In-place Adam update of params, using/updating state."""
    state["t"] += 1
    t = state["t"]
    for k in params:
        g = grads[k]
        state["m"][k] = beta1 * state["m"][k] + (1 - beta1) * g
        state["v"][k] = beta2 * state["v"][k] + (1 - beta2) * (g ** 2)
        m_hat = state["m"][k] / (1 - beta1 ** t)
        v_hat = state["v"][k] / (1 - beta2 ** t)
        params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def predict(params: dict, X: np.ndarray) -> np.ndarray:
    return forward(params, X)["pred"]


def masked_mse_eval(params: dict, X: np.ndarray, Y: np.ndarray, M: np.ndarray) -> float:
    """Masked MSE with no gradient bookkeeping, for val/test evaluation."""
    pred = predict(params, X)
    err = (pred - Y) * M
    n_observed = M.sum()
    if n_observed == 0:
        return float("nan")
    return float((err ** 2).sum() / n_observed)
