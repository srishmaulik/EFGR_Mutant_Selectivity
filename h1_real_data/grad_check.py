"""
Numerical gradient check for nn_models_np.EncoderGatedMLP: perturbs a
handful of random entries in each parameter array by +/-eps and compares the
measured change in loss to what backward() computed analytically. Dropout
and bit-dropout are disabled (training=False forward path uses fixed, no-mask
behavior) so the function being checked is deterministic -- otherwise finite
differences would be comparing two different random masks.
"""
import numpy as np
from nn_models_np import EncoderGatedMLP

rng = np.random.default_rng(0)
B, n_bits, n_assay, n_gates, n_geno = 6, 2048, 3, 6, 4

bits = rng.standard_normal((B, n_bits))
assay_oh = np.eye(n_assay)[rng.integers(0, n_assay, B)]
geno_idx = rng.integers(0, n_geno, B)
geno_oh = np.eye(n_geno)[geno_idx]
gate_idx = rng.integers(0, n_gates, B)
gate_oh = np.eye(n_gates)[gate_idx]
y = rng.standard_normal(B)

model = EncoderGatedMLP(seed=1, n_gates=n_gates, use_geno=True, n_geno=n_geno,
                         n_bits=n_bits, n_assay=n_assay)
# give Wdelta nonzero values so its gradient isn't trivially checked at 0
model.Wdelta = rng.standard_normal(model.Wdelta.shape) * 0.1


def loss_fn():
    out, cache = model.forward(bits, assay_oh, geno_oh, gate_oh, training=False)
    mse = np.mean((out - y) ** 2)
    pen = 0.05 * model.penalty()
    return mse + pen, out, cache


def analytic_grads():
    loss, out, cache = loss_fn()
    err = out - y
    d_output = 2.0 * err / B
    grads = model.backward(d_output, cache)
    grads["Wdelta"] = grads["Wdelta"] + 0.05 * model.penalty_grad()
    return grads


grads = analytic_grads()

eps = 1e-5
max_rel_err = 0.0
worst = None
for name in model.all_params:
    p = getattr(model, name)
    g = grads[name]
    flat_idx = rng.choice(p.size, size=min(5, p.size), replace=False)
    for fi in flat_idx:
        idx = np.unravel_index(fi, p.shape) if p.ndim > 1 else (fi,)
        orig = p[idx]
        p[idx] = orig + eps
        loss_plus, _, _ = loss_fn()
        p[idx] = orig - eps
        loss_minus, _, _ = loss_fn()
        p[idx] = orig
        numeric = (loss_plus - loss_minus) / (2 * eps)
        analytic = g[idx]
        denom = max(abs(numeric), abs(analytic), 1e-8)
        rel_err = abs(numeric - analytic) / denom
        if rel_err > max_rel_err:
            max_rel_err = rel_err
            worst = (name, idx, numeric, analytic)
        status = "OK" if rel_err < 1e-3 else "MISMATCH"
        print(f"{name:8s} idx={str(idx):12s} numeric={numeric:+.6f} analytic={analytic:+.6f} rel_err={rel_err:.2e}  {status}")

print(f"\nWorst relative error: {max_rel_err:.2e}  at {worst[0]} {worst[1]}  (numeric={worst[2]:+.6f} analytic={worst[3]:+.6f})")
print("PASS" if max_rel_err < 1e-3 else "FAIL")
