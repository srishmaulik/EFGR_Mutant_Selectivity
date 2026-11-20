"""
H1, take 3: can a non-linear model catch a class effect that ridge regression
can't?

Takes 1 and 2 both used ridge (a straight line) on the full 2048-bit
fingerprint. A straight line through 2048 sparse bits, regularized hard
enough not to overfit 8725 rows, has limited room to represent "potency
depends on fingerprint AND mutation class in a complicated, interacting way."
This script tests whether a small non-linear model, given room to actually
fit (via PCA to cut the input down to something an MLP this size can learn
from 8725 rows without just memorizing), finds a class effect ridge missed.

Two things carried over from take 2 because they measurably helped there:
  - PCA on the fingerprint, fit on TRAIN rows only (50 components), instead
    of the raw 2048-dim sparse input -- this is what made the earlier raw-
    fingerprint MLP attempt overfit catastrophically (131k first-layer
    params vs 8725 rows); 50 dims is small enough for a small MLP to
    actually generalize.
  - Within-document demeaning of the TRAIN target (same "within" trick as
    take 2), since paper-to-paper assay noise dominates and swamps weaker
    effects otherwise. Evaluated back on raw pIC50 via
    train_grand_mean + model(features), same as take 2 -- no leakage, a new
    test document's own offset is never used.

Same 3 pooled conditions as before (per-genotype ridge, B, is unchanged and
not repeated here -- see h1_comparison_results.json):
  A3. Class-aware MLP  -- PCA fingerprint + REAL class one-hot
  C3. Random-grouping MLP -- PCA fingerprint + FAKE class one-hot (control)
  D3. No-class MLP     -- PCA fingerprint only
"""
import json
from pathlib import Path

import numpy as np

from class_map_rulebased import CLASS_MAP, CLASS_BUCKETS
from train_h1_comparison import load_data, one_hot_classes, random_mapping, pooled_metrics
from train_h1_within_doc import demean_within_document

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)
N_PCA = 50


def fit_pca(X_train, n_components):
    mu = X_train.mean(axis=0)
    Xc = X_train - mu
    # economy SVD -- Xc is (n, 2048), n ~ 8725, fine for numpy's svd
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    components = Vt[:n_components]  # (n_components, 2048)
    explained = (S[:n_components] ** 2).sum() / (S ** 2).sum()
    return mu, components, explained


def apply_pca(X, mu, components):
    return (X - mu) @ components.T


# ---------------- small MLP, pure numpy, with weight decay ----------------

def init_mlp(input_dim, hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.standard_normal((input_dim, hidden)) * np.sqrt(2.0 / input_dim),
        "b1": np.zeros(hidden),
        "W2": rng.standard_normal((hidden,)) * np.sqrt(2.0 / hidden),
        "b2": np.array(0.0),
    }


def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0.0)
    return a1 @ params["W2"] + params["b2"], z1, a1


def train_mlp(X_train, y_train, X_val, y_val, hidden=16, lr=3e-4, wd=3e-2,
              epochs=150, batch_size=256, patience=15, seed=0):
    n, d = X_train.shape
    mu, sigma = X_train.mean(axis=0), X_train.std(axis=0)
    sigma[sigma < 1e-3] = 1.0
    Xtr = (X_train - mu) / sigma
    Xva = (X_val - mu) / sigma

    params = init_mlp(d, hidden=hidden, seed=seed)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val, best_params, no_improve = np.inf, None, 0

    for epoch in range(epochs):
        order = RNG.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb, yb = Xtr[idx], y_train[idx]
            out, z1, a1 = forward(params, xb)
            err = out - yb
            B = len(idx)
            gW2 = a1.T @ err / B + wd * params["W2"]
            gb2 = err.mean()
            da1 = np.outer(err, params["W2"]) / B
            dz1 = da1 * (z1 > 0)
            gW1 = xb.T @ dz1 + wd * params["W1"]
            gb1 = dz1.sum(axis=0)
            grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
            t += 1
            for k in params:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * (grads[k] ** 2)
                mhat, vhat = m[k] / (1 - beta1 ** t), v[k] / (1 - beta2 ** t)
                params[k] = params[k] - lr * mhat / (np.sqrt(vhat) + eps)

        val_pred, _, _ = forward(params, Xva)
        val_mse = float(np.mean((val_pred - y_val) ** 2))
        if val_mse < best_val - 1e-5:
            best_val, best_params, no_improve = val_mse, {k: v_.copy() for k, v_ in params.items()}, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    return best_params, mu, sigma, best_val


def predict_mlp(params, mu, sigma, X):
    out, _, _ = forward(params, (X - mu) / sigma)
    return out


def train_pca_mlp(X, y, doc, split, class_oh=None, tag=""):
    tr, va, te = split == "train", split == "val", split == "test"

    pca_mu, components, explained = fit_pca(X[tr], N_PCA)
    Xp = apply_pca(X, pca_mu, components)
    if class_oh is not None:
        Xp = np.hstack([Xp, class_oh])

    y_train_demeaned = demean_within_document(y, doc, tr)
    grand_mean = y[tr].mean()

    params, mu, sigma, best_val_demeaned = train_mlp(
        Xp[tr], y_train_demeaned, Xp[va], y[va] - grand_mean)

    test_pred = grand_mean + predict_mlp(params, mu, sigma, Xp[te])
    metrics = pooled_metrics(y[te], test_pred)
    print(f"  [{tag}] PCA explained_var={explained:.3f}  "
          f"test n={metrics['n']} mse={metrics['mse']:.4f} mae={metrics['mae']:.4f}")
    return metrics


def main():
    X, y, genotype, split, mkey = load_data()
    d = np.load(HERE / "mgn_eligible_fingerprints.npz", allow_pickle=True)
    doc = d["document_key"]

    print(f"Loaded {len(y)} rows. Split sizes: "
          f"train={int((split=='train').sum())} val={int((split=='val').sum())} test={int((split=='test').sum())}")
    print(f"\nFitting PCA({N_PCA})-reduced, within-doc-demeaned MLPs:")

    metrics_d3 = train_pca_mlp(X, y, doc, split, class_oh=None,
                                tag="D3: no-class MLP")

    class_oh_real = one_hot_classes(genotype, CLASS_MAP)
    metrics_a3 = train_pca_mlp(X, y, doc, split, class_oh=class_oh_real,
                                tag="A3: class-aware MLP (real)")

    rand_map = random_mapping(np.unique(genotype), seed=0)
    class_oh_random = one_hot_classes(genotype, rand_map)
    metrics_c3 = train_pca_mlp(X, y, doc, split, class_oh=class_oh_random,
                                tag="C3: random-grouping MLP")

    results = {
        "A3_class_aware_pca_mlp": metrics_a3,
        "C3_random_grouping_pca_mlp": metrics_c3,
        "D3_no_class_pca_mlp": metrics_d3,
        "n_pca_components": N_PCA,
        "note": "Non-linear (small MLP) version of the within-doc-demeaned "
                "comparison in h1_within_doc_results.json, on PCA(50)-reduced "
                "fingerprints instead of the raw 2048-dim input (needed -- a "
                "raw-fingerprint MLP overfits badly with only 8725 train rows). "
                "Compare against A2/C2/D2 in h1_within_doc_results.json (ridge, "
                "same within-doc-demeaned setup): if a non-linear model lets "
                "class pull ahead of random/no-class where ridge couldn't, "
                "that's the signal class IS being left on the table by a "
                "linear model; if A3 still doesn't beat C3/D3, the earlier "
                "null looks more fundamental, not just a modeling-capacity "
                "artifact.",
    }
    with open(HERE / "h1_pca_mlp_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== H1, take 3: PCA + non-linear model ===")
    for name, m in [("A3: class-aware MLP (real)", metrics_a3),
                    ("C3: random-grouping MLP", metrics_c3),
                    ("D3: no-class MLP", metrics_d3)]:
        print(f"{name:30s} n={m['n']:4d}  MSE={m['mse']:.4f}  MAE={m['mae']:.4f}")
    print(f"\n(for reference, take 2 linear/ridge results: A2=1.270 C2=1.255 D2=1.253)")
    print(f"Full results written to {HERE / 'h1_pca_mlp_results.json'}")


if __name__ == "__main__":
    main()
