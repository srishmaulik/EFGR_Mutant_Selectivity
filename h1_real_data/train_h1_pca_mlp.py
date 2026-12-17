"""
H1, take 4 (supersedes take 3 in place -- same file, improved):

Take 3 found a non-linear model could catch a class effect ridge couldn't,
but that result got shaky once re-checked on the leakage-aware split
(h1_results_leakage_aware_split.json): real class's seed-to-seed MSE range
started overlapping with the random-grouping control's range. This version
tries to recover a cleaner signal two ways, instead of just adding model
complexity:

  1. assay_format as an explicit feature (biochemical / cellular / unknown).
     We already knew assay format is a big source of cross-document noise;
     giving the model that signal directly, instead of only averaging it
     out via within-document demeaning, should help it separate "this
     measurement is just noisier because of its assay" from "this is a real
     potency difference."
  2. Ensembling across model-init seeds instead of reporting one run. Take
     3's seed-sensitivity was itself evidence the single-seed estimate
     wasn't reliable -- report mean +/- std across N_SEEDS runs for every
     condition, so the comparison is honest about uncertainty instead of
     picking whichever seed looks best.

Runs on the LEAKAGE-AWARE split by default now (row_splits_leakage_aware.csv)
since that's the harder, more honest evaluation going forward; pass
split_file="row_splits.csv" to reproduce the original take-3 numbers.

Same pooled conditions as before (per-genotype ridge, B, is unchanged -- see
h1_comparison_results.json):
  A. Class-aware MLP      -- PCA fingerprint + assay_format + REAL class
  C. Random-grouping MLP  -- PCA fingerprint + assay_format + FAKE class (control)
  D. No-class MLP         -- PCA fingerprint + assay_format only
"""
import json
from pathlib import Path

import numpy as np

from class_map_rulebased import CLASS_MAP
from train_h1_comparison import load_data, one_hot_classes, random_mapping, pooled_metrics
from train_h1_within_doc import demean_within_document

HERE = Path(__file__).resolve().parent
N_PCA = 50
N_SEEDS = 5
DEFAULT_SPLIT_FILE = "row_splits_leakage_aware.csv"
ASSAY_CATEGORIES = ["biochemical", "cellular", "unknown"]


def fit_pca(X_train, n_components):
    mu = X_train.mean(axis=0)
    Xc = X_train - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    components = Vt[:n_components]
    explained = (S[:n_components] ** 2).sum() / (S ** 2).sum()
    return mu, components, explained


def apply_pca(X, mu, components):
    return (X - mu) @ components.T


def one_hot_assay_format(assay_format):
    out = np.zeros((len(assay_format), len(ASSAY_CATEGORIES)), dtype=np.float64)
    for i, cat in enumerate(ASSAY_CATEGORIES):
        out[:, i] = (assay_format == cat).astype(np.float64)
    return out


# ---------------- small MLP, pure numpy, with weight decay ----------------

def init_mlp(input_dim, hidden, seed):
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


def train_mlp(X_train, y_train, X_val, y_val, seed, hidden=16, lr=3e-4, wd=3e-2,
              epochs=150, batch_size=256, patience=15):
    n, d = X_train.shape
    mu, sigma = X_train.mean(axis=0), X_train.std(axis=0)
    sigma[sigma < 1e-3] = 1.0
    Xtr = (X_train - mu) / sigma
    Xva = (X_val - mu) / sigma

    rng = np.random.default_rng(seed)
    params = init_mlp(d, hidden=hidden, seed=seed)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val, best_params, no_improve = np.inf, None, 0

    for epoch in range(epochs):
        order = rng.permutation(n)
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
    return best_params, mu, sigma


def predict_mlp(params, mu, sigma, X):
    out, _, _ = forward(params, (X - mu) / sigma)
    return out


def train_pca_mlp_ensemble(X, y, doc, assay_oh, split, class_oh=None, tag="", n_seeds=N_SEEDS):
    tr, va, te = split == "train", split == "val", split == "test"

    pca_mu, components, explained = fit_pca(X[tr], N_PCA)
    Xp = apply_pca(X, pca_mu, components)
    Xp = np.hstack([Xp, assay_oh])
    if class_oh is not None:
        Xp = np.hstack([Xp, class_oh])

    y_train_demeaned = demean_within_document(y, doc, tr)
    grand_mean = y[tr].mean()

    mses, maes = [], []
    for seed in range(n_seeds):
        params, mu, sigma = train_mlp(Xp[tr], y_train_demeaned, Xp[va], y[va] - grand_mean, seed=seed)
        test_pred = grand_mean + predict_mlp(params, mu, sigma, Xp[te])
        m = pooled_metrics(y[te], test_pred)
        mses.append(m["mse"])
        maes.append(m["mae"])

    result = {
        "mse_mean": float(np.mean(mses)), "mse_std": float(np.std(mses)),
        "mse_min": float(np.min(mses)), "mse_max": float(np.max(mses)),
        "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes)),
        "n_seeds": n_seeds, "n_test": int(te.sum()), "pca_explained_var": float(explained),
    }
    print(f"  [{tag}] PCA explained_var={explained:.3f}  "
          f"test mse={result['mse_mean']:.4f}+/-{result['mse_std']:.4f} "
          f"(range {result['mse_min']:.4f}-{result['mse_max']:.4f})  "
          f"mae={result['mae_mean']:.4f}+/-{result['mae_std']:.4f}")
    return result


def main(split_file=DEFAULT_SPLIT_FILE):
    X, y, genotype, split, mkey = load_data(split_file=split_file)
    d = np.load(HERE / "mgn_eligible_fingerprints.npz", allow_pickle=True)
    doc = d["document_key"]
    assay_oh = one_hot_assay_format(d["assay_format"])

    print(f"Split file: {split_file}")
    print(f"Loaded {len(y)} rows. Split sizes: "
          f"train={int((split=='train').sum())} val={int((split=='val').sum())} test={int((split=='test').sum())}")
    print(f"\nFitting PCA({N_PCA}) + assay_format MLPs, ensembled over {N_SEEDS} seeds each:")

    result_d = train_pca_mlp_ensemble(X, y, doc, assay_oh, split, class_oh=None,
                                        tag="D: no-class MLP + assay_format")

    class_oh_real = one_hot_classes(genotype, CLASS_MAP)
    result_a = train_pca_mlp_ensemble(X, y, doc, assay_oh, split, class_oh=class_oh_real,
                                        tag="A: class-aware MLP (real) + assay_format")

    rand_map = random_mapping(np.unique(genotype), seed=0)
    class_oh_random = one_hot_classes(genotype, rand_map)
    result_c = train_pca_mlp_ensemble(X, y, doc, assay_oh, split, class_oh=class_oh_random,
                                        tag="C: random-grouping MLP + assay_format")

    results = {
        "split_file": split_file,
        "A_class_aware_pca_mlp_assay": result_a,
        "C_random_grouping_pca_mlp_assay": result_c,
        "D_no_class_pca_mlp_assay": result_d,
        "n_pca_components": N_PCA,
        "n_seeds_ensembled": N_SEEDS,
        "note": "Take 4: adds assay_format (biochemical/cellular/unknown) as an "
                "explicit feature, and reports mean+/-std MSE/MAE across "
                "N_SEEDS model-init seeds instead of a single run, since take "
                "3's single-seed numbers turned out to be seed-sensitive on "
                "the leakage-aware split (overlapping ranges between real and "
                "random class). Compare A vs C: if A's mse_mean is clearly "
                "below C's mse_mean by more than roughly one mse_std, that is "
                "a more statistically honest version of 'real class helps'.",
    }
    with open(HERE / "h1_pca_mlp_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== H1, take 4: PCA + assay_format + non-linear model, seed-ensembled ===")
    for name, r in [("A: class-aware (real)", result_a),
                    ("C: random-grouping", result_c),
                    ("D: no-class", result_d)]:
        print(f"{name:26s} MSE={r['mse_mean']:.4f}+/-{r['mse_std']:.4f}  MAE={r['mae_mean']:.4f}+/-{r['mae_std']:.4f}")

    gap = result_c["mse_mean"] - result_a["mse_mean"]
    pooled_std = (result_a["mse_std"] ** 2 + result_c["mse_std"] ** 2) ** 0.5
    print(f"\nA vs C mean MSE gap: {gap:+.4f}  (combined std: {pooled_std:.4f}) "
          f"-> {'clear separation' if abs(gap) > pooled_std else 'within noise of each other'}")
    print(f"\nFull results written to {HERE / 'h1_pca_mlp_results.json'}")


if __name__ == "__main__":
    main()
