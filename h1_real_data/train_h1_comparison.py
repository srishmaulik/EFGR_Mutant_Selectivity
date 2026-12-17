"""
H1 comparison: does sharing data by the REAL Robichaux mutation class help
predict potency (pIC50) more than sharing via (a) no grouping at all, or
(b) an arbitrary/random grouping with the same structure?

All four models are ridge regression on the same 2048-bit Morgan fingerprints
(alpha chosen per model on the val split), differing only in what's appended
to the features / how rows are pooled -- so the comparison isolates the
effect of class-sharing itself, not model capacity or optimization noise.

  A. Class-aware ridge   -- fingerprint + REAL class one-hot, one pooled model
  B. Per-genotype ridge  -- fingerprint only, one separate model per genotype
                            (no sharing across genotypes at all)
  C. Random-grouping ridge -- fingerprint + FAKE class one-hot (each genotype
                            randomly assigned to one of the same 6 buckets,
                            fixed seed), one pooled model -- same architecture
                            as A, but the grouping carries no biological
                            meaning. This is the control for A.
  D. No-class ridge      -- fingerprint only, one pooled model, no class
                            information at all (floor baseline / sanity check)

If A beats both C and D by a real margin, real class-sharing is doing
something a generic "more pooled data" effect wouldn't. If A is close to C,
class-sharing isn't earning its keep over any other grouping.

All four are evaluated on the SAME held-out test rows (pooled MSE/MAE).
"""
import csv
import json
from pathlib import Path

import numpy as np

from class_map_rulebased import CLASS_MAP, CLASS_BUCKETS

HERE = Path(__file__).resolve().parent
ALPHAS = (1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)


def load_data(split_file="row_splits.csv"):
    d = np.load(HERE / "mgn_eligible_fingerprints.npz", allow_pickle=True)
    X = d["X"].astype(np.float64)
    y = d["pActivity"].astype(np.float64)
    genotype = d["genotype_label"]
    mkey = d["measurement_key"]

    split_by_key = {}
    with open(HERE / split_file, newline="") as f:
        for row in csv.DictReader(f):
            split_by_key[row["measurement_key"]] = row["split"]
    split = np.array([split_by_key[k] for k in mkey])
    return X, y, genotype, split, mkey


def one_hot_classes(genotype, mapping):
    idx = {b: i for i, b in enumerate(CLASS_BUCKETS)}
    out = np.zeros((len(genotype), len(CLASS_BUCKETS)), dtype=np.float64)
    for i, g in enumerate(genotype):
        cls = mapping.get(g, "") or "Unclassed"
        out[i, idx[cls]] = 1.0
    return out


def random_mapping(genotypes_unique, seed=0):
    rng = np.random.default_rng(seed)
    buckets = [b for b in CLASS_BUCKETS if b != "Unclassed"]
    return {g: rng.choice(buckets) for g in genotypes_unique}


def fit_ridge(X, y, alpha):
    n, d = X.shape
    A = X.T @ X + alpha * np.eye(d)
    b = X.T @ y
    return np.linalg.solve(A, b)


def pooled_metrics(y_true, y_pred):
    mask = ~np.isnan(y_pred)
    if mask.sum() == 0:
        return {"n": 0, "mse": None, "mae": None}
    err = y_pred[mask] - y_true[mask]
    return {"n": int(mask.sum()), "mse": float(np.mean(err ** 2)), "mae": float(np.mean(np.abs(err)))}


def train_pooled_ridge(X, y, split, alphas=ALPHAS, tag=""):
    tr, va, te = split == "train", split == "val", split == "test"
    best_alpha, best_val_mse, best_w = None, np.inf, None
    for a in alphas:
        w = fit_ridge(X[tr], y[tr], a)
        val_mse = float(np.mean((X[va] @ w - y[va]) ** 2))
        if val_mse < best_val_mse:
            best_val_mse, best_alpha, best_w = val_mse, a, w
    pred_test = X[te] @ best_w
    metrics = pooled_metrics(y[te], pred_test)
    print(f"  [{tag}] best alpha={best_alpha}  val_mse={best_val_mse:.4f}  "
          f"test n={metrics['n']} mse={metrics['mse']:.4f} mae={metrics['mae']:.4f}")
    return metrics, best_alpha


def train_per_genotype_ridge(X, y, genotype, split, alphas=ALPHAS):
    preds = np.full(len(y), np.nan)
    per_genotype_info = {}
    for g in np.unique(genotype):
        mask = genotype == g
        tr = mask & (split == "train")
        va = mask & (split == "val")
        te = mask & (split == "test")
        if tr.sum() < 5:
            per_genotype_info[g] = {"status": "too_few_train_rows", "n_train": int(tr.sum())}
            continue
        best_alpha, best_val_mse, best_w = None, np.inf, None
        for a in alphas:
            w = fit_ridge(X[tr], y[tr], a)
            if va.sum() > 0:
                val_mse = float(np.mean((X[va] @ w - y[va]) ** 2))
            else:
                val_mse = float(np.mean((X[tr] @ w - y[tr]) ** 2))
            if val_mse < best_val_mse:
                best_val_mse, best_alpha, best_w = val_mse, a, w
        if te.sum() > 0:
            preds[te] = X[te] @ best_w
        per_genotype_info[g] = {
            "status": "ok", "alpha": best_alpha, "n_train": int(tr.sum()),
            "n_val": int(va.sum()), "n_test": int(te.sum()),
        }
    return preds, per_genotype_info


def main():
    X, y, genotype, split, mkey = load_data()
    print(f"Loaded {len(y)} rows. Split sizes: "
          f"train={int((split=='train').sum())} val={int((split=='val').sum())} test={int((split=='test').sum())}")

    print("\nFitting models (ridge alpha chosen on val split for each):")

    # D: no-class floor baseline
    metrics_d, alpha_d = train_pooled_ridge(X, y, split, tag="D: no-class ridge (fingerprint only)")

    # A: class-aware (real Robichaux class)
    class_oh_real = one_hot_classes(genotype, CLASS_MAP)
    Xa = np.hstack([X, class_oh_real])
    metrics_a, alpha_a = train_pooled_ridge(Xa, y, split, tag="A: class-aware ridge (real class)")

    # C: random-grouping control (same architecture as A, fake classes)
    rand_map = random_mapping(np.unique(genotype), seed=0)
    class_oh_random = one_hot_classes(genotype, rand_map)
    Xc = np.hstack([X, class_oh_random])
    metrics_c, alpha_c = train_pooled_ridge(Xc, y, split, tag="C: random-grouping ridge (fake class)")

    # B: per-genotype (no sharing at all)
    pred_b_full, per_genotype_info = train_per_genotype_ridge(X, y, genotype, split)
    te = split == "test"
    metrics_b = pooled_metrics(y[te], pred_b_full[te])
    print(f"  [B: per-genotype ridge]  test n={metrics_b['n']} mse={metrics_b['mse']:.4f} mae={metrics_b['mae']:.4f}")

    results = {
        "A_class_aware_ridge": metrics_a,
        "B_per_genotype_ridge": metrics_b,
        "C_random_grouping_ridge": metrics_c,
        "D_no_class_ridge": metrics_d,
        "alphas_chosen": {"A": alpha_a, "C": alpha_c, "D": alpha_d},
        "note": "lower mse/mae is better. B's n may be < A/C/D's n because some "
                "genotypes have too few train rows to fit a per-genotype model "
                "(see per_genotype_info.json). Compare A vs C to isolate whether "
                "REAL class-sharing beats an arbitrary grouping with the same "
                "structure; compare A vs D to see whether class info helps at all "
                "over a single pooled model.",
        "random_class_assignment_used_for_C": rand_map,
    }

    with open(HERE / "h1_comparison_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(HERE / "per_genotype_info.json", "w") as f:
        json.dump(per_genotype_info, f, indent=2)

    print("\n=== H1 comparison (held-out test set, pooled) ===")
    for name, m in [("A: class-aware ridge", metrics_a),
                    ("B: per-genotype ridge", metrics_b),
                    ("C: random-grouping ridge", metrics_c),
                    ("D: no-class ridge", metrics_d)]:
        print(f"{name:28s} n={m['n']:4d}  MSE={m['mse']:.4f}  MAE={m['mae']:.4f}")

    print(f"\nFull results written to {HERE / 'h1_comparison_results.json'}")
    print(f"Per-genotype fit details written to {HERE / 'per_genotype_info.json'}")


if __name__ == "__main__":
    main()
