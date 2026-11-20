"""
H1, take 2: same comparison as train_h1_comparison.py, but with the
paper-to-paper assay-offset noise removed before fitting, so the class
coefficient isn't fighting document-level noise during training.

Diagnosis from train_h1_comparison.py's results: document identity explains
~54% of train pIC50 variance, mutation class only ~14% -- and once you look
only WITHIN a single paper (so assay offset cancels out), class explains
~5.5% of what's left, in the biologically sensible direction. So the earlier
null result isn't "class doesn't matter" -- it's "class's effect is real but
small, and training on raw pIC50 across papers lets the much bigger paper-to-
paper noise swamp it."

Fix (the standard "within" / fixed-effects-regression trick): for TRAINING
only, subtract each training document's own mean pIC50 from its rows before
fitting ridge -- this purges the per-paper offset from the target the model
is trying to match, so the fitted fingerprint/class coefficients reflect the
real structure-activity/class relationship, not paper-to-paper calibration
differences. This uses only each row's OWN document's TRAIN-side labels, so
it's not leaking test information.

Evaluation is still on raw, non-centered pIC50 (so it's comparable to take 1):
since a brand-new test document's own baseline is unknown at prediction time
(that's the whole point of the document-grouped split), the fair prediction
is: train_grand_mean + fitted_slopes @ features. This is the standard way to
deploy a fixed-effects-trained model to new groups -- you can't recover a new
group's specific offset, but you're no longer letting training be corrupted
by other groups' offsets either.

Same 4 conditions as take 1, now all demeaned-at-train-time:
  A2. Class-aware, within-doc demeaned training
  C2. Random-grouping control, within-doc demeaned training
  D2. No-class, within-doc demeaned training
  B.  Per-genotype ridge, unchanged from take 1 (already has no document
      confound across genotypes to speak of at this scale, kept as-is for
      reference)
"""
import json
from pathlib import Path

import numpy as np

from class_map_rulebased import CLASS_MAP, CLASS_BUCKETS
from train_h1_comparison import (
    load_data, one_hot_classes, random_mapping, fit_ridge,
    train_per_genotype_ridge, pooled_metrics, ALPHAS,
)

HERE = Path(__file__).resolve().parent


def demean_within_document(y, doc, mask):
    """Subtract each document's own mean (computed only from rows in `mask`)
    from y, for rows in `mask`. Returns the demeaned y restricted to mask,
    plus nothing else -- callers never see other rows' labels."""
    y_sub = y[mask]
    doc_sub = doc[mask]
    out = np.empty_like(y_sub)
    for dk in np.unique(doc_sub):
        rows = doc_sub == dk
        out[rows] = y_sub[rows] - y_sub[rows].mean()
    return out


def train_within_doc_ridge(X, y, doc, split, alphas=ALPHAS, tag=""):
    tr, va, te = split == "train", split == "val", split == "test"
    y_train_demeaned = demean_within_document(y, doc, tr)
    grand_mean = y[tr].mean()

    best_alpha, best_val_mse, best_w = None, np.inf, None
    for a in alphas:
        w = fit_ridge(X[tr], y_train_demeaned, a)
        val_pred = grand_mean + X[va] @ w
        val_mse = float(np.mean((val_pred - y[va]) ** 2))
        if val_mse < best_val_mse:
            best_val_mse, best_alpha, best_w = val_mse, a, w

    test_pred = grand_mean + X[te] @ best_w
    metrics = pooled_metrics(y[te], test_pred)
    print(f"  [{tag}] best alpha={best_alpha}  val_mse={best_val_mse:.4f}  "
          f"test n={metrics['n']} mse={metrics['mse']:.4f} mae={metrics['mae']:.4f}")
    return metrics, best_alpha, best_w


def main():
    X, y, genotype, split, mkey = load_data()
    d = np.load(HERE / "mgn_eligible_fingerprints.npz", allow_pickle=True)
    doc = d["document_key"]

    print(f"Loaded {len(y)} rows. Split sizes: "
          f"train={int((split=='train').sum())} val={int((split=='val').sum())} test={int((split=='test').sum())}")
    print("\nFitting within-document-demeaned ridge models:")

    # D2: no-class, demeaned
    metrics_d2, alpha_d2, w_d2 = train_within_doc_ridge(
        X, y, doc, split, tag="D2: no-class, within-doc demeaned")

    # A2: class-aware (real class), demeaned
    class_oh_real = one_hot_classes(genotype, CLASS_MAP)
    Xa = np.hstack([X, class_oh_real])
    metrics_a2, alpha_a2, w_a2 = train_within_doc_ridge(
        Xa, y, doc, split, tag="A2: class-aware (real), within-doc demeaned")

    # C2: random-grouping control, demeaned
    rand_map = random_mapping(np.unique(genotype), seed=0)
    class_oh_random = one_hot_classes(genotype, rand_map)
    Xc = np.hstack([X, class_oh_random])
    metrics_c2, alpha_c2, w_c2 = train_within_doc_ridge(
        Xc, y, doc, split, tag="C2: random-grouping, within-doc demeaned")

    # B: per-genotype, unchanged (reference only)
    pred_b_full, per_genotype_info = train_per_genotype_ridge(X, y, genotype, split)
    te = split == "test"
    metrics_b = pooled_metrics(y[te], pred_b_full[te])
    print(f"  [B: per-genotype ridge (unchanged, reference)]  "
          f"test n={metrics_b['n']} mse={metrics_b['mse']:.4f} mae={metrics_b['mae']:.4f}")

    # Pull out the fitted coefficients on the 6 class one-hot columns, for A2 and
    # C2 -- this directly answers "does the model assign the real classes a
    # different baseline shift than it assigns the fake ones?"
    class_coefs_real = dict(zip(CLASS_BUCKETS, w_a2[-len(CLASS_BUCKETS):]))
    class_coefs_random = dict(zip(CLASS_BUCKETS, w_c2[-len(CLASS_BUCKETS):]))

    results = {
        "A2_class_aware_within_doc": metrics_a2,
        "B_per_genotype_ridge_unchanged": metrics_b,
        "C2_random_grouping_within_doc": metrics_c2,
        "D2_no_class_within_doc": metrics_d2,
        "alphas_chosen": {"A2": alpha_a2, "C2": alpha_c2, "D2": alpha_d2},
        "class_coefficients_real_mapping": class_coefs_real,
        "class_coefficients_random_mapping": class_coefs_random,
        "note": "Same comparison as h1_comparison_results.json, but trained on "
                "y with each training document's own mean subtracted first "
                "(removes paper-to-paper assay-offset noise from the training "
                "signal). Evaluated on raw pIC50 via train_grand_mean + "
                "fitted_slopes @ features, since a new test document's own "
                "offset is genuinely unknown at prediction time. Compare "
                "class_coefficients_real_mapping (should show biologically "
                "sensible spread -- WT lowest, resistance classes highest) "
                "against class_coefficients_random_mapping (should be "
                "near-flat/noise) to see whether the real class labels are "
                "doing real work once assay noise is controlled for.",
    }
    with open(HERE / "h1_within_doc_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== H1, take 2: within-document-demeaned training ===")
    for name, m in [("A2: class-aware (real), demeaned", metrics_a2),
                    ("B: per-genotype (unchanged)", metrics_b),
                    ("C2: random-grouping, demeaned", metrics_c2),
                    ("D2: no-class, demeaned", metrics_d2)]:
        print(f"{name:34s} n={m['n']:4d}  MSE={m['mse']:.4f}  MAE={m['mae']:.4f}")

    print("\nFitted class-column coefficients (the baseline shift the model "
          "assigns each class, after fingerprint effects):")
    print(f"  {'class':16s} {'real-mapping coef':>20s} {'random-mapping coef':>22s}")
    for b in CLASS_BUCKETS:
        print(f"  {b:16s} {class_coefs_real[b]:20.3f} {class_coefs_random[b]:22.3f}")

    print(f"\nFull results written to {HERE / 'h1_within_doc_results.json'}")


if __name__ == "__main__":
    main()
