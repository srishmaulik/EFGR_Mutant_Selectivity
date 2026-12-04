"""
H1, "embedding" model: replaces take-4's PCA(50)+MLP (train_h1_pca_mlp.py)
with a learned-embedding encoder + gated head, ported from the architecture
Srish pushed for H3 (h3_selectivity/models/nn_models.py: DeepMorganPhyschemEncoder
+ GatedHeadMLP, arm="class_delta") -- see nn_models_np.py for exactly what was
ported, what was dropped (the physchem branch -- needs rdkit, not installed
here), and why.

Same leakage-aware split, same rule-based class map, same assay_format feature,
and the same A (real class) vs C (random-grouping control) vs D (no-class)
comparison as train_h1_pca_mlp.py, so these numbers are directly comparable to
h1_pca_mlp_results.json. The difference is the model: instead of PCA(50) + a
16-unit single-hidden-layer MLP on top, the fingerprint now goes through a
learned 2048->256->128->128 encoder (z_drug), and genotypes within a class get
their own small, L2-shrunk correction on top of their class's head (the
"class_delta" mechanism) instead of a flat one-hot class feature.
"""
import json
from pathlib import Path

import numpy as np

from class_map_rulebased import CLASS_MAP, CLASS_BUCKETS
from train_h1_comparison import load_data, random_mapping, pooled_metrics
from train_h1_within_doc import demean_within_document
from nn_models_np import EncoderGatedMLP, AdamState

HERE = Path(__file__).resolve().parent
N_SEEDS = 5
DEFAULT_SPLIT_FILE = "row_splits_leakage_aware.csv"
ASSAY_CATEGORIES = ["biochemical", "cellular", "unknown"]
LAM = 0.05
LR = 1e-3
WD = 1e-2
EPOCHS = 300
PATIENCE = 30
BATCH = 64


def one_hot_assay_format(assay_format):
    out = np.zeros((len(assay_format), len(ASSAY_CATEGORIES)), dtype=np.float64)
    for i, cat in enumerate(ASSAY_CATEGORIES):
        out[:, i] = (assay_format == cat).astype(np.float64)
    return out


def gate_indices(genotype, mapping):
    """genotype -> index into CLASS_BUCKETS (the "gate"), matching
    one_hot_classes' bucket logic in train_h1_comparison.py."""
    idx = {b: i for i, b in enumerate(CLASS_BUCKETS)}
    out = np.zeros(len(genotype), dtype=np.int64)
    for i, g in enumerate(genotype):
        cls = mapping.get(g, "") or "Unclassed"
        out[i] = idx[cls]
    return out


def one_hot(idx, n):
    out = np.zeros((len(idx), n), dtype=np.float64)
    out[np.arange(len(idx)), idx] = 1.0
    return out


def geno_indices(genotype):
    uniq = sorted(np.unique(genotype).tolist())
    lookup = {g: i for i, g in enumerate(uniq)}
    return np.array([lookup[g] for g in genotype], dtype=np.int64), len(uniq)


def train_one_seed(X, y_demeaned, y_val, assay_oh, geno_oh, gate_oh, n_gates, use_geno, n_geno,
                    tr, va, te, grand_mean, seed, hparams=None, return_model=False, y_train_actual=None,
                    frozen_geno_idx=None):
    hp = dict(enc_widths=(256, 128), hidden_dims=(64, 32), bit_dropout=0.2, head_dropout=0.15,
              lr=LR, wd=WD, lam=LAM, epochs=EPOCHS, patience=PATIENCE, batch=BATCH)
    if hparams:
        hp.update(hparams)

    model = EncoderGatedMLP(seed=seed, n_gates=n_gates, use_geno=use_geno, n_geno=n_geno,
                             n_bits=X.shape[1], n_assay=assay_oh.shape[1],
                             enc_widths=hp["enc_widths"], hidden_dims=hp["hidden_dims"],
                             bit_dropout=hp["bit_dropout"], head_dropout=hp["head_dropout"])
    opt = AdamState(model.params(), wd_params=set(model.encoder_params), lr=hp["lr"], wd=hp["wd"])
    rng = np.random.default_rng(seed + 1000)

    Xtr, assay_tr, geno_tr, gate_tr = X[tr], assay_oh[tr], (geno_oh[tr] if use_geno else None), gate_oh[tr]
    ytr = y_demeaned
    Xva, assay_va, geno_va, gate_va = X[va], assay_oh[va], (geno_oh[va] if use_geno else None), gate_oh[va]
    yva = y_val

    n = Xtr.shape[0]
    best_val, best_params, no_improve = np.inf, None, 0

    for epoch in range(hp["epochs"]):
        order = rng.permutation(n)
        for start in range(0, n, hp["batch"]):
            bidx = order[start:start + hp["batch"]]
            b_geno = geno_tr[bidx] if use_geno else None
            out, cache = model.forward(Xtr[bidx], assay_tr[bidx], b_geno, gate_tr[bidx],
                                        rng=rng, training=True)
            err = out - ytr[bidx]
            Bn = len(bidx)
            d_output = err / Bn  # mean-squared-error gradient, mean-scaled
            grads = model.backward(2.0 * d_output, cache)  # d(e^2)/de = 2e
            if use_geno:
                grads["Wdelta"] = grads["Wdelta"] + hp["lam"] * model.penalty_grad()
                if frozen_geno_idx is not None:
                    # These genotypes are the only member of their class bucket, so
                    # the class gate and the genotype delta carry identical
                    # information -- two knobs for one fact. That redundancy makes
                    # the split between them unstable (fits train fine, doesn't
                    # generalize). Freezing their delta at its zero-init lets class
                    # alone carry the signal, with no information lost.
                    grads["Wdelta"][frozen_geno_idx, :] = 0.0
            opt.step(model, grads)

        val_out, _ = model.forward(Xva, assay_va, geno_va, gate_va, training=False)
        val_mse = float(np.mean((val_out - yva) ** 2))
        if val_mse < best_val - 1e-5:
            best_val, best_params, no_improve = val_mse, {k: v.copy() for k, v in model.params().items()}, 0
        else:
            no_improve += 1
            if no_improve >= hp["patience"]:
                break

    model.set_params(best_params)
    Xte, assay_te, geno_te, gate_te = X[te], assay_oh[te], (geno_oh[te] if use_geno else None), gate_oh[te]
    test_out, _ = model.forward(Xte, assay_te, geno_te, gate_te, training=False)
    test_pred = grand_mean + test_out

    train_out, _ = model.forward(Xtr, assay_tr, geno_tr, gate_tr, training=False)
    train_pred = grand_mean + train_out
    train_mse = float(np.mean((train_pred - y_train_actual) ** 2)) if y_train_actual is not None else None

    if return_model:
        return test_pred, best_val, model, grand_mean
    return test_pred, best_val, train_mse


def train_condition(X, y, doc, assay_oh, split, gate_idx, n_gates, use_geno, geno_oh, n_geno,
                     tag, n_seeds=N_SEEDS, hparams=None, frozen_geno_idx=None):
    tr, va, te = split == "train", split == "val", split == "test"
    gate_oh = one_hot(gate_idx, n_gates)

    y_train_demeaned = demean_within_document(y, doc, tr)
    grand_mean = y[tr].mean()
    y_val_centered = y[va] - grand_mean

    mses, maes, val_losses, train_mses = [], [], [], []
    for seed in range(n_seeds):
        test_pred, best_val, train_mse = train_one_seed(
            X, y_train_demeaned, y_val_centered,
            assay_oh, geno_oh, gate_oh, n_gates, use_geno, n_geno,
            tr, va, te, grand_mean, seed=seed, hparams=hparams, y_train_actual=y[tr],
            frozen_geno_idx=frozen_geno_idx)
        m = pooled_metrics(y[te], test_pred)
        mses.append(m["mse"])
        maes.append(m["mae"])
        val_losses.append(best_val)
        train_mses.append(train_mse)
        print(f"    seed={seed} train_mse={train_mse:.4f} best_val_mse={best_val:.4f} "
              f"test_mse={m['mse']:.4f} test_mae={m['mae']:.4f}")

    result = {
        "mse_mean": float(np.mean(mses)), "mse_std": float(np.std(mses)),
        "mse_min": float(np.min(mses)), "mse_max": float(np.max(mses)),
        "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes)),
        "train_mse_mean": float(np.mean(train_mses)), "train_mse_std": float(np.std(train_mses)),
        "val_mse_mean": float(np.mean(val_losses)), "val_mse_std": float(np.std(val_losses)),
        "n_seeds": n_seeds, "n_test": int(te.sum()), "n_train": int(tr.sum()), "n_val": int(va.sum()),
    }
    print(f"  [{tag}] train mse={result['train_mse_mean']:.4f}+/-{result['train_mse_std']:.4f}  "
          f"val mse={result['val_mse_mean']:.4f}+/-{result['val_mse_std']:.4f}  "
          f"test mse={result['mse_mean']:.4f}+/-{result['mse_std']:.4f} "
          f"(range {result['mse_min']:.4f}-{result['mse_max']:.4f})  "
          f"mae={result['mae_mean']:.4f}+/-{result['mae_std']:.4f}")
    return result


def main(split_file=DEFAULT_SPLIT_FILE, n_seeds=N_SEEDS):
    X, y, genotype, split, mkey = load_data(split_file=split_file)
    d = np.load(HERE / "mgn_eligible_fingerprints.npz", allow_pickle=True)
    doc = d["document_key"]
    assay_oh = one_hot_assay_format(d["assay_format"])
    geno_idx, n_geno = geno_indices(genotype)
    geno_oh = one_hot(geno_idx, n_geno)

    print(f"Split file: {split_file}")
    print(f"Loaded {len(y)} rows. Split sizes: "
          f"train={int((split=='train').sum())} val={int((split=='val').sum())} test={int((split=='test').sum())}")
    print(f"{n_geno} unique genotypes, {len(CLASS_BUCKETS)} class buckets.")
    print("\nFitting encoder+gated-head MLPs (Srish's H3 architecture, ported to numpy, "
          f"retrained on H1's own split), ensembled over {n_seeds} seeds each:")

    print("\n-- D: no-class (single gate, no geno delta) --")
    gate_d = np.zeros(len(y), dtype=np.int64)
    result_d = train_condition(X, y, doc, assay_oh, split, gate_d, n_gates=1,
                                use_geno=False, geno_oh=None, n_geno=0,
                                tag="D: no-class embed-MLP", n_seeds=n_seeds)

    print("\n-- A: class-aware (real class gate + per-genotype delta) --")
    gate_a = gate_indices(genotype, CLASS_MAP)
    # Genotypes that are the sole member of their real class bucket (currently
    # just WT): for these, class and genotype carry identical information, so
    # the gate and the delta are two knobs for one fact. Freeze their delta at
    # zero so class alone carries the signal -- see train_one_seed for why.
    uniq_genotypes = sorted(np.unique(genotype).tolist())
    bucket_of = {g: (CLASS_MAP.get(g, "") or "Unclassed") for g in uniq_genotypes}
    bucket_members = {}
    for g, b in bucket_of.items():
        bucket_members.setdefault(b, []).append(g)
    singleton_genotypes = [members[0] for members in bucket_members.values() if len(members) == 1]
    frozen_idx_a = np.array([uniq_genotypes.index(g) for g in singleton_genotypes], dtype=np.int64)
    print(f"Singleton-genotype classes (genotype delta frozen for condition A): {singleton_genotypes}")
    result_a = train_condition(X, y, doc, assay_oh, split, gate_a, n_gates=len(CLASS_BUCKETS),
                                use_geno=True, geno_oh=geno_oh, n_geno=n_geno,
                                tag="A: class-aware embed-MLP (real class)", n_seeds=n_seeds,
                                frozen_geno_idx=frozen_idx_a)

    print("\n-- C: random-grouping control (fake class gate + per-genotype delta) --")
    rand_map = random_mapping(np.unique(genotype), seed=0)
    gate_c = gate_indices(genotype, rand_map)
    result_c = train_condition(X, y, doc, assay_oh, split, gate_c, n_gates=len(CLASS_BUCKETS),
                                use_geno=True, geno_oh=geno_oh, n_geno=n_geno,
                                tag="C: random-grouping embed-MLP", n_seeds=n_seeds)

    results = {
        "split_file": split_file,
        "A_class_aware_embed_mlp": result_a,
        "C_random_grouping_embed_mlp": result_c,
        "D_no_class_embed_mlp": result_d,
        "n_seeds_ensembled": n_seeds,
        "architecture": "ported from h3_selectivity/models/nn_models.py "
                         "(DeepMorganPhyschemEncoder + GatedHeadMLP, arm=class_delta); "
                         "physchem branch dropped (needs rdkit, not installed here); "
                         "retrained on H1's own leakage-aware split and rule-based class map.",
        "note": "Compare to h1_pca_mlp_results.json (take-4, PCA(50)+MLP) for the "
                "architecture-change effect at matched split/class-map. Compare A vs C "
                "here the same way as before: if A's mse_mean is clearly below C's by "
                "more than ~one mse_std, real class-sharing is earning its keep.",
    }
    with open(HERE / "h1_embed_mlp_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== H1, embed-MLP (Srish's H3 architecture, retrained on H1) ===")
    for name, r in [("A: class-aware (real)", result_a),
                    ("C: random-grouping", result_c),
                    ("D: no-class", result_d)]:
        print(f"{name:26s} MSE={r['mse_mean']:.4f}+/-{r['mse_std']:.4f}  MAE={r['mae_mean']:.4f}+/-{r['mae_std']:.4f}")
    print(f"\nFull results written to {HERE / 'h1_embed_mlp_results.json'}")


if __name__ == "__main__":
    main()
