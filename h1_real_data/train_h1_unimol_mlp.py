"""
Same encoder+gated-head architecture and A/C/D comparison as
train_h1_embed_mlp.py, but swapping in Uni-Mol pretrained molecular
embeddings (unimol_embeddings.npz, produced by featurize_unimol.py) in place
of the 2048-bit Morgan fingerprint as the per-molecule feature.

Nothing about the model architecture changes -- EncoderGatedMLP's first
layer (Wbit) already takes an arbitrary-width input vector, so the same
2048->256->128->128 encoder and gated head just run on Uni-Mol's embedding
width instead. The one real difference: Uni-Mol's embedding dimensions are
continuous, roughly-standardized floats (not sparse 0/1 bits), so features
are z-scored here using train-split statistics only (fit on train rows,
applied to val/test) to avoid leaking test-set statistics into the
normalization -- the Morgan bits didn't need this since they're already on a
comparable 0/1 scale.

Run featurize_unimol.py first to produce unimol_embeddings.npz (that step
needs torch/rdkit/unimol_tools, not available in this sandbox -- run it on
a machine that has them). This script only needs numpy, same as everything
else in h1_real_data/.

Results are directly comparable to h1_embed_mlp_results.json (same split,
same class map, same A/C/D setup -- only the molecule features differ) and,
one more hop back, to h1_pca_mlp_results.json (take-4).
"""
import json
from pathlib import Path

import numpy as np

from class_map_rulebased import CLASS_MAP, CLASS_BUCKETS
from train_h1_comparison import random_mapping, pooled_metrics
from train_h1_within_doc import demean_within_document
from train_h1_embed_mlp import (
    one_hot_assay_format, gate_indices, one_hot, geno_indices, train_condition,
)

HERE = Path(__file__).resolve().parent
N_SEEDS = 5
DEFAULT_SPLIT_FILE = "row_splits_leakage_aware.csv"
EMBED_FILE = "unimol_embeddings.npz"


def load_data_unimol(split_file=DEFAULT_SPLIT_FILE, embed_file=EMBED_FILE):
    import csv
    d = np.load(HERE / embed_file, allow_pickle=True)
    X = d["X"].astype(np.float64)
    y = d["pActivity"].astype(np.float64)
    genotype = d["genotype_label"]
    mkey = d["measurement_key"]

    split_by_key = {}
    with open(HERE / split_file, newline="") as f:
        for row in csv.DictReader(f):
            split_by_key[row["measurement_key"]] = row["split"]
    split = np.array([split_by_key[k] for k in mkey])
    return X, y, genotype, split, mkey, d


def zscore_train_fit(X, train_mask, eps=1e-8):
    """Fit mean/std on train rows only, apply to all rows. A constant-valued
    (zero-variance on train) column is left unscaled (divided by 1) rather
    than blown up by a near-zero std."""
    mu = X[train_mask].mean(axis=0)
    sigma = X[train_mask].std(axis=0)
    sigma_safe = np.where(sigma < eps, 1.0, sigma)
    return (X - mu) / sigma_safe


def main(split_file=DEFAULT_SPLIT_FILE, embed_file=EMBED_FILE, n_seeds=N_SEEDS):
    X_raw, y, genotype, split, mkey, d = load_data_unimol(split_file, embed_file)
    tr_mask = split == "train"
    X = zscore_train_fit(X_raw, tr_mask)

    doc = d["document_key"]
    assay_oh = one_hot_assay_format(d["assay_format"])
    geno_idx, n_geno = geno_indices(genotype)
    geno_oh = one_hot(geno_idx, n_geno)

    print(f"Split file: {split_file}  |  embedding file: {embed_file}  |  embed dim: {X.shape[1]}")
    print(f"Loaded {len(y)} rows. Split sizes: "
          f"train={int((split=='train').sum())} val={int((split=='val').sum())} test={int((split=='test').sum())}")
    print(f"{n_geno} unique genotypes, {len(CLASS_BUCKETS)} class buckets.")
    print(f"\nFitting encoder+gated-head MLPs on Uni-Mol embeddings "
          f"(z-scored on train-split stats), ensembled over {n_seeds} seeds each:")

    print("\n-- D: no-class (single gate, no geno delta) --")
    gate_d = np.zeros(len(y), dtype=np.int64)
    result_d = train_condition(X, y, doc, assay_oh, split, gate_d, n_gates=1,
                                use_geno=False, geno_oh=None, n_geno=0,
                                tag="D: no-class uni-mol MLP", n_seeds=n_seeds)

    print("\n-- A: class-aware (real class gate + per-genotype delta) --")
    gate_a = gate_indices(genotype, CLASS_MAP)
    # Genotypes that are the sole member of their real class bucket (currently
    # just WT) get the same information twice (class and genotype coincide),
    # which destabilizes training -- freeze their delta at zero. See
    # train_h1_embed_mlp.py's train_one_seed for the full explanation.
    uniq_genotypes = sorted(np.unique(genotype).tolist())
    bucket_of = {g: (CLASS_MAP.get(g, "") or "Unclassed") for g in uniq_genotypes}
    bucket_members = {}
    for g, b in bucket_of.items():
        bucket_members.setdefault(b, []).append(g)
    singleton_genotypes = [m[0] for m in bucket_members.values() if len(m) == 1]
    frozen_idx_a = np.array([uniq_genotypes.index(g) for g in singleton_genotypes], dtype=np.int64)
    print(f"Singleton-genotype classes (genotype delta frozen for condition A): {singleton_genotypes}")
    result_a = train_condition(X, y, doc, assay_oh, split, gate_a, n_gates=len(CLASS_BUCKETS),
                                use_geno=True, geno_oh=geno_oh, n_geno=n_geno,
                                tag="A: class-aware uni-mol MLP (real class)", n_seeds=n_seeds,
                                frozen_geno_idx=frozen_idx_a)

    print("\n-- C: random-grouping control (fake class gate + per-genotype delta) --")
    rand_map = random_mapping(np.unique(genotype), seed=0)
    gate_c = gate_indices(genotype, rand_map)
    result_c = train_condition(X, y, doc, assay_oh, split, gate_c, n_gates=len(CLASS_BUCKETS),
                                use_geno=True, geno_oh=geno_oh, n_geno=n_geno,
                                tag="C: random-grouping uni-mol MLP", n_seeds=n_seeds)

    results = {
        "split_file": split_file,
        "embed_file": embed_file,
        "embed_dim": int(X.shape[1]),
        "A_class_aware_unimol_mlp": result_a,
        "C_random_grouping_unimol_mlp": result_c,
        "D_no_class_unimol_mlp": result_d,
        "n_seeds_ensembled": n_seeds,
        "architecture": "Same encoder+gated-head architecture as h1_embed_mlp_results.json, "
                         "but the per-molecule feature is a pretrained Uni-Mol embedding "
                         "(z-scored on train stats) instead of a 2048-bit Morgan fingerprint.",
        "note": "Compare mse_mean here to h1_embed_mlp_results.json (Morgan+encoder) at the "
                "same split/class-map to see whether Uni-Mol's pretrained 3D-aware features "
                "beat a 2D fingerprint for this task. Compare A vs C here the same way as "
                "before to check the real-class-sharing finding still holds with this feature.",
    }
    with open(HERE / "h1_unimol_mlp_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== H1, Uni-Mol embedding MLP ===")
    for name, r in [("A: class-aware (real)", result_a),
                    ("C: random-grouping", result_c),
                    ("D: no-class", result_d)]:
        print(f"{name:26s} MSE={r['mse_mean']:.4f}+/-{r['mse_std']:.4f}  MAE={r['mae_mean']:.4f}+/-{r['mae_std']:.4f}")
    print(f"\nFull results written to {HERE / 'h1_unimol_mlp_results.json'}")


if __name__ == "__main__":
    main()
