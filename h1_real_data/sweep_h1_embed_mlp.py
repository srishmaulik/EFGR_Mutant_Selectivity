"""
Small hyperparameter sweep for the embed-MLP (nn_models_np.EncoderGatedMLP),
searched on VAL MSE only (test set untouched), single seed per candidate with
a shorter training budget for speed. Then re-runs the full 5-seed A/C/D
ensemble with the winning config at the normal training budget and rewrites
h1_embed_mlp_results.json.
"""
import json
from pathlib import Path

import numpy as np

from class_map_rulebased import CLASS_MAP, CLASS_BUCKETS
from train_h1_comparison import load_data, random_mapping, pooled_metrics
from train_h1_within_doc import demean_within_document
from train_h1_embed_mlp import (one_hot_assay_format, gate_indices, one_hot, geno_indices,
                                 train_one_seed, train_condition, DEFAULT_SPLIT_FILE)

HERE = Path(__file__).resolve().parent
SEARCH_EPOCHS = 120
SEARCH_PATIENCE = 15

CANDIDATES = [
    dict(name="default", enc_widths=(256, 128), hidden_dims=(64, 32), head_dropout=0.15, lr=1e-3, lam=0.05, wd=1e-2),
    dict(name="smaller_encoder", enc_widths=(128, 64), hidden_dims=(64, 32), head_dropout=0.15, lr=1e-3, lam=0.05, wd=1e-2),
    dict(name="bigger_encoder", enc_widths=(512, 256), hidden_dims=(64, 32), head_dropout=0.15, lr=1e-3, lam=0.05, wd=1e-2),
    dict(name="more_dropout", enc_widths=(256, 128), hidden_dims=(64, 32), head_dropout=0.3, lr=1e-3, lam=0.05, wd=1e-2),
    dict(name="lower_lr", enc_widths=(256, 128), hidden_dims=(64, 32), head_dropout=0.15, lr=3e-4, lam=0.05, wd=1e-2),
    dict(name="stronger_delta_penalty", enc_widths=(256, 128), hidden_dims=(64, 32), head_dropout=0.15, lr=1e-3, lam=0.2, wd=1e-2),
    dict(name="weaker_delta_penalty", enc_widths=(256, 128), hidden_dims=(64, 32), head_dropout=0.15, lr=1e-3, lam=0.01, wd=1e-2),
    dict(name="less_wd", enc_widths=(256, 128), hidden_dims=(64, 32), head_dropout=0.15, lr=1e-3, lam=0.05, wd=1e-3),
]


def search(X, y, doc, assay_oh, split, gate_idx, n_gates, geno_oh, n_geno):
    tr, va, te = split == "train", split == "val", split == "test"
    gate_oh = one_hot(gate_idx, n_gates)
    y_train_demeaned = demean_within_document(y, doc, tr)
    grand_mean = y[tr].mean()
    y_val_centered = y[va] - grand_mean

    results = []
    for cand in CANDIDATES:
        hp = {k: v for k, v in cand.items() if k != "name"}
        hp["epochs"], hp["patience"] = SEARCH_EPOCHS, SEARCH_PATIENCE
        test_pred, best_val, _ = train_one_seed(
            X, y_train_demeaned, y_val_centered, assay_oh, geno_oh, gate_oh,
            n_gates, True, n_geno, tr, va, te, grand_mean, seed=0, hparams=hp)
        m = pooled_metrics(y[te], test_pred)
        print(f"  {cand['name']:24s} val_mse={best_val:.4f} test_mse(1 seed)={m['mse']:.4f}")
        results.append({"name": cand["name"], "hparams": hp, "val_mse": best_val, "test_mse_1seed": m["mse"]})
    return results


def main():
    X, y, genotype, split, mkey = load_data(split_file=DEFAULT_SPLIT_FILE)
    d = np.load(HERE / "mgn_eligible_fingerprints.npz", allow_pickle=True)
    doc = d["document_key"]
    assay_oh = one_hot_assay_format(d["assay_format"])
    geno_idx, n_geno = geno_indices(genotype)
    geno_oh = one_hot(geno_idx, n_geno)
    gate_a = gate_indices(genotype, CLASS_MAP)
    n_gates = len(CLASS_BUCKETS)

    print(f"Searching {len(CANDIDATES)} hyperparameter candidates on condition A "
          f"(real class), 1 seed each, capped at {SEARCH_EPOCHS} epochs / patience {SEARCH_PATIENCE}, "
          "selecting by val MSE:\n")
    search_results = search(X, y, doc, assay_oh, split, gate_a, n_gates, geno_oh, n_geno)
    best = min(search_results, key=lambda r: r["val_mse"])
    print(f"\nBest by val MSE: {best['name']}  val_mse={best['val_mse']:.4f}  {best['hparams']}")

    best_hp = best["hparams"]
    print(f"\nRe-running full 5-seed A/C/D ensemble with winning config ({best['name']}):\n")

    print("-- D: no-class (single gate, no geno delta) --")
    gate_d = np.zeros(len(y), dtype=np.int64)
    result_d = train_condition(X, y, doc, assay_oh, split, gate_d, n_gates=1,
                                use_geno=False, geno_oh=None, n_geno=0,
                                tag="D: no-class embed-MLP (tuned)", hparams=best_hp)

    print("\n-- A: class-aware (real class gate + per-genotype delta) --")
    result_a = train_condition(X, y, doc, assay_oh, split, gate_a, n_gates=n_gates,
                                use_geno=True, geno_oh=geno_oh, n_geno=n_geno,
                                tag="A: class-aware embed-MLP (tuned)", hparams=best_hp)

    print("\n-- C: random-grouping control (fake class gate + per-genotype delta) --")
    rand_map = random_mapping(np.unique(genotype), seed=0)
    gate_c = gate_indices(genotype, rand_map)
    result_c = train_condition(X, y, doc, assay_oh, split, gate_c, n_gates=n_gates,
                                use_geno=True, geno_oh=geno_oh, n_geno=n_geno,
                                tag="C: random-grouping embed-MLP (tuned)", hparams=best_hp)

    out = {
        "split_file": DEFAULT_SPLIT_FILE,
        "hyperparameter_search": {
            "search_epochs": SEARCH_EPOCHS, "search_patience": SEARCH_PATIENCE,
            "candidates": search_results, "winner": best["name"], "winning_hparams": best_hp,
        },
        "A_class_aware_embed_mlp": result_a,
        "C_random_grouping_embed_mlp": result_c,
        "D_no_class_embed_mlp": result_d,
        "n_seeds_ensembled": 5,
        "architecture": "ported from h3_selectivity/models/nn_models.py "
                         "(DeepMorganPhyschemEncoder + GatedHeadMLP, arm=class_delta); "
                         "physchem branch dropped (needs rdkit, not installed here); "
                         "retrained on H1's own leakage-aware split and rule-based class map; "
                         "hyperparameters re-tuned on val MSE (see hyperparameter_search).",
    }
    with open(HERE / "h1_embed_mlp_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== H1, embed-MLP, tuned ===")
    for name, r in [("A: class-aware (real)", result_a),
                    ("C: random-grouping", result_c),
                    ("D: no-class", result_d)]:
        print(f"{name:26s} MSE={r['mse_mean']:.4f}+/-{r['mse_std']:.4f}  MAE={r['mae_mean']:.4f}+/-{r['mae_std']:.4f}")
    print(f"\nFull results written to {HERE / 'h1_embed_mlp_results.json'}")


if __name__ == "__main__":
    main()
