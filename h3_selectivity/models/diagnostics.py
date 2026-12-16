"""Post-hoc diagnostics for the H3 model: ensemble test predictions, nearest-train similarity and within-document correlation."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from . import config as cfg, metrics, train
from .run_step3 import prepare, run_config, SEEDS

DIM, LAM = 128, 1.0   # chosen on validation; do not change after seeing test


def ensemble_test_pred(T_used, bits, phys, n_geno, y_mean, seeds):
    preds = []
    for s in seeds:
        model, _ = run_config(DIM, LAM, s, bits, phys, n_geno, T_used, y_mean)
        preds.append(train.predict(model, T_used["test"]))
    return np.mean(preds, axis=0)          # average of the seeds' predictions


def max_tanimoto_to_train(test, train_df, feats, bits):
    # Tanimoto similarity = shared bits / total bits on in either molecule (0 to 1).
    B = bits.numpy()
    tr_rows = sorted({feats.index[k] for k in train_df["ik14"]})
    te_rows = [feats.index[k] for k in test["ik14"]]
    A, Tr = B[te_rows], B[tr_rows]
    inter = A @ Tr.T                                  # shared bits for every test/train pair
    union = A.sum(1)[:, None] + Tr.sum(1)[None, :] - inter
    return (inter / union).max(axis=1)                # best-matching training molecule


def within_doc_spearman(df, col, min_n=5):
    vals = []
    for _, g in df.groupby("document_key"):
        if len(g) >= min_n and g["delta"].nunique() > 1 and g[col].nunique() > 1:
            vals.append(spearmanr(g["delta"], g[col])[0])
    return len(vals), (float(np.median(vals)) if vals else float("nan"))


if __name__ == "__main__":
    ex, feats, bits, phys, n_geno, parts, T = prepare()
    y_mean = float(parts["train"]["delta"].mean())
    test = parts["test"].copy()                       # same row order as T["test"]
    test["pred_global_mean"] = y_mean
    test["pred_hier"] = ensemble_test_pred(T, bits, phys, n_geno, y_mean, SEEDS)

    # 1. Label-shuffle control: scramble the TRAIN targets only (val stays real).
    g = torch.Generator().manual_seed(123)
    y_tr = T["train"]["y"]
    T_shuf = {**T, "train": {**T["train"], "y": y_tr[torch.randperm(len(y_tr), generator=g)]}}
    test["pred_shuffled"] = ensemble_test_pred(T_shuf, bits, phys, n_geno, y_mean, SEEDS[:3])
    for c in ["pred_global_mean", "pred_hier", "pred_shuffled"]:
        s = metrics.summarize(test, c)
        print(f"{c:17s} test MAE {s['mae']:.3f} [{s['mae_lo']:.3f}, {s['mae_hi']:.3f}]")

    # 2. MAE by similarity to the nearest training molecule.
    test["max_sim"] = max_tanimoto_to_train(test, parts["train"], feats, bits)
    test["sim_bin"] = pd.cut(test["max_sim"], [0, 0.5, 0.7, 0.9, 1.0001], right=False)
    for b, part in test.groupby("sim_bin", observed=True):
        s = metrics.summarize(part, "pred_hier")
        base = metrics.summarize(part, "pred_global_mean")
        d = metrics.paired_mae_diff(part, "pred_hier", "pred_global_mean")
        print(f"sim {b}: {s['n_pairs']} pairs, {s['n_docs']} docs, hier {s['mae']:.3f}, "
              f"global {base['mae']:.3f}, diff {np.round(d, 3)}")

    # 3. Ranking inside each paper (documents with at least 5 pairs).
    n, med = within_doc_spearman(test, "pred_hier")
    print(f"within-document Spearman: median {med:.2f} over {n} of {test['document_key'].nunique()} documents")
    test.to_csv(cfg.OUT_DIR / "step3_test_predictions.csv", index=False)