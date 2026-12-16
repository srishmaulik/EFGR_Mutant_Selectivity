"""Evaluation metrics (MAE, MSE, Pearson and Spearman) and the paired paper-level bootstrap."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config as cfg

N_BOOT = 2000


def _doc_sums(df, pred):
    # Per document: sum |error|, sum error^2, pair count. Sorted by document id, so two
    # models scored on the same df line up document for document.
    err = np.asarray(pred, dtype=float) - df["delta"].to_numpy(dtype=float)
    per_pair = pd.DataFrame({"doc": df["document_key"].to_numpy(),
                             "abs": np.abs(err), "sq": err ** 2, "n": 1.0})
    sums = per_pair.groupby("doc", sort=True).sum()
    return sums["abs"].to_numpy(), sums["sq"].to_numpy(), sums["n"].to_numpy()


def _weights(n_docs, n_boot, seed):
    # Row r = one resample: how many times each document was drawn (counts add to n_docs).
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_docs, np.full(n_docs, 1.0 / n_docs), size=n_boot)


def _ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(df, pred_col, n_boot=N_BOOT, seed=cfg.SEED):
    nan = float("nan")
    out = {"n_pairs": len(df), "n_docs": df["document_key"].nunique(),
           "mae": nan, "mae_lo": nan, "mae_hi": nan,
           "rmse": nan, "rmse_lo": nan, "rmse_hi": nan,
           "bias": nan, "spearman": nan}
    if len(df) == 0:
        return out
    pred = df[pred_col].to_numpy(dtype=float)
    y = df["delta"].to_numpy(dtype=float)
    abs_s, sq_s, n_s = _doc_sums(df, pred)
    out["mae"] = float(abs_s.sum() / n_s.sum())
    out["rmse"] = float(np.sqrt(sq_s.sum() / n_s.sum()))
    out["bias"] = float((pred - y).mean())
    if len(df) > 2 and np.ptp(pred) > 0 and np.ptp(y) > 0:
        out["spearman"] = float(spearmanr(y, pred)[0])
    n_docs = len(n_s)
    if n_docs >= 2:
        w = _weights(n_docs, n_boot, seed)      # shape (n_boot, n_docs)
        den = w @ n_s                           # pairs in each resample
        out["mae_lo"], out["mae_hi"] = _ci((w @ abs_s) / den)
        out["rmse_lo"], out["rmse_hi"] = _ci(np.sqrt((w @ sq_s) / den))
    return out


def paired_mae_diff(df, pred_a, pred_b, n_boot=N_BOOT, seed=cfg.SEED):
    # MAE(a) - MAE(b): NEGATIVE means model A is better. Same document draws for both.
    abs_a, _, n_s = _doc_sums(df, df[pred_a].to_numpy(dtype=float))
    abs_b, _, _ = _doc_sums(df, df[pred_b].to_numpy(dtype=float))
    diff = float(abs_a.sum() / n_s.sum() - abs_b.sum() / n_s.sum())
    n_docs = len(n_s)
    if n_docs < 2:
        return diff, float("nan"), float("nan")
    w = _weights(n_docs, n_boot, seed)
    den = w @ n_s
    lo, hi = _ci((w @ abs_a) / den - (w @ abs_b) / den)
    return diff, lo, hi


def standard_strata(df):
    # df = EXACT rows of one split. Each value is a boolean mask over df's rows.
    strata = {
        "all": pd.Series(True, index=df.index),
        "unseen_compound": df["unseen_compound"],
        "matched_format": df["assay_format"].isin(["both_biochemical", "both_cellular"]),
        "mismatch_cellular_mut": df["mismatch_direction"] == "cellular_mut",
        "mismatch_biochemical_mut": df["mismatch_direction"] == "biochemical_mut",
    }
    for c in cfg.CLASS_ORDER:
        strata["class=" + c] = df["class"] == c
    # Leave-one-document-out check: 3R without the paper behind 19 mismatches.
    strata["3R_without_flagged_doc"] = ((df["class"] == "T790M-like-3R")
                                        & (df["document_key"] != cfg.FLAGGED_3R_DOC))
    return strata


def evaluate_strata(df, pred_col, strata=None, **kw):
    strata = strata if strata is not None else standard_strata(df)
    rows = [{"stratum": name, **summarize(df[mask], pred_col, **kw)}
            for name, mask in strata.items()]
    return pd.DataFrame(rows)