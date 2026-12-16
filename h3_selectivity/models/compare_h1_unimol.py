"""Compares the Step 1 Morgan and Uni-Mol H1 runs on the same rows."""
import numpy as np
import pandas as pd

from . import config as cfg, data_h1


MORGAN = cfg.OUT_DIR / "h1_embeddings" / "step1"
UNIMOL = cfg.OUT_DIR / "h1_embeddings" / "step1_unimol"


def corr(y, pred, spearman=False):
    y = pd.Series(y).rank().to_numpy() if spearman else np.asarray(y, dtype=float)
    pred = pd.Series(pred).rank().to_numpy() if spearman else np.asarray(pred, dtype=float)
    return np.nan if np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])


def metrics(df):
    err = df["y_pred"] - df["y_true"]
    return {"n": len(df), "mae": float(np.abs(err).mean()), "mse": float((err * err).mean()),
            "pearson": corr(df["y_true"], df["y_pred"]),
            "spearman": corr(df["y_true"], df["y_pred"], True), "bias": float(err.mean())}


def paired_mae_bootstrap(a, b, B=2000, seed=0):
    docs = np.array(sorted(a["document_key"].unique()))
    rng = np.random.default_rng(seed)
    ea = (a["y_pred"] - a["y_true"]).abs().to_numpy()
    eb = (b["y_pred"] - b["y_true"]).abs().to_numpy()
    by_doc = {d: np.where(a["document_key"].to_numpy() == d)[0] for d in docs}
    diffs = []
    for _ in range(B):
        sample = rng.choice(docs, size=len(docs), replace=True)
        idx = np.concatenate([by_doc[d] for d in sample])
        diffs.append(float(ea[idx].mean() - eb[idx].mean()))
    return float(ea.mean() - eb.mean()), np.percentile(diffs, [2.5, 97.5]).tolist()


def compare():
    m_val = pd.read_csv(MORGAN / "step1_val_predictions.csv")
    u_val = pd.read_csv(UNIMOL / "val_predictions.csv")
    keys = ["document_key", "ik14", "genotype", "y_true"]
    assert m_val[keys].equals(u_val[keys]), "Morgan and Uni-Mol val rows are not aligned"
    h1 = data_h1.load()
    train_ik14 = set(h1.rows.loc[h1.rows["split"].eq("train"), "ik14"].astype(str))
    rows = []
    for name, df in [("morgan", m_val), ("unimol", u_val)]:
        rows.append({"model": name, "stratum": "overall", **metrics(df)})
        unseen = df[~df["ik14"].astype(str).isin(train_ik14)]
        rows.append({"model": name, "stratum": "unseen_compound", **metrics(unseen)})
        for cls, part in df.groupby("class", sort=True):
            rows.append({"model": name, "stratum": "class=" + cls, **metrics(part)})
    out = pd.DataFrame(rows)
    diff, ci = paired_mae_bootstrap(u_val, m_val)
    train_rows = []
    for name, path in [("morgan", MORGAN / "step1_train_predictions.csv"), ("unimol", UNIMOL / "train_predictions.csv")]:
        train_rows.append({"model": name, **metrics(pd.read_csv(path))})
    out.to_csv(UNIMOL / "compare_h1_unimol.csv", index=False)
    print(out.to_string(index=False))
    print("train:", train_rows)
    print("paired MAE diff UniMol-Morgan:", {"diff": diff, "ci95": ci})


if __name__ == "__main__":
    compare()
