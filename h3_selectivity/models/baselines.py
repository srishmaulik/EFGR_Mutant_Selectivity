"""Simple baselines for H3 selectivity: global, per-class and per-genotype training means."""
import numpy as np
import pandas as pd

from . import config as cfg, data, metrics

def fit_means(train): # train = EXACT rows of the train split only. Nothing from val/test is touched.
    return {
        "global": float(train["delta"].mean()),
        "by_class": train.groupby("class")["delta"].mean().to_dict(),
        "by_genotype": train.groupby("mutant_genotype")["delta"].mean().to_dict(),
    }

def predict_means(df, means):
    out = df.copy()
    out["pred_global_mean"] = means["global"]
    # map() looks up each row's class in the dict; a class unseen in train becomes NaN,
    # and fillna() replaces it with the global mean.
    out["pred_class_mean"] = out["class"].map(means["by_class"]).fillna(means["global"])
    geno = out["mutant_genotype"].map(means["by_genotype"])
    # Record which level answered, so you can report how often each fallback fired.
    out["geno_fallback"] = np.where(
        geno.notna(), "genotype",
        np.where(out["class"].isin(means["by_class"]), "class", "global"))
    out["pred_genotype_mean"] = geno.fillna(out["pred_class_mean"])
    return out

MEAN_COLS = ["pred_global_mean", "pred_class_mean", "pred_genotype_mean"]

def run(n_boot=metrics.N_BOOT):
    d = data.load()
    ex = d.exact                                  # EXACT pairs only, as planned
    train = ex[ex["split"] == "train"]
    scored = predict_means(ex, fit_means(train))
    frames = []
    for split in ["val", "test"]:
        part = scored[scored["split"] == split]
        for col in MEAN_COLS:
            res = metrics.evaluate_strata(part, col, n_boot=n_boot)
            res.insert(0, "model", col)
            res.insert(0, "split", split)
            frames.append(res)
    return pd.concat(frames, ignore_index=True), scored


if __name__ == "__main__":
    results, scored = run()
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(cfg.OUT_DIR / "baselines_means.csv", index=False)
    print(results[results["stratum"] == "all"].round(3).to_string(index=False))
    test = scored[scored["split"] == "test"]
    print("\ngenotype-mean fallbacks on test:\n", test["geno_fallback"].value_counts())
    # Negative difference = the first model has the lower MAE.
    print("class - global MAE on test:", metrics.paired_mae_diff(
        test, "pred_class_mean", "pred_global_mean"))
    print("genotype - class MAE on test:", metrics.paired_mae_diff(
        test, "pred_genotype_mean", "pred_class_mean"))