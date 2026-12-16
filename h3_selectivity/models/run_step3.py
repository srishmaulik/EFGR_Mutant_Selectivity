"""H3 paired-model workflow: tunes embedding size and delta penalty, then fits and scores the selectivity model."""
import numpy as np
import pandas as pd
import torch

from . import config as cfg, data, features, groupings, metrics, nn_data, nn_models, train
from .baselines import fit_means, predict_means

SEEDS = [0, 1, 2, 3, 4]
EMBED_DIMS = [16, 32, 64, 128]
LAMS = [0.01, 0.1, 1.0]          # strength of the L2 on delta; huge lam ~ the class-only model


def prepare():
    d = data.load()
    feats, scaler = features.build(d)
    ex = d.exact.reset_index(drop=True)
    geno_map, n_geno = groupings.make_grouping("singleton", ex)
    bits, phys = nn_data.mol_tensors(feats, scaler)
    parts = {s: ex[ex["split"] == s] for s in ["train", "val", "test"]}
    T = {s: nn_data.split_tensors(p, feats, geno_map) for s, p in parts.items()}
    return ex, feats, bits, phys, n_geno, parts, T


def run_config(embed_dim, lam, seed, bits, phys, n_geno, T, y_mean, init="default", e_std=0.1):
    train.set_seed(seed)
    enc = nn_models.MorganPhyschemEncoder(bits, phys, embed_dim=embed_dim)
    model = nn_models.HierResidual(enc, len(cfg.CLASS_ORDER), n_geno, y_mean=y_mean, e_std=e_std)
    nn_models.init_weights(model, init)     # after the model exists, after set_seed
    info = train.fit(model, T["train"], T["val"], lam=lam, seed=seed)
    return model, info

def sweep(bits, phys, n_geno, T, y_mean):
    rows = []
    for dim in EMBED_DIMS:
        for lam in LAMS:
            maes = [run_config(dim, lam, s, bits, phys, n_geno, T, y_mean)[1]["best_val_mae"]
                    for s in SEEDS]
            rows.append({"embed_dim": dim, "lam": lam, "val_mae": np.mean(maes),
                         "val_se": np.std(maes, ddof=1) / np.sqrt(len(maes))})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    best = res.loc[res["val_mae"].idxmin()]
    # One-standard-error rule: among configs within 1 SE of the best, take the simplest.
    ok = res[res["val_mae"] <= best["val_mae"] + best["val_se"]]
    pick = ok.sort_values(["embed_dim", "lam"], ascending=[True, False]).iloc[0]
    return res, int(pick["embed_dim"]), float(pick["lam"])


def export_embeddings(model, feats, path):
    model.eval()
    with torch.no_grad():
        z = model.encoder(torch.arange(len(feats.ids))).numpy()   # one 32-D row per molecule
    np.savez(path, ik14=np.array(feats.ids), z=z)


if __name__ == "__main__":
    ex, feats, bits, phys, n_geno, parts, T = prepare()
    y_mean = float(parts["train"]["delta"].mean())
    res, dim, lam = sweep(bits, phys, n_geno, T, y_mean)
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(cfg.OUT_DIR / "step3_sweep_val.csv", index=False)
    print(f"chosen on validation: embed_dim={dim}, lam={lam}")

    # Only now touch test: refit the chosen config (same seeds) and predict.
    scored = predict_means(ex, fit_means(parts["train"]))
    models = []
    for s in SEEDS:
        model, _ = run_config(dim, lam, s, bits, phys, n_geno, T, y_mean)
        models.append(model)
        for split in ["val", "test"]:
            scored.loc[parts[split].index, f"pred_seed{s}"] = train.predict(model, T[split])
    seed_cols = [f"pred_seed{s}" for s in SEEDS]
    scored["pred_hier"] = scored[seed_cols].mean(axis=1)   # ensemble: average of 5 seeds

    test = scored[scored["split"] == "test"]
    print("per-seed test MAE:", [round(float(np.abs(test[c] - test["delta"]).mean()), 3) for c in seed_cols])
    for split in ["val", "test"]:
        part = scored[scored["split"] == split]
        res_s = metrics.evaluate_strata(part, "pred_hier")
        res_s.to_csv(cfg.OUT_DIR / f"step3_{split}_strata.csv", index=False)
        print(split, "\n", res_s[["stratum", "n_pairs", "n_docs", "mae", "mae_lo", "mae_hi", "bias", "spearman"]].round(3).to_string(index=False))
    for other in ["pred_global_mean", "pred_class_mean"]:
        print("MAE diff (hier - %s), test:" % other, np.round(metrics.paired_mae_diff(test, "pred_hier", other), 3))
        u = test[test["unseen_compound"]]
        print("   unseen compounds:", np.round(metrics.paired_mae_diff(u, "pred_hier", other), 3))
    # Embeddings from seed 0 only: different seeds rotate the latent space, so don't mix them.
    export_embeddings(models[0], feats, cfg.OUT_DIR / "z_drug_supervised_seed0.npz")