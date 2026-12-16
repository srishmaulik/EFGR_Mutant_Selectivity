"""Step 1 run for the frozen Uni-Mol features: fixed train-to-validation fit with hashes recorded."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import subprocess

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import config as cfg, data_h1, features, features_unimol, groupings, nn_data_h1, nn_models, train
from .nn_models_unimol import DeepUniMolPhyschemEncoder


OUT_DIR = cfg.OUT_DIR / "h1_embeddings" / "step1_unimol"
UNIMOL_NPZ = cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls.npz"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _compound_union(*frames):
    cols = ["resolved_compound_id", "ik14", "smiles"]
    return pd.concat([df[cols] for df in frames], ignore_index=True).drop_duplicates()


def prepare(seed=0, unimol_npz=UNIMOL_NPZ):
    h1 = data_h1.load()
    train_df = h1.rows[h1.rows["split"].eq("train")].reset_index(drop=True)
    val_df = h1.rows[h1.rows["split"].eq("val")].reset_index(drop=True)
    assert len(train_df) == 6670 and len(val_df) == 1002
    feats = features.featurize(_compound_union(train_df, val_df))
    phys_scaler = features.fit_scaler(feats, train_df["ik14"])
    _, phys = nn_data_h1.mol_tensors(feats, phys_scaler)
    emb_raw = features_unimol.align_embeddings(feats, unimol_npz)
    emb_scaler = features_unimol.fit_scaler(feats, emb_raw, train_df["ik14"])
    emb = torch.from_numpy(features_unimol.apply_scaler(emb_raw, emb_scaler))
    map_df = pd.concat([train_df, val_df], ignore_index=True)
    group_map, n_gates = groupings.make_grouping("class", map_df, seed=seed, col="genotype_label")
    geno_map, n_geno = groupings.make_grouping("singleton", map_df, col="genotype_label")
    token_map = groupings.token_map(map_df, col="genotype_label")
    paper_map = nn_data_h1.build_paper_map(train_df)
    tensors = {
        "train": nn_data_h1.split_tensors_h1(train_df, feats, group_map, geno_map, token_map, paper_map),
        "val": nn_data_h1.split_tensors_h1(val_df, feats, group_map, geno_map, token_map, paper_map),
    }
    assert tensors["val"]["paper"].eq(0).all()
    return train_df, val_df, feats, phys_scaler, emb_scaler, emb, phys, group_map, n_gates, geno_map, n_geno, token_map, tensors


def predict(model, tensors):
    model.eval()
    with torch.no_grad():
        return model(tensors)


def fit_step1(model, tensors, lr=1e-3, wd=1e-4, epochs=300, patience=30, batch=64, seed=0):
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "weight_decay": wd},
                             {"params": rest, "weight_decay": 0.0}], lr=lr)
    g = torch.Generator().manual_seed(seed)
    tr = tensors["train"]
    best = {"mae": float("inf"), "state": None, "epoch": -1, "train_loss": None, "val_mse": None}
    bad = 0
    rows = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(tr["y"]), generator=g)
        for i in range(0, len(perm), batch):
            b = {k: v[perm[i:i + batch]] for k, v in tr.items()}
            loss = F.mse_loss(model(b), b["y"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        train_pred = predict(model, tensors["train"])
        val_pred = predict(model, tensors["val"])
        train_loss = float(F.mse_loss(train_pred, tensors["train"]["y"]).item())
        val_err = val_pred - tensors["val"]["y"]
        val_mae = float(val_err.abs().mean().item())
        val_mse = float((val_err * val_err).mean().item())
        rows.append({"epoch": epoch, "train_loss": train_loss, "val_mae": val_mae, "val_mse": val_mse})
        if val_mae < best["mae"] - 1e-4:
            best = {"mae": val_mae, "state": copy.deepcopy(model.state_dict()),
                    "epoch": epoch, "train_loss": train_loss, "val_mse": val_mse}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])
    model.eval()
    return {"best": best, "early_stop_epoch": rows[-1]["epoch"], "log": pd.DataFrame(rows)}


def prediction_frame(df, pred):
    return pd.DataFrame({"document_key": df["document_key"].to_numpy(), "ik14": df["ik14"].to_numpy(),
                         "genotype": df["genotype_label"].to_numpy(), "class": df["class"].to_numpy(),
                         "y_true": df["pIC50"].to_numpy(dtype="float32"),
                         "y_pred": pred.detach().numpy()})


def run_seed(seed, prefix="", unimol_npz=UNIMOL_NPZ):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, val_df, feats, phys_scaler, emb_scaler, emb, phys, group_map, n_gates, geno_map, n_geno, token_map, tensors = prepare(seed, unimol_npz)
    encoder = DeepUniMolPhyschemEncoder(emb, phys, d=128, widths=(256, 128), bit_dropout=0.2)
    model = nn_models.GatedHeadMLP(encoder, n_gates, n_assay=len(cfg.H1_FORMATS), n_geno=n_geno,
                                  n_tokens=0, hidden_dim=64, n_hidden=2, dropout=0.15,
                                  y_mean=float(tensors["train"]["y"].mean()))
    info = fit_step1(model, tensors, lr=1e-3, wd=1e-4, seed=seed)
    stem = f"{prefix}" if prefix else ""
    paths = {"checkpoint": OUT_DIR / f"{stem}checkpoint.pt",
             "epoch_log": OUT_DIR / f"{stem}epoch_log.csv",
             "train_predictions": OUT_DIR / f"{stem}train_predictions.csv",
             "val_predictions": OUT_DIR / f"{stem}val_predictions.csv",
             "scaler": OUT_DIR / f"{stem}unimol_scaler.json"}
    info["log"].to_csv(paths["epoch_log"], index=False)
    features_unimol.save_scaler(emb_scaler, paths["scaler"])
    torch.save({"state_dict": model.state_dict(), "best_epoch": info["best"]["epoch"],
                "early_stop_epoch": info["early_stop_epoch"], "best_train_loss": info["best"]["train_loss"],
                "best_val_mae": info["best"]["mae"], "best_val_mse": info["best"]["val_mse"],
                "geno_map": geno_map, "group_map": group_map, "phys_scaler": phys_scaler,
                "unimol_scaler": emb_scaler}, paths["checkpoint"])
    prediction_frame(train_df, predict(model, tensors["train"])).to_csv(paths["train_predictions"], index=False)
    prediction_frame(val_df, predict(model, tensors["val"])).to_csv(paths["val_predictions"], index=False)
    return info, paths, train_df, val_df, emb.shape[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--unimol-npz", default=str(UNIMOL_NPZ))
    args = p.parse_args()
    all_val = []
    infos = []
    for seed in args.seeds:
        prefix = f"seed{seed}_" if len(args.seeds) > 1 else ""
        info, paths, train_df, val_df, emb_dim = run_seed(seed, prefix=prefix, unimol_npz=args.unimol_npz)
        infos.append({"seed": seed, "best_epoch": info["best"]["epoch"], "early_stop_epoch": info["early_stop_epoch"],
                      "best_train_loss": info["best"]["train_loss"], "best_val_mae": info["best"]["mae"],
                      "best_val_mse": info["best"]["val_mse"]})
        all_val.append(pd.read_csv(paths["val_predictions"])["y_pred"].to_numpy())
        print("data_h1.load(): PASS")
        print({"train": len(train_df), "val": len(val_df)})
        print(infos[-1])
        print(paths)
    if len(args.seeds) > 1:
        avg = pd.read_csv(OUT_DIR / f"seed{args.seeds[0]}_val_predictions.csv")
        avg["y_pred"] = np.mean(np.stack(all_val), axis=0)
        avg.to_csv(OUT_DIR / "ensemble_val_predictions.csv", index=False)
    version = importlib.metadata.version("unimol_tools") if importlib.metadata.packages_distributions().get("unimol_tools") else "unknown"
    manifest = {"unimol_tools_version": version, "embedding_size": int(emb_dim), "seeds": args.seeds,
                "git_commit": git_hash(), "unimol_npz_sha256": sha256_file(args.unimol_npz),
                "split_sha256": sha256_file(cfg.SPLIT_PATH), "runs": infos}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
