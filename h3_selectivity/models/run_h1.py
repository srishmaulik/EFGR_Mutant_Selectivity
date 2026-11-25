import json
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import config as cfg, data_h1, groupings, nn_data_h1, nn_models, train


ENC_WIDTHS = [(256, 128), (512, 256), (1024, 512)]
D_EMBED = 128
HIDDEN_DIMS = [32, 64, 128, 256]
N_HIDDEN = [1, 2, 3]
DROPOUTS = [0.0, 0.1, 0.2]
ARMS = ["class", "singleton", "exon", "random", "global", "class_delta", "compositional"]


def _maps_for_arm(arm, h1, seed):
    rows = h1.rows
    if arm == "class_delta":
        group_map, n_gates = groupings.make_grouping("class", rows, seed=seed, col="genotype_label")
    elif arm == "compositional":
        group_map, n_gates = groupings.make_grouping("global", rows, seed=seed, col="genotype_label")
    else:
        group_map, n_gates = groupings.make_grouping(arm, rows, seed=seed, col="genotype_label")
    geno_map, n_geno = groupings.make_grouping("singleton", rows, col="genotype_label")
    tok_map = groupings.token_map(rows, col="genotype_label")
    paper_map = nn_data_h1.build_paper_map(rows[rows["split"].eq("train")])
    return group_map, n_gates, geno_map, n_geno, tok_map, paper_map


def prepare_h1(arm="class", seed=cfg.SEED, include_test=False):
    assert arm in ARMS, arm
    h1 = data_h1.load()
    feats, scaler = data_h1.build_h1(h1)
    bits, phys = nn_data_h1.mol_tensors(feats, scaler)
    group_map, n_gates, geno_map, n_geno, tok_map, paper_map = _maps_for_arm(arm, h1, seed)
    keep_splits = {"train", "val"} | ({"test"} if include_test else set())
    tensors = {split: nn_data_h1.split_tensors_h1(part.reset_index(drop=True), feats, group_map,
                                                  geno_map, tok_map, paper_map)
               for split, part in h1.rows.groupby("split", sort=False)}
    tensors = {split: t for split, t in tensors.items() if split in keep_splits}
    return h1, feats, scaler, bits, phys, group_map, n_gates, geno_map, n_geno, tok_map, paper_map, tensors


def build_model(arm, bits, phys, n_gates, n_geno, n_tokens, enc_widths=(512, 256),
                hidden_dim=64, n_hidden=2, dropout=0.1, y_mean=0.0, seed=cfg.SEED):
    assert arm in ARMS, arm
    train.set_seed(seed)
    encoder = nn_models.DeepMorganPhyschemEncoder(bits, phys, d=D_EMBED, widths=enc_widths)
    use_delta = arm == "class_delta"
    use_tokens = arm == "compositional"
    return nn_models.GatedHeadMLP(
        encoder,
        n_gates=n_gates,
        n_assay=len(cfg.H1_FORMATS),
        n_geno=n_geno if use_delta else 0,
        n_tokens=n_tokens if use_tokens else 0,
        n_papers=0,
        hidden_dim=hidden_dim,
        n_hidden=n_hidden,
        dropout=dropout,
        y_mean=y_mean,
    )


def _corr(y, pred, method="pearson"):
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(pred) == 0:
        return None
    if method == "spearman":
        y = pd.Series(y).rank().to_numpy()
        pred = pd.Series(pred).rank().to_numpy()
    return float(np.corrcoef(y, pred)[0, 1])


def evaluate_split(model, tensors):
    model.eval()
    with torch.no_grad():
        pred_t = model(tensors)
        loss = F.huber_loss(pred_t, tensors["y"]).item()
    pred = pred_t.numpy()
    y = tensors["y"].numpy()
    err = pred - y
    return {
        "loss": float(loss),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "pearson": _corr(y, pred, "pearson"),
        "spearman": _corr(y, pred, "spearman"),
        "n": int(len(y)),
    }


def evaluate_splits(model, tensors):
    return {split: evaluate_split(model, tensors[split]) for split in ["train", "val", "test"]}


def _slice(b, idx):
    return {k: v[idx] for k, v in b.items()}


def fit_with_curves(model, tensors, lr=1e-3, wd=1e-2, lam=0.05, epochs=300, patience=30, batch=64, seed=0):
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "weight_decay": wd},
                             {"params": rest, "weight_decay": 0.0}], lr=lr)
    g = torch.Generator().manual_seed(seed)
    tr = tensors["train"]
    best = {"loss": float("inf"), "state": None, "epoch": -1}
    bad = 0
    rows = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(tr["y"]), generator=g)
        for i in range(0, len(perm), batch):
            b = _slice(tr, perm[i:i + batch])
            loss = F.huber_loss(model(b), b["y"])
            if lam > 0 and hasattr(model, "penalty"):
                loss = loss + lam * model.penalty()
            opt.zero_grad()
            loss.backward()
            opt.step()
        metrics = evaluate_splits(model, tensors)
        row = {"epoch": epoch}
        for split in ["train", "val", "test"]:
            row[f"{split}_loss"] = metrics[split]["loss"]
            row[f"{split}_mae"] = metrics[split]["mae"]
        rows.append(row)
        if metrics["val"]["loss"] < best["loss"] - 1e-4:
            best = {"loss": metrics["val"]["loss"], "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])
    model.eval()
    curves = pd.DataFrame(rows)
    return {"best_epoch": best["epoch"], "best_val_loss": best["loss"], "curves": curves}


def _ordered_names(mapping):
    return [k for k, _ in sorted(mapping.items(), key=lambda kv: kv[1])]


def export_h1_artifacts(model, feats, scaler, geno_map, group_map, h1_train_df, evaluations, curves, out_dir, tag):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        z_drug = model.encoder(torch.arange(len(feats.ids))).detach().cpu().numpy()
    readout_weight = model.readout.weight.detach().cpu().numpy()
    readout_bias = model.readout.bias.detach().cpu().numpy()
    delta_g = (model.delta.weight.detach().cpu().numpy()
               if model.delta is not None else np.zeros((0, 0), dtype=np.float32))
    geno_names = np.array(_ordered_names(geno_map))
    npz_path = out_dir / f"{tag}_embeddings.npz"
    np.savez(
        npz_path,
        ik14=np.array(feats.ids),
        z_drug=z_drug,
        class_order=np.array(cfg.H1_CLASS_ORDER),
        readout_weight=readout_weight,
        readout_bias=readout_bias,
        geno_names=geno_names,
        delta_g=delta_g,
        scaler_mean=scaler["mean"],
        scaler_std=scaler["std"],
        scaler_clip=np.array([scaler["clip"]], dtype=np.float32),
    )
    train_counts = h1_train_df.groupby(["genotype_label", "class"]).size().reset_index(name="n_train_rows")
    delta_rows = []
    for genotype in geno_names:
        row = train_counts[train_counts["genotype_label"].eq(genotype)]
        idx = geno_map[genotype]
        delta_rows.append({
            "genotype": genotype,
            "class": row["class"].iloc[0] if len(row) else "",
            "n_train_rows": int(row["n_train_rows"].iloc[0]) if len(row) else 0,
            "delta_l2_norm": float(np.linalg.norm(delta_g[idx])) if len(delta_g) else 0.0,
        })
    delta_df = pd.DataFrame(delta_rows).sort_values("delta_l2_norm", ascending=False)
    delta_path = out_dir / f"{tag}_delta_g_norms.csv"
    delta_df.to_csv(delta_path, index=False)
    curves_path = out_dir / f"{tag}_loss_curves.csv"
    curves.to_csv(curves_path, index=False)
    evaluations = {
        **evaluations,
        "tag": tag,
        "n_train": int(len(h1_train_df)),
        "n_compounds": int(len(feats.ids)),
        "z_drug_shape": list(z_drug.shape),
        "class_order": cfg.H1_CLASS_ORDER,
        "group_names": _ordered_names(group_map),
    }
    eval_path = out_dir / f"{tag}_evaluations.json"
    eval_path.write_text(json.dumps(evaluations, indent=2))
    return {"npz": npz_path, "loss_curves": curves_path, "evaluations": eval_path,
            "delta_norms": delta_path, "delta_df": delta_df, "curves": curves}


def ascii_curve(curves, cols=("train_loss", "val_loss", "test_loss"), width=44):
    lines = []
    epochs = curves["epoch"].to_numpy()
    for col in cols:
        vals = curves[col].to_numpy(dtype=float)
        lo, hi = float(vals.min()), float(vals.max())
        span = hi - lo if hi > lo else 1.0
        idxs = np.linspace(0, len(vals) - 1, min(width, len(vals))).round().astype(int)
        chars = "▁▂▃▄▅▆▇█"
        spark = "".join(chars[min(7, int((vals[i] - lo) / span * 7))] for i in idxs)
        lines.append(f"{col:10s} e{int(epochs[0])}-e{int(epochs[-1])} {lo:.4f}-{hi:.4f} {spark}")
    return "\n".join(lines)


def train_and_export(arm="class_delta", enc_widths=(256, 128), hidden_dim=64, n_hidden=2,
                     dropout=0.15, lam=0.05, lr=1e-3, wd=1e-2, seed=0):
    h1, feats, scaler, bits, phys, group_map, n_gates, geno_map, n_geno, tok_map, paper_map, tensors = prepare_h1(
        arm=arm, seed=seed, include_test=True)
    model = build_model(
        arm,
        bits,
        phys,
        n_gates,
        n_geno,
        len(tok_map),
        enc_widths=enc_widths,
        hidden_dim=hidden_dim,
        n_hidden=n_hidden,
        dropout=dropout,
        y_mean=float(tensors["train"]["y"].mean()),
        seed=seed,
    )
    fit_info = fit_with_curves(model, tensors, lr=lr, wd=wd, lam=lam, seed=seed)
    split_metrics = evaluate_splits(model, tensors)
    evaluations = {
        "hyperparameters": {
            "arm": arm,
            "enc_widths": list(enc_widths),
            "hidden_dim": hidden_dim,
            "n_hidden": n_hidden,
            "dropout": dropout,
            "lam": lam,
            "lr": lr,
            "wd": wd,
            "seed": seed,
        },
        "best_epoch": int(fit_info["best_epoch"]),
        "best_val_loss": float(fit_info["best_val_loss"]),
        "metrics": split_metrics,
        "n_val": int(len(tensors["val"]["y"])),
        "arm": arm,
    }
    tag = f"{arm}_w{enc_widths[0]}_{enc_widths[1]}_h{hidden_dim}_L{n_hidden}_s{seed}"
    train_df = h1.rows[h1.rows["split"].eq("train")]
    paths = export_h1_artifacts(model, feats, scaler=scaler, geno_map=geno_map,
                                group_map=group_map, h1_train_df=train_df, evaluations=evaluations,
                                curves=fit_info["curves"],
                                out_dir=cfg.OUT_DIR / "h1_embeddings", tag=tag)
    curves = paths["curves"]
    best_row = curves[curves["epoch"].eq(fit_info["best_epoch"])].iloc[0]
    final_row = curves.iloc[-1]
    print("Best epoch loss/MAE")
    print(best_row[["epoch", "train_loss", "val_loss", "test_loss", "train_mae", "val_mae", "test_mae"]].to_string())
    print("Final epoch loss/MAE")
    print(final_row[["epoch", "train_loss", "val_loss", "test_loss", "train_mae", "val_mae", "test_mae"]].to_string())
    print("Restored best-checkpoint metrics")
    print({split: split_metrics[split] for split in ["train", "val", "test"]})
    print("Loss curves")
    print(ascii_curve(curves))
    print("Top 10 delta_g norms")
    print(paths["delta_df"].head(10).to_string(index=False))
    print("Artifacts")
    for key in ["npz", "loss_curves", "evaluations", "delta_norms"]:
        path = paths[key]
        print(f"{key}: {path} ({path.stat().st_size} bytes)")
    return model, evaluations, paths


def main():
    train_and_export()


if __name__ == "__main__":
    main()
