"""H1 entry point: baselines, diagnostics, regularization sweep, and export of the final train/val/test CSVs."""
import argparse
import json
import copy
import struct
import zlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import config as cfg, data_h1, features, groupings, nn_data_h1, nn_models, train


ENC_WIDTHS = [(256, 128), (512, 256), (1024, 512)]
D_EMBED = 128
HIDDEN_DIMS = [32, 64, 128, 256]
N_HIDDEN = [1, 2, 3]
DROPOUTS = [0.0, 0.1, 0.2]
ARMS = ["class", "singleton", "exon", "random", "global", "class_delta", "compositional"]
H3_VAL_CSV = cfg.OUT_DIR / "h1_embeddings" / "h3_val_unpivoted_exact.csv"
H3_TEST_CSV = cfg.OUT_DIR / "h1_embeddings" / "h3_test_unpivoted_exact.csv"
H1_TRAIN_FINAL_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_train_final.csv"
H1_VAL_FINAL_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_val_final_capped_15pct.csv"
H1_TEST_FINAL_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_test_final_capped_15pct.csv"
H1_FINAL_AUDIT_JSON = cfg.OUT_DIR / "h1_embeddings" / "h1_final_splits_audit.json"
H1_BASELINES_VAL_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_final_baselines_val.csv"
H1_LR_SWEEP_VAL_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_final_lr_sweep_val.csv"
STEP1_OUT_DIR = cfg.OUT_DIR / "h1_embeddings" / "step1"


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


def prepare_h1_step1(seed=0):
    h1 = data_h1.load()
    counts = h1.rows["split"].value_counts().to_dict()
    assert counts["train"] == 6670, counts
    assert counts["val"] == 1002, counts
    train_df = h1.rows[h1.rows["split"].eq("train")].reset_index(drop=True)
    val_df = h1.rows[h1.rows["split"].eq("val")].reset_index(drop=True)
    feats = features.featurize(_compound_union(train_df, val_df))
    scaler = features.fit_scaler(feats, train_df["ik14"])
    bits, phys = nn_data_h1.mol_tensors(feats, scaler)
    # Include validation-only categories in maps so validation rows can be encoded. Those rows are never trained.
    map_df = pd.concat([train_df, val_df], ignore_index=True)
    group_map, n_gates = groupings.make_grouping("class", map_df, seed=seed, col="genotype_label")
    geno_map, n_geno = groupings.make_grouping("singleton", map_df, col="genotype_label")
    token_map = groupings.token_map(map_df, col="genotype_label")
    paper_map = nn_data_h1.build_paper_map(train_df)
    tensors = {
        "train": nn_data_h1.split_tensors_h1(train_df, feats, group_map, geno_map, token_map, paper_map),
        "val": nn_data_h1.split_tensors_h1(val_df, feats, group_map, geno_map, token_map, paper_map),
    }
    assert tensors["val"]["paper"].eq(0).all(), "validation papers must map to 0"
    return h1, train_df, val_df, feats, scaler, bits, phys, group_map, n_gates, geno_map, n_geno, token_map, tensors


def step1_predict(model, tensors):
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
        train_pred = step1_predict(model, tensors["train"])
        val_pred = step1_predict(model, tensors["val"])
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


def step1_prediction_frame(df, pred):
    return pd.DataFrame({
        "document_key": df["document_key"].to_numpy(),
        "ik14": df["ik14"].to_numpy(),
        "genotype": df["genotype_label"].to_numpy(),
        "class": df["class"].to_numpy(),
        "y_true": df["pIC50"].to_numpy(dtype="float32"),
        "y_pred": pred.detach().numpy(),
    })


def run_step1(seed=0):
    STEP1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    h1, train_df, val_df, feats, scaler, bits, phys, group_map, n_gates, geno_map, n_geno, token_map, tensors = prepare_h1_step1(seed=seed)
    model = build_model(
        "class_delta",
        bits,
        phys,
        n_gates,
        n_geno,
        len(token_map),
        enc_widths=(256, 128),
        hidden_dim=64,
        n_hidden=2,
        dropout=0.15,
        bit_dropout=0.2,
        y_mean=float(tensors["train"]["y"].mean()),
        seed=seed,
    )
    info = fit_step1(model, tensors, lr=1e-3, wd=1e-4, seed=seed)

    log_path = STEP1_OUT_DIR / "step1_epoch_log.csv"
    ckpt_path = STEP1_OUT_DIR / "step1_best_checkpoint.pt"
    train_pred_path = STEP1_OUT_DIR / "step1_train_predictions.csv"
    val_pred_path = STEP1_OUT_DIR / "step1_val_predictions.csv"
    info["log"].to_csv(log_path, index=False)
    torch.save({
        "state_dict": model.state_dict(),
        "config": {
            "arm": "class_delta", "enc_widths": (256, 128), "d": 128,
            "bit_dropout": 0.2, "hidden_dim": 64, "n_hidden": 2,
            "dropout": 0.15, "lr": 1e-3, "weight_decay": 1e-4,
            "seed": seed, "loss": "mse", "monitor": "val_mae",
        },
        "best_epoch": info["best"]["epoch"],
        "early_stop_epoch": info["early_stop_epoch"],
        "best_train_loss": info["best"]["train_loss"],
        "best_val_mae": info["best"]["mae"],
        "best_val_mse": info["best"]["val_mse"],
        "geno_map": geno_map,
        "group_map": group_map,
        "scaler": scaler,
    }, ckpt_path)
    train_pred = step1_predict(model, tensors["train"])
    val_pred = step1_predict(model, tensors["val"])
    step1_prediction_frame(train_df, train_pred).to_csv(train_pred_path, index=False)
    step1_prediction_frame(val_df, val_pred).to_csv(val_pred_path, index=False)

    print("data_h1.load(): PASS")
    print({"train": int(h1.rows["split"].eq("train").sum()),
           "val": int(h1.rows["split"].eq("val").sum())})
    print({"best_epoch": info["best"]["epoch"], "early_stop_epoch": info["early_stop_epoch"]})
    print({"best_train_loss": info["best"]["train_loss"],
           "best_val_mae": info["best"]["mae"],
           "best_val_mse": info["best"]["val_mse"]})
    print(f"checkpoint: {ckpt_path}")
    print(f"epoch_log: {log_path}")
    print(f"train_predictions: {train_pred_path}")
    print(f"val_predictions: {val_pred_path}")
    return {"checkpoint": ckpt_path, "epoch_log": log_path,
            "train_predictions": train_pred_path, "val_predictions": val_pred_path}


def build_model(arm, bits, phys, n_gates, n_geno, n_tokens, enc_widths=(512, 256),
                hidden_dim=64, n_hidden=2, dropout=0.1, y_mean=0.0, seed=cfg.SEED,
                bit_dropout=0.2):
    assert arm in ARMS, arm
    train.set_seed(seed)
    encoder = nn_models.DeepMorganPhyschemEncoder(bits, phys, d=D_EMBED, widths=enc_widths,
                                                  bit_dropout=bit_dropout)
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


def _compound_union(*frames):
    cols = ["resolved_compound_id", "ik14", "smiles"]
    return pd.concat([df[cols] for df in frames], ignore_index=True).drop_duplicates()


def _design_matrix(df, feats, scaler):
    bits, phys = features.matrices(feats, df["ik14"], scaler)
    class_x = pd.get_dummies(df["class"].astype(str)).reindex(columns=cfg.H1_CLASS_ORDER, fill_value=0).to_numpy(dtype=np.float32)
    assay_x = pd.get_dummies(df["assay_format"].astype(str)).reindex(columns=cfg.H1_FORMATS, fill_value=0).to_numpy(dtype=np.float32)
    return np.concatenate([bits, phys, class_x, assay_x], axis=1).astype(np.float32)


def _r2(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    den = float(np.sum((y - y.mean()) ** 2))
    return None if den == 0 else float(1 - np.sum((pred - y) ** 2) / den)


def metrics_extended(y, pred):
    base = metrics_from_arrays(y, pred)
    if base["n"] == 0:
        base.update({"mse": None, "r2": None})
        return base
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - y
    return {"n": base["n"], "mse": float(np.mean(err * err)), "rmse": base["rmse"],
            "mae": base["mae"], "r2": _r2(y, pred), "pearson": base["pearson"],
            "spearman": base["spearman"]}


def _baseline_summary_rows(val_df, pred_cols):
    rows = []
    masks = {
        "overall": pd.Series(True, index=val_df.index),
        "unseen_ik14": ~val_df["seen_in_h1_train_ik14"].astype(bool),
        "WT": val_df["class"].eq("WT"),
    }
    for model, col in pred_cols.items():
        for stratum, mask in masks.items():
            m = metrics_extended(val_df.loc[mask, "pIC50"], val_df.loc[mask, col])
            rows.append({"model": model, "stratum": stratum, **m})
    return pd.DataFrame(rows)


def fit_ridge_closed_form(X, y, alpha):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0
    Xz = (X - mu) / sigma
    Xb = np.concatenate([np.ones((len(Xz), 1)), Xz], axis=1)
    reg = np.eye(Xb.shape[1]) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    return {"coef": coef, "mean": mu, "std": sigma}


def predict_ridge(model, X):
    Xz = (np.asarray(X, dtype=np.float64) - model["mean"]) / model["std"]
    Xb = np.concatenate([np.ones((len(Xz), 1)), Xz], axis=1)
    return Xb @ model["coef"]


def run_h1_final_baselines():
    train_df = pd.read_csv(H1_TRAIN_FINAL_CSV)
    val_df = pd.read_csv(H1_VAL_FINAL_CSV)
    compounds = _compound_union(train_df, val_df)
    feats = features.featurize(compounds)
    scaler = features.fit_scaler(feats, train_df["ik14"])
    X_train = _design_matrix(train_df, feats, scaler)
    X_val = _design_matrix(val_df, feats, scaler)
    y_train = train_df["pIC50"].to_numpy(dtype=float)
    out = val_df.copy()
    out["y_true"] = out["pIC50"]
    out["pred_constant_mean"] = float(y_train.mean())
    class_means = train_df.groupby("class")["pIC50"].mean().to_dict()
    out["pred_class_mean"] = out["class"].map(class_means).fillna(float(y_train.mean()))
    for alpha in [10.0, 100.0, 500.0]:
        model = fit_ridge_closed_form(X_train, y_train, alpha)
        out[f"pred_ridge_alpha_{int(alpha)}"] = predict_ridge(model, X_val)
    pred_cols = {"constant_mean": "pred_constant_mean", "class_mean": "pred_class_mean",
                 "ridge_alpha_10": "pred_ridge_alpha_10", "ridge_alpha_100": "pred_ridge_alpha_100",
                 "ridge_alpha_500": "pred_ridge_alpha_500"}
    summary = _baseline_summary_rows(out, pred_cols)
    out.to_csv(H1_BASELINES_VAL_CSV, index=False)
    summary_path = cfg.OUT_DIR / "h1_embeddings" / "h1_final_baselines_val_summary.csv"
    summary.to_csv(summary_path, index=False)
    return out, summary, {"predictions": H1_BASELINES_VAL_CSV, "summary": summary_path}


def _h3_single_for_tensors(df):
    out = df.copy()
    out["class"] = out["class_label"]
    out["assay_format"] = out["assay_format"].where(
        out["assay_format"].isin(cfg.H1_FORMATS), "unknown_or_mixed")
    return out


def _normalize_h1_export(df, seen_ik14):
    out = df.copy()
    out["seen_in_h1_train_ik14"] = out["ik14"].astype(str).isin(seen_ik14)
    cols = [
        "split", "resolved_compound_id", "ik14", "smiles", "genotype_label", "class",
        "document_key", "assay_format", "relation", "pIC50", "n_rep", "spread",
        "seen_in_h1_train_ik14",
    ]
    return out[cols].sort_values(["split", "document_key", "resolved_compound_id", "genotype_label"]).reset_index(drop=True)


def _drop_val_test_ik14_overlap(val_df, test_df, seed=0):
    rng = np.random.default_rng(seed)
    overlap = sorted(set(val_df["ik14"].astype(str)) & set(test_df["ik14"].astype(str)))
    val = val_df.copy()
    test = test_df.copy()
    decisions = []
    for ik14 in overlap:
        val_n = int(val["ik14"].astype(str).eq(ik14).sum())
        test_n = int(test["ik14"].astype(str).eq(ik14).sum())
        if val_n > test_n:
            drop_split = "test"
            test = test[~test["ik14"].astype(str).eq(ik14)]
        elif test_n > val_n:
            drop_split = "val"
            val = val[~val["ik14"].astype(str).eq(ik14)]
        else:
            drop_split = "test" if rng.random() < 0.5 else "val"
            if drop_split == "test":
                test = test[~test["ik14"].astype(str).eq(ik14)]
            else:
                val = val[~val["ik14"].astype(str).eq(ik14)]
        decisions.append({"ik14": ik14, "dropped_split": drop_split, "val_rows": val_n, "test_rows": test_n})
    return val.reset_index(drop=True), test.reset_index(drop=True), decisions


def _split_summary(df, train_ik14):
    unique = set(df["ik14"].astype(str))
    seen = unique & train_ik14
    seen_rows = int(df["ik14"].astype(str).isin(train_ik14).sum())
    return {
        "rows": int(len(df)),
        "documents": int(df["document_key"].nunique()),
        "unique_ik14": int(len(unique)),
        "seen_unique_ik14": int(len(seen)),
        "unseen_unique_ik14": int(len(unique - train_ik14)),
        "unique_overlap_ratio": float(len(seen) / max(1, len(unique))),
        "seen_rows": seen_rows,
        "row_overlap_ratio": float(seen_rows / max(1, len(df))),
        "class_counts": df["class"].value_counts().reindex(cfg.H1_CLASS_ORDER, fill_value=0).astype(int).to_dict(),
    }


def export_final_h1_splits(max_overlap=0.15, seed=0):
    out_dir = cfg.OUT_DIR / "h1_embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    h1 = data_h1.load()
    train_df = h1.rows[h1.rows["split"].eq("train")].reset_index(drop=True)
    val_df = h1.rows[h1.rows["split"].eq("val")].reset_index(drop=True)
    test_df = h1.rows[h1.rows["split"].eq("test")].reset_index(drop=True)
    assert len(train_df) == 6670 and len(val_df) == 1002 and len(test_df) == 959
    train_ik14 = set(train_df["ik14"].astype(str))

    val_cap, val_audit = data_h1.filter_h3_by_max_ik14_overlap(val_df, train_ik14,
                                                               max_overlap=max_overlap, seed=seed)
    test_cap, test_audit = data_h1.filter_h3_by_max_ik14_overlap(test_df, train_ik14,
                                                                 max_overlap=max_overlap, seed=seed)
    val_cap, test_cap, vt_decisions = _drop_val_test_ik14_overlap(val_cap, test_cap, seed=seed)

    train_out = _normalize_h1_export(train_df, train_ik14)
    val_out = _normalize_h1_export(val_cap, train_ik14)
    test_out = _normalize_h1_export(test_cap, train_ik14)
    train_out["seen_in_h1_train_ik14"] = True

    for name, df in [("train", train_out), ("val", val_out), ("test", test_out)]:
        assert df["relation"].eq("=").all(), name
    train_docs = set(train_out["document_key"].astype(str))
    val_docs = set(val_out["document_key"].astype(str))
    test_docs = set(test_out["document_key"].astype(str))
    assert not (train_docs & val_docs) and not (train_docs & test_docs) and not (val_docs & test_docs)
    assert not (set(val_out["ik14"].astype(str)) & set(test_out["ik14"].astype(str)))

    for name, df in [("val", val_out), ("test", test_out)]:
        s = _split_summary(df, train_ik14)
        assert s["unique_overlap_ratio"] <= max_overlap, (name, s)
        assert s["row_overlap_ratio"] <= max_overlap, (name, s)

    train_out.to_csv(H1_TRAIN_FINAL_CSV, index=False)
    val_out.to_csv(H1_VAL_FINAL_CSV, index=False)
    test_out.to_csv(H1_TEST_FINAL_CSV, index=False)
    audit = {
        "max_overlap": max_overlap,
        "seed": seed,
        "raw_rows": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "final": {
            "train": _split_summary(train_out, train_ik14),
            "val": _split_summary(val_out, train_ik14),
            "test": _split_summary(test_out, train_ik14),
        },
        "val_cap_audit": val_audit,
        "test_cap_audit": test_audit,
        "val_test_ik14_overlap_removed": vt_decisions,
        "paths": {"train": str(H1_TRAIN_FINAL_CSV), "val": str(H1_VAL_FINAL_CSV),
                  "test": str(H1_TEST_FINAL_CSV)},
    }
    H1_FINAL_AUDIT_JSON.write_text(json.dumps(audit, indent=2))
    return audit


def prepare_h1_to_h3val(arm="class_delta", seed=0):
    assert arm == "class_delta", "initial H1->H3val runner is configured for class_delta"
    h1 = data_h1.load()
    h1_train = h1.rows[h1.rows["split"].eq("train")].reset_index(drop=True)
    assert len(h1_train) == 6670, len(h1_train)
    h3_val = pd.read_csv(H3_VAL_CSV)
    h3_test = pd.read_csv(H3_TEST_CSV)
    assert len(h3_val) == 473, len(h3_val)
    assert h3_val["relation"].eq("=").all()
    assert h3_test["relation"].eq("=").all()
    compounds = _compound_union(h1_train, h3_val, h3_test)
    feats = features.featurize(compounds)
    scaler = features.fit_scaler(feats, h1_train["ik14"])
    bits, phys = nn_data_h1.mol_tensors(feats, scaler)
    group_map, n_gates = groupings.make_grouping("class", h1_train, seed=seed, col="genotype_label")
    geno_map, n_geno = groupings.make_grouping("singleton", h1_train, col="genotype_label")
    tok_map = groupings.token_map(h1_train, col="genotype_label")
    paper_map = nn_data_h1.build_paper_map(h1_train)
    tensors = {
        "train": nn_data_h1.split_tensors_h1(h1_train, feats, group_map, geno_map, tok_map, paper_map),
        "val": nn_data_h1.split_tensors_h1(_h3_single_for_tensors(h3_val), feats, group_map, geno_map, tok_map, paper_map),
    }
    assert tensors["val"]["paper"].eq(0).all(), "H3 validation papers must map to 0"
    return h1_train, h3_val, feats, scaler, bits, phys, group_map, n_gates, geno_map, n_geno, tok_map, tensors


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


def _predictions(model, tensors):
    model.eval()
    with torch.no_grad():
        return model(tensors).numpy()


def metrics_from_arrays(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if len(y) == 0:
        return {"n": 0, "mae": None, "rmse": None, "pearson": None, "spearman": None}
    err = pred - y
    return {
        "n": int(len(y)),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "pearson": _corr(y, pred, "pearson"),
        "spearman": _corr(y, pred, "spearman"),
    }


def val_breakdowns(val_df, pred):
    y = val_df["pIC50"].to_numpy(dtype=float)
    out = {
        "overall": metrics_from_arrays(y, pred),
        "unseen_ik14": metrics_from_arrays(y[~val_df["seen_in_h1_train_ik14"].astype(bool)],
                                            pred[~val_df["seen_in_h1_train_ik14"].astype(bool)]),
        "seen_ik14": metrics_from_arrays(y[val_df["seen_in_h1_train_ik14"].astype(bool)],
                                          pred[val_df["seen_in_h1_train_ik14"].astype(bool)]),
        "by_class_role": [],
    }
    for (cls, role), idx in val_df.groupby(["class_label", "role"], sort=True).groups.items():
        idx = list(idx)
        row = {"class_label": cls, "role": role, **metrics_from_arrays(y[idx], pred[idx])}
        out["by_class_role"].append(row)
    return out


def h1_val_breakdowns(val_df, pred):
    y = val_df["pIC50"].to_numpy(dtype=float)
    out = {
        "overall": metrics_extended(y, pred),
        "unseen_ik14": metrics_extended(y[~val_df["seen_in_h1_train_ik14"].astype(bool)],
                                         pred[~val_df["seen_in_h1_train_ik14"].astype(bool)]),
        "seen_ik14": metrics_extended(y[val_df["seen_in_h1_train_ik14"].astype(bool)],
                                       pred[val_df["seen_in_h1_train_ik14"].astype(bool)]),
        "by_class": [],
    }
    for cls, idx in val_df.groupby("class", sort=True).groups.items():
        idx = list(idx)
        out["by_class"].append({"class": cls, **metrics_extended(y[idx], pred[idx])})
    return out


def fit_h1_to_h3val_with_curves(model, tensors, val_df, lr=1e-3, wd=1e-2, lam=0.05,
                                epochs=300, patience=30, batch=64, seed=0):
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "weight_decay": wd},
                             {"params": rest, "weight_decay": 0.0}], lr=lr)
    g = torch.Generator().manual_seed(seed)
    tr = tensors["train"]
    best = {"loss": float("inf"), "mae": float("inf"), "state": None, "epoch": -1}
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

        train_eval = evaluate_split(model, tensors["train"])
        val_eval = evaluate_split(model, tensors["val"])
        train_pred = _predictions(model, tensors["train"])
        val_pred = _predictions(model, tensors["val"])
        val_unseen = ~val_df["seen_in_h1_train_ik14"].astype(bool).to_numpy()
        val_y = tensors["val"]["y"].numpy()
        row = {
            "epoch": epoch,
            "train_loss": train_eval["loss"],
            "train_mae": train_eval["mae"],
            "train_pearson": _corr(tensors["train"]["y"].numpy(), train_pred, "pearson"),
            "val_loss": val_eval["loss"],
            "val_mae": val_eval["mae"],
            "val_pearson": _corr(val_y, val_pred, "pearson"),
            "val_unseen_mae": metrics_from_arrays(val_y[val_unseen], val_pred[val_unseen])["mae"],
            "val_unseen_pearson": metrics_from_arrays(val_y[val_unseen], val_pred[val_unseen])["pearson"],
        }
        rows.append(row)
        if (val_eval["loss"] < best["loss"] - 1e-4 or
                (abs(val_eval["loss"] - best["loss"]) <= 1e-4 and val_eval["mae"] < best["mae"])):
            best = {"loss": val_eval["loss"], "mae": val_eval["mae"],
                    "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])
    model.eval()
    return {"best_epoch": best["epoch"], "best_val_loss": best["loss"],
            "best_val_mae": best["mae"], "early_stop_epoch": int(rows[-1]["epoch"]),
            "curves": pd.DataFrame(rows)}


def fit_h1_cosine_with_curves(model, tensors, val_df, lr=1e-3, wd=1e-2, lam=0.05,
                              epochs=120, patience=30, batch=64, seed=0, eta_min=1e-5):
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "weight_decay": wd},
                             {"params": rest, "weight_decay": 0.0}], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=eta_min)
    g = torch.Generator().manual_seed(seed)
    tr = tensors["train"]
    best = {"loss": float("inf"), "mae": float("inf"), "state": None, "epoch": -1}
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
        sched.step()
        train_eval = evaluate_split(model, tensors["train"])
        val_eval = evaluate_split(model, tensors["val"])
        train_pred = _predictions(model, tensors["train"])
        val_pred = _predictions(model, tensors["val"])
        val_y = tensors["val"]["y"].numpy()
        val_unseen = ~val_df["seen_in_h1_train_ik14"].astype(bool).to_numpy()
        rows.append({
            "epoch": epoch,
            "lr": float(sched.get_last_lr()[0]),
            "train_loss": train_eval["loss"],
            "train_mae": train_eval["mae"],
            "train_pearson": _corr(tensors["train"]["y"].numpy(), train_pred, "pearson"),
            "val_loss": val_eval["loss"],
            "val_mae": val_eval["mae"],
            "val_pearson": _corr(val_y, val_pred, "pearson"),
            "val_unseen_mae": metrics_from_arrays(val_y[val_unseen], val_pred[val_unseen])["mae"],
            "val_unseen_pearson": metrics_from_arrays(val_y[val_unseen], val_pred[val_unseen])["pearson"],
        })
        if (val_eval["loss"] < best["loss"] - 1e-4 or
                (abs(val_eval["loss"] - best["loss"]) <= 1e-4 and val_eval["mae"] < best["mae"])):
            best = {"loss": val_eval["loss"], "mae": val_eval["mae"],
                    "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])
    model.eval()
    return {"best_epoch": best["epoch"], "best_val_loss": best["loss"],
            "best_val_mae": best["mae"], "early_stop_epoch": int(rows[-1]["epoch"]),
            "curves": pd.DataFrame(rows)}


def prepare_h1_final_train_val(arm="class_delta", seed=0):
    train_df = pd.read_csv(H1_TRAIN_FINAL_CSV)
    val_df = pd.read_csv(H1_VAL_FINAL_CSV)
    assert len(train_df) == 6670, len(train_df)
    assert train_df["relation"].eq("=").all() and val_df["relation"].eq("=").all()
    compounds = _compound_union(train_df, val_df)
    feats = features.featurize(compounds)
    scaler = features.fit_scaler(feats, train_df["ik14"])
    bits, phys = nn_data_h1.mol_tensors(feats, scaler)
    group_map, n_gates = groupings.make_grouping("class", train_df, seed=seed, col="genotype_label")
    geno_map, n_geno = groupings.make_grouping("singleton", train_df, col="genotype_label")
    tok_map = groupings.token_map(train_df, col="genotype_label")
    paper_map = nn_data_h1.build_paper_map(train_df)
    tensors = {
        "train": nn_data_h1.split_tensors_h1(train_df, feats, group_map, geno_map, tok_map, paper_map),
        "val": nn_data_h1.split_tensors_h1(val_df, feats, group_map, geno_map, tok_map, paper_map),
    }
    assert tensors["val"]["paper"].eq(0).all(), "H1 validation papers must map to 0"
    return train_df, val_df, feats, scaler, bits, phys, group_map, n_gates, geno_map, n_geno, tok_map, tensors


def _build_reg3_model(bits, phys, n_gates, n_geno, n_tokens, y_mean, lr, init_mode, seed=0):
    model = build_model("class_delta", bits, phys, n_gates, n_geno, n_tokens,
                        enc_widths=(128, 64), hidden_dim=32, n_hidden=1,
                        dropout=0.25, bit_dropout=0.35, y_mean=y_mean, seed=seed)
    if init_mode == "he":
        nn_models.init_weights(model, "he")
    elif init_mode == "preserve_ymean":
        pass
    else:
        raise ValueError(init_mode)
    return model


def _wt_variance_components(df):
    wt = df[df["class"].eq("WT")].copy()
    y = wt["pIC50"].to_numpy(dtype=float)
    if len(wt) == 0:
        return {"n": 0}
    grand = float(y.mean())
    grouped = wt.groupby("document_key")["pIC50"]
    means = grouped.mean()
    counts = grouped.size()
    ss_between = float(((means - grand) ** 2 * counts).sum())
    ss_within = float(grouped.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum())
    total = ss_between + ss_within
    return {"n": int(len(wt)), "documents": int(wt["document_key"].nunique()),
            "mean": grand, "between_ss": ss_between, "within_ss": ss_within,
            "between_pct": float(100 * ss_between / total) if total else None,
            "within_pct": float(100 * ss_within / total) if total else None}


def run_h1_diagnostics(seed=0):
    out_dir = cfg.OUT_DIR / "h1_embeddings"
    plots_dir = out_dir / "plots"
    train_df = pd.read_csv(H1_TRAIN_FINAL_CSV)
    val_df = pd.read_csv(H1_VAL_FINAL_CSV)
    baseline_pred, baseline_summary, baseline_paths = run_h1_final_baselines()
    train_df, val_df, feats, scaler, bits, phys, group_map, n_gates, geno_map, n_geno, tok_map, tensors = prepare_h1_final_train_val(seed=seed)
    configs = []
    for lr in [1e-4, 3e-4, 1e-3]:
        for init_mode in ["preserve_ymean", "he"]:
            configs.append({"lr": lr, "init_mode": init_mode,
                            "name": f"lr{lr:g}_{init_mode}"})
    rows, all_curves = [], {}
    best = None
    for conf in configs:
        model = _build_reg3_model(bits, phys, n_gates, n_geno, len(tok_map),
                                  float(tensors["train"]["y"].mean()), conf["lr"], conf["init_mode"], seed=seed)
        fit_info = fit_h1_cosine_with_curves(model, tensors, val_df, lr=conf["lr"], wd=1e-2,
                                             lam=0.05, seed=seed)
        train_pred = _predictions(model, tensors["train"])
        val_pred = _predictions(model, tensors["val"])
        train_metrics = metrics_extended(tensors["train"]["y"].numpy(), train_pred)
        val_metrics = metrics_extended(tensors["val"]["y"].numpy(), val_pred)
        breakdown = h1_val_breakdowns(val_df, val_pred)
        wt = breakdown["by_class"]
        wt_metrics = next((x for x in wt if x["class"] == "WT"), {"mse": None, "pearson": None})
        row = {"config": conf["name"], "lr": conf["lr"], "init_mode": conf["init_mode"],
               "best_epoch": fit_info["best_epoch"], "early_stop_epoch": fit_info["early_stop_epoch"],
               "train_mse": train_metrics["mse"], "train_rmse": train_metrics["rmse"],
               "train_mae": train_metrics["mae"], "train_r2": train_metrics["r2"],
               "train_pearson": train_metrics["pearson"], "val_mse": val_metrics["mse"],
               "val_rmse": val_metrics["rmse"], "val_mae": val_metrics["mae"],
               "val_r2": val_metrics["r2"], "val_pearson": val_metrics["pearson"],
               "val_spearman": val_metrics["spearman"], "val_unseen_mae": breakdown["unseen_ik14"]["mae"],
               "val_unseen_pearson": breakdown["unseen_ik14"]["pearson"],
               "WT_MSE": wt_metrics["mse"], "WT_Pearson": wt_metrics["pearson"]}
        rows.append(row)
        curves = fit_info["curves"].copy()
        curves["config"] = conf["name"]
        curve_path = out_dir / f"h1_final_lr_sweep_{conf['name']}_loss_curves.csv"
        curves.to_csv(curve_path, index=False)
        all_curves[conf["name"]] = curves
        pred_path = out_dir / f"h1_final_lr_sweep_{conf['name']}_val_predictions.csv"
        pred_df = val_df[["document_key", "resolved_compound_id", "ik14", "class", "pIC50", "seen_in_h1_train_ik14"]].copy()
        pred_df = pred_df.rename(columns={"pIC50": "y_true"})
        pred_df["y_pred"] = val_pred
        pred_df.to_csv(pred_path, index=False)
        candidate = {"row": row, "pred": pred_df, "model": model, "fit": fit_info,
                     "pred_path": pred_path, "val_pred": val_pred}
        if best is None or row["val_mae"] < best["row"]["val_mae"]:
            best = candidate
    summary = pd.DataFrame(rows).sort_values("val_mae").reset_index(drop=True)
    summary.to_csv(H1_LR_SWEEP_VAL_CSV, index=False)
    best_pred_path = out_dir / "h1_final_best_nn_val_predictions.csv"
    best["pred"].to_csv(best_pred_path, index=False)
    all_curve_df = pd.concat(all_curves.values(), ignore_index=True)
    # Reuse plotting helper by feeding all curves and best predictions.
    plot_paths = _plot_reg_sweep(all_curves, summary, best["row"]["config"], val_df, best["val_pred"], plots_dir)
    lr_loss_path = plots_dir / "h1_lr_sweep_loss_curves.png"
    lr_loss_path.write_bytes(plot_paths["loss_curves"].read_bytes())
    plot_paths["lr_loss_curves"] = lr_loss_path
    wt_variance = {"train": _wt_variance_components(train_df), "val": _wt_variance_components(val_df)}
    variance_path = out_dir / "h1_final_wt_variance_components.json"
    variance_path.write_text(json.dumps(wt_variance, indent=2))
    return {"baseline_predictions": baseline_pred, "baseline_summary": baseline_summary,
            "baseline_paths": baseline_paths, "lr_summary": summary, "best_pred_path": best_pred_path,
            "plot_paths": plot_paths, "wt_variance": wt_variance, "variance_path": variance_path,
            "best_config": best["row"], "all_curve_rows": all_curve_df}


def _summary_row(config, fit_info, train_metrics, val_metrics, breakdown):
    row = {
        "config": config["name"],
        "best_epoch": int(fit_info["best_epoch"]),
        "early_stop_epoch": int(fit_info["early_stop_epoch"]),
        "train_mae": train_metrics["mae"],
        "train_rmse": train_metrics["rmse"],
        "train_pearson": train_metrics["pearson"],
        "val_mae": val_metrics["mae"],
        "val_rmse": val_metrics["rmse"],
        "val_pearson": val_metrics["pearson"],
        "val_spearman": val_metrics["spearman"],
        "val_unseen_mae": breakdown["unseen_ik14"]["mae"],
        "val_unseen_pearson": breakdown["unseen_ik14"]["pearson"],
        "val_seen_mae": breakdown["seen_ik14"]["mae"],
        "val_seen_pearson": breakdown["seen_ik14"]["pearson"],
    }
    for item in breakdown["by_class"]:
        prefix = "class_" + item["class"].replace(" ", "_").replace("-", "_")
        row[f"{prefix}_mae"] = item["mae"]
        row[f"{prefix}_pearson"] = item["pearson"]
        row[f"{prefix}_n"] = item["n"]
    return row


def _plot_reg_sweep(all_curves, summary_df, best_name, best_val_df, best_pred, plot_dir):
    plot_dir.mkdir(parents=True, exist_ok=True)
    loss_path = plot_dir / "h1_reg_sweep_loss_curves.png"
    class_path = plot_dir / "h1_best_val_per_class.png"

    def write_png(path, img):
        img = np.asarray(img, dtype=np.uint8)
        h, w, _ = img.shape
        raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                         + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))

    def annotate_png(path, labels, legend=None):
        from PIL import Image, ImageDraw, ImageFont
        im = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(im)
        font = ImageFont.load_default()
        for x, y, text in labels:
            draw.text((x, y), text, fill=(0, 0, 0), font=font)
        if legend:
            x, y = legend["xy"]
            for i, (name, color) in enumerate(legend["items"]):
                yy = y + 14 * i
                draw.rectangle((x, yy + 3, x + 10, yy + 10), fill=color)
                draw.text((x + 14, yy), name, fill=(0, 0, 0), font=font)
        im.save(path)

    def line(img, x0, y0, x1, y1, color):
        x0, y0, x1, y1 = map(int, [x0, y0, x1, y1])
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(n + 1):
            x = int(round(x0 + (x1 - x0) * i / n))
            y = int(round(y0 + (y1 - y0) * i / n))
            if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
                img[max(0, y-1):min(img.shape[0], y+2), max(0, x-1):min(img.shape[1], x+2)] = color

    def rect(img, x0, y0, x1, y1, color):
        x0, x1 = sorted([max(0, int(x0)), min(img.shape[1], int(x1))])
        y0, y1 = sorted([max(0, int(y0)), min(img.shape[0], int(y1))])
        img[y0:y1, x0:x1] = color

    def circle(img, x, y, r, color):
        x, y, r = int(x), int(y), int(r)
        yy, xx = np.ogrid[-r:r+1, -r:r+1]
        mask = xx*xx + yy*yy <= r*r
        y0, y1 = max(0, y-r), min(img.shape[0], y+r+1)
        x0, x1 = max(0, x-r), min(img.shape[1], x+r+1)
        img[y0:y1, x0:x1][mask[(y0-y+r):(y1-y+r), (x0-x+r):(x1-x+r)]] = color

    colors = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
              (148, 103, 189), (140, 86, 75), (227, 119, 194)]

    def draw_series_panel(img, panel, series_by_name):
        x0, y0 = panel[0] + 45, panel[1] + 20
        x1, y1 = panel[2] - 15, panel[3] - 35
        rect(img, x0, y0, x1, y1, (245, 245, 245))
        vals = np.concatenate([np.asarray(v, dtype=float) for v in series_by_name.values()])
        lo, hi = float(vals.min()), float(vals.max())
        span = hi - lo if hi > lo else 1.0
        max_epoch = max(int(c["epoch"].max()) for c in all_curves.values())
        for k, (name, vals) in enumerate(series_by_name.items()):
            epochs = all_curves[name]["epoch"].to_numpy(dtype=float)
            vals = np.asarray(vals, dtype=float)
            pts = []
            for e, v in zip(epochs, vals):
                x = x0 + (x1 - x0) * e / max(1, max_epoch)
                y = y1 - (y1 - y0) * (v - lo) / span
                pts.append((x, y))
            for a, b in zip(pts, pts[1:]):
                line(img, a[0], a[1], b[0], b[1], colors[k % len(colors)])

    img = np.full((500, 1500, 3), 255, dtype=np.uint8)
    panels = [(0, 0, 500, 500), (500, 0, 1000, 500), (1000, 0, 1500, 500)]
    draw_series_panel(img, panels[0], {k: v["train_loss"].to_numpy() for k, v in all_curves.items()})
    draw_series_panel(img, panels[1], {k: v["val_loss"].to_numpy() for k, v in all_curves.items()})
    draw_series_panel(img, panels[2], {k: v["val_unseen_mae"].to_numpy() for k, v in all_curves.items()})
    write_png(loss_path, img)
    annotate_png(loss_path, [
        (165, 8, "Train Huber Loss vs Epoch"), (665, 8, "Validation Huber Loss vs Epoch"),
        (1140, 8, "Validation Unseen-drug MAE vs Epoch"), (225, 470, "epoch"),
        (725, 470, "epoch"), (1225, 470, "epoch"), (8, 235, "loss"),
        (508, 235, "loss"), (1008, 235, "MAE"),
    ], legend={"xy": (1320, 40), "items": [(name, colors[i % len(colors)]) for i, name in enumerate(all_curves)]})

    best_df = best_val_df.copy()
    best_df["pred"] = best_pred
    per_class = []
    for cls, part in best_df.groupby("class", sort=True):
        m = metrics_from_arrays(part["pIC50"], part["pred"])
        per_class.append({"class": cls, **m})
    pc = pd.DataFrame(per_class).sort_values("class")
    img = np.full((500, 1500, 3), 255, dtype=np.uint8)
    for panel, metric in zip(panels[:2], ["mae", "pearson"]):
        x0, y0 = panel[0] + 60, panel[1] + 20
        x1, y1 = panel[2] - 20, panel[3] - 40
        rect(img, x0, y0, x1, y1, (245, 245, 245))
        vals = pc[metric].fillna(0).to_numpy(dtype=float)
        lo = min(0.0, float(vals.min()))
        hi = max(1e-6, float(vals.max()))
        bw = (x1 - x0) / max(1, len(vals)) * 0.7
        for i, v in enumerate(vals):
            cx = x0 + (i + 0.15) * (x1 - x0) / max(1, len(vals))
            top = y1 - (y1 - y0) * (v - lo) / (hi - lo if hi > lo else 1.0)
            rect(img, cx, top, cx + bw, y1, colors[i % len(colors)])
    panel = panels[2]
    x0, y0 = panel[0] + 55, panel[1] + 20
    x1, y1 = panel[2] - 20, panel[3] - 40
    rect(img, x0, y0, x1, y1, (245, 245, 245))
    lo = float(min(best_df["pIC50"].min(), best_df["pred"].min()))
    hi = float(max(best_df["pIC50"].max(), best_df["pred"].max()))
    span = hi - lo if hi > lo else 1.0
    line(img, x0, y1, x1, y0, (0, 0, 0))
    class_colors = {c: colors[i % len(colors)] for i, c in enumerate(sorted(best_df["class"].unique()))}
    for _, r in best_df.iterrows():
        x = x0 + (x1 - x0) * (float(r["pIC50"]) - lo) / span
        y = y1 - (y1 - y0) * (float(r["pred"]) - lo) / span
        circle(img, x, y, 3, class_colors[r["class"]])
    write_png(class_path, img)
    annotate_png(class_path, [
        (155, 8, f"Per-class MAE ({best_name})"), (665, 8, "Per-class Pearson"),
        (1125, 8, "Predicted vs Actual pIC50"), (185, 470, "class"),
        (685, 470, "class"), (1195, 470, "actual pIC50"), (1008, 235, "predicted pIC50"),
        (8, 235, "MAE"), (508, 235, "Pearson"),
    ], legend={"xy": (1320, 40), "items": [(name, class_colors[name]) for name in sorted(class_colors)]})
    return {"loss_curves": loss_path, "best_per_class": class_path}


def run_h1_final_reg_sweep(seed=0):
    out_dir = cfg.OUT_DIR / "h1_embeddings"
    plot_dir = out_dir / "plots"
    audit = export_final_h1_splits(max_overlap=0.15, seed=seed)
    configs = [
        {"name": "baseline", "enc_widths": (256, 128), "hidden_dim": 64, "n_hidden": 2,
         "bit_dropout": 0.20, "dropout": 0.15, "wd": 1e-4},
        {"name": "reg1", "enc_widths": (256, 128), "hidden_dim": 64, "n_hidden": 2,
         "bit_dropout": 0.40, "dropout": 0.30, "wd": 1e-2},
        {"name": "reg2", "enc_widths": (256, 128), "hidden_dim": 32, "n_hidden": 1,
         "bit_dropout": 0.40, "dropout": 0.30, "wd": 3e-2},
        {"name": "reg3", "enc_widths": (128, 64), "hidden_dim": 32, "n_hidden": 1,
         "bit_dropout": 0.35, "dropout": 0.25, "wd": 1e-2},
    ]
    summary_rows = []
    all_curves = {}
    best = None
    for conf in configs:
        train_df, val_df, feats, scaler, bits, phys, group_map, n_gates, geno_map, n_geno, tok_map, tensors = prepare_h1_final_train_val(seed=seed)
        model = build_model("class_delta", bits, phys, n_gates, n_geno, len(tok_map),
                            enc_widths=conf["enc_widths"], hidden_dim=conf["hidden_dim"],
                            n_hidden=conf["n_hidden"], dropout=conf["dropout"],
                            bit_dropout=conf["bit_dropout"],
                            y_mean=float(tensors["train"]["y"].mean()), seed=seed)
        fit_info = fit_h1_to_h3val_with_curves(model, tensors, val_df, lr=1e-3, wd=conf["wd"],
                                               lam=0.05, seed=seed)
        train_pred = _predictions(model, tensors["train"])
        val_pred = _predictions(model, tensors["val"])
        train_metrics = metrics_from_arrays(tensors["train"]["y"].numpy(), train_pred)
        val_metrics = metrics_from_arrays(tensors["val"]["y"].numpy(), val_pred)
        breakdown = h1_val_breakdowns(val_df, val_pred)
        row = _summary_row(conf, fit_info, train_metrics, val_metrics, breakdown)
        row.update({"enc_widths": str(conf["enc_widths"]), "hidden_dim": conf["hidden_dim"],
                    "n_hidden": conf["n_hidden"], "bit_dropout": conf["bit_dropout"],
                    "dropout": conf["dropout"], "weight_decay": conf["wd"]})
        summary_rows.append(row)
        tag = f"h1_final_{conf['name']}_class_delta_w{conf['enc_widths'][0]}_{conf['enc_widths'][1]}_h{conf['hidden_dim']}_L{conf['n_hidden']}_s{seed}"
        curves_path = out_dir / f"{tag}_loss_curves.csv"
        fit_info["curves"].to_csv(curves_path, index=False)
        all_curves[conf["name"]] = fit_info["curves"]
        candidate = {"config": conf, "summary": row, "val_pred": val_pred, "val_df": val_df.copy(),
                     "model": model, "fit_info": fit_info, "curves_path": curves_path}
        if best is None or row["val_mae"] < best["summary"]["val_mae"]:
            best = candidate
    summary_df = pd.DataFrame(summary_rows).sort_values("val_mae").reset_index(drop=True)
    summary_path = out_dir / "h1_final_reg_sweep_val.csv"
    summary_df.to_csv(summary_path, index=False)
    plot_paths = _plot_reg_sweep(all_curves, summary_df, best["config"]["name"],
                                 best["val_df"], best["val_pred"], plot_dir)
    print("Final split audit")
    print(json.dumps({"final": audit["final"], "paths": audit["paths"]}, indent=2))
    print("Regularization sweep")
    cols = ["config", "best_epoch", "train_mae", "val_mae", "val_pearson",
            "val_unseen_mae", "val_unseen_pearson", "class_WT_mae", "class_WT_pearson"]
    print(summary_df[cols].to_string(index=False))
    print("Exported paths")
    print(f"train_csv: {H1_TRAIN_FINAL_CSV}")
    print(f"val_csv: {H1_VAL_FINAL_CSV}")
    print(f"test_csv: {H1_TEST_FINAL_CSV}")
    print(f"audit_json: {H1_FINAL_AUDIT_JSON}")
    print(f"summary_csv: {summary_path}")
    for name, path in plot_paths.items():
        print(f"{name}_png: {path}")
    return audit, summary_df, plot_paths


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


def export_h1_to_h3val_artifacts(model, feats, scaler, geno_map, group_map, h1_train_df,
                                 val_df, fit_info, train_metrics, val_metrics, val_breakdown,
                                 curves, hyperparameters, out_dir, tag):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        z_drug = model.encoder(torch.arange(len(feats.ids))).detach().cpu().numpy()
    delta_g = (model.delta.weight.detach().cpu().numpy()
               if model.delta is not None else np.zeros((0, 0), dtype=np.float32))
    geno_names = np.array(_ordered_names(geno_map))
    npz_path = out_dir / f"{tag}_embeddings.npz"
    np.savez(
        npz_path,
        ik14=np.array(feats.ids),
        z_drug=z_drug,
        class_order=np.array(cfg.H1_CLASS_ORDER),
        readout_weight=model.readout.weight.detach().cpu().numpy(),
        readout_bias=model.readout.bias.detach().cpu().numpy(),
        geno_names=geno_names,
        delta_g=delta_g,
        scaler_mean=scaler["mean"],
        scaler_std=scaler["std"],
        scaler_clip=np.array([scaler["clip"]], dtype=np.float32),
    )
    curves_path = out_dir / f"{tag}_loss_curves.csv"
    curves.to_csv(curves_path, index=False)
    eval_path = out_dir / f"{tag}_eval.json"
    payload = {
        "hyperparameters": hyperparameters,
        "best_epoch": int(fit_info["best_epoch"]),
        "early_stop_epoch": int(fit_info["early_stop_epoch"]),
        "train": train_metrics,
        "h3_val": val_metrics,
        "h3_val_breakdown": val_breakdown,
        "n_train": int(len(h1_train_df)),
        "n_h3_val": int(len(val_df)),
        "n_compounds": int(len(feats.ids)),
        "z_drug_shape": list(z_drug.shape),
        "group_names": _ordered_names(group_map),
    }
    eval_path.write_text(json.dumps(payload, indent=2))
    return {"npz": npz_path, "loss_curves": curves_path, "eval": eval_path}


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


def train_h1_to_h3val(arm="class_delta", enc_widths=(256, 128), hidden_dim=64, n_hidden=2,
                      dropout=0.15, lam=0.05, lr=1e-3, wd=1e-2, seed=0):
    (h1_train, h3_val, feats, scaler, bits, phys, group_map, n_gates, geno_map, n_geno,
     tok_map, tensors) = prepare_h1_to_h3val(arm=arm, seed=seed)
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
    fit_info = fit_h1_to_h3val_with_curves(
        model,
        tensors,
        h3_val,
        lr=lr,
        wd=wd,
        lam=lam,
        seed=seed,
    )
    train_pred = _predictions(model, tensors["train"])
    val_pred = _predictions(model, tensors["val"])
    train_metrics = metrics_from_arrays(tensors["train"]["y"].numpy(), train_pred)
    val_metrics = metrics_from_arrays(tensors["val"]["y"].numpy(), val_pred)
    breakdown = val_breakdowns(h3_val, val_pred)
    tag = f"h1_to_h3val_{arm}_w{enc_widths[0]}_{enc_widths[1]}_h{hidden_dim}_L{n_hidden}_s{seed}"
    hyperparameters = {
        "arm": arm,
        "enc_widths": list(enc_widths),
        "d_embed": D_EMBED,
        "hidden_dim": hidden_dim,
        "n_hidden": n_hidden,
        "dropout": dropout,
        "bit_dropout": 0.2,
        "lam": lam,
        "lr": lr,
        "wd": wd,
        "seed": seed,
    }
    paths = export_h1_to_h3val_artifacts(
        model,
        feats,
        scaler,
        geno_map,
        group_map,
        h1_train,
        h3_val,
        fit_info,
        train_metrics,
        val_metrics,
        breakdown,
        fit_info["curves"],
        hyperparameters,
        cfg.OUT_DIR / "h1_embeddings",
        tag,
    )

    print("Best / stopping")
    print({"best_epoch": fit_info["best_epoch"], "early_stop_epoch": fit_info["early_stop_epoch"]})
    print("Train metrics")
    print(train_metrics)
    print("H3 Val metrics")
    print(val_metrics)
    print("H3 Val unseen/seen ik14 breakdown")
    print({"unseen_ik14": breakdown["unseen_ik14"], "seen_ik14": breakdown["seen_ik14"]})
    print("H3 Val per-class/role breakdown")
    print(pd.DataFrame(breakdown["by_class_role"]).to_string(index=False))
    print("Artifacts")
    for name, path in paths.items():
        print(f"{name}: {path}")
    return model, {"train": train_metrics, "h3_val": val_metrics, "breakdown": breakdown}, paths


def run_diagnostics_cli():
    result = run_h1_diagnostics()
    print("Baseline summary")
    print(result["baseline_summary"][["model", "stratum", "mse", "rmse", "mae", "r2", "pearson", "spearman"]].to_string(index=False))
    print("NN LR sweep summary")
    print(result["lr_summary"][["config", "best_epoch", "val_mse", "val_rmse", "val_mae", "val_r2", "val_pearson", "WT_MSE", "WT_Pearson"]].to_string(index=False))
    print("WT variance components")
    print(json.dumps(result["wt_variance"], indent=2))
    print("Saved paths")
    print(f"baselines_csv: {result['baseline_paths']['predictions']}")
    print(f"baselines_summary_csv: {result['baseline_paths']['summary']}")
    print(f"lr_sweep_csv: {H1_LR_SWEEP_VAL_CSV}")
    print(f"best_nn_predictions_csv: {result['best_pred_path']}")
    print(f"wt_variance_json: {result['variance_path']}")
    for name, path in result["plot_paths"].items():
        print(f"{name}_png: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="H1 model utilities")
    parser.add_argument("--step", choices=["1", "diagnostics", "final-sweep", "h3val"], default="diagnostics",
                        help="Entry point to run. Use --step 1 for the fixed Step 1 H1 train->val run.")
    args = parser.parse_args(argv)
    if args.step == "1":
        run_step1()
    elif args.step == "final-sweep":
        run_h1_final_reg_sweep()
    elif args.step == "h3val":
        train_h1_to_h3val()
    else:
        run_diagnostics_cli()


if __name__ == "__main__":
    main()
