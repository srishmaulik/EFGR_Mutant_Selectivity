"""Five-fold paper-grouped cross-validation inside the training data (fixed U10 and M06 recipes)."""
import csv
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from . import config as cfg, features, features_unimol, groupings, nn_data_h1
from . import tune_h1_v2 as v2


PYTHON = Path(sys.executable)  # the interpreter you launched this script with (was a hard-coded personal path)
OUT_ROOT = cfg.ROOT / "h3_selectivity/outputs/models_run1/h1_cv_part_a"
REPORT_PATH = cfg.ROOT / "h1_cv_and_test.md"
TRAIN_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_train_final.csv"
SEARCH_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_search_v2.csv"
UNIMOL_SAFE_NPZ = cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls_safe.npz"
CONFIG_IDS = ["U10", "M06"]
SEEDS = list(range(10, 20))
N_FOLDS = 5
FOLD_SEED = 0
INNER_SEED = 1


def require_python():
    import sys
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"wrong interpreter: {sys.executable}; expected {PYTHON}")


def read_configs():
    with open(SEARCH_CSV, newline="") as f:
        rows = {r["run_id"]: r for r in csv.DictReader(f)}
    missing = [rid for rid in CONFIG_IDS if rid not in rows]
    if missing:
        raise AssertionError(f"missing search rows: {missing}")
    return {rid: v2.row_to_config(rows[rid]) for rid in CONFIG_IDS}, {rid: rows[rid] for rid in CONFIG_IDS}


def metric_block(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred)
    y = y[ok]
    pred = pred[ok]
    if len(y) == 0:
        return {"n": 0, "mae": np.nan, "mse": np.nan, "pearson": np.nan, "spearman": np.nan, "bias": np.nan}
    err = pred - y
    pear = np.nan if len(y) < 3 or np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])
    spear = np.nan if len(y) < 3 or np.ptp(y) == 0 or np.ptp(pred) == 0 else float(spearmanr(y, pred)[0])
    return {"n": int(len(y)), "mae": float(np.abs(err).mean()), "mse": float(np.mean(err * err)),
            "pearson": pear, "spearman": spear, "bias": float(err.mean())}


def format_float(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.6f}"
    return str(x)


def markdown_table(rows, columns):
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(format_float(row.get(c, "")) for c in columns) + " |")
    return "\n".join(out)


def make_folds(train_df):
    per_doc = train_df.groupby("document_key").agg(
        rows=("pIC50", "size"),
        **{f"class_{c}": ("class", lambda s, c=c: int((s == c).sum())) for c in cfg.H1_CLASS_ORDER},
    ).reset_index()
    rng = np.random.default_rng(FOLD_SEED)
    per_doc["tie"] = rng.random(len(per_doc))
    ordered = per_doc.sort_values(["rows", "tie"], ascending=[False, True]).reset_index(drop=True)
    fold_rows = np.zeros(N_FOLDS, dtype=int)
    assign = {}
    for _, row in ordered.iterrows():
        fold = int(np.argmin(fold_rows))
        assign[str(row["document_key"])] = fold
        fold_rows[fold] += int(row["rows"])
    table = per_doc.drop(columns=["tie"]).copy()
    table["fold"] = table["document_key"].astype(str).map(assign).astype(int)
    table = table.sort_values(["fold", "document_key"]).reset_index(drop=True)
    train_df = train_df.copy()
    train_df["outer_fold"] = train_df["document_key"].astype(str).map(assign).astype(int)
    return train_df, table


def inner_split(outer_train_df, fold):
    docs = np.array(sorted(outer_train_df["document_key"].astype(str).unique()))
    rng = np.random.default_rng(INNER_SEED + fold)
    docs = rng.permutation(docs)
    n_inner = max(1, int(round(0.15 * len(docs))))
    inner_docs = set(docs[:n_inner])
    inner = outer_train_df[outer_train_df["document_key"].astype(str).isin(inner_docs)].reset_index(drop=True)
    fit = outer_train_df[~outer_train_df["document_key"].astype(str).isin(inner_docs)].reset_index(drop=True)
    assert set(fit["document_key"].astype(str)).isdisjoint(set(inner["document_key"].astype(str)))
    return fit, inner


def featurize_train_partition(train_df):
    compounds = train_df[["resolved_compound_id", "ik14", "smiles"]].drop_duplicates().reset_index(drop=True)
    feats = features.featurize(compounds)
    raw_unimol = features_unimol.align_embeddings(feats, UNIMOL_SAFE_NPZ)
    return feats, raw_unimol


def valid_frame(df, feats, group_map, geno_map):
    df = df.copy()
    df["_cv_row"] = np.arange(len(df), dtype=int)
    ok = df["ik14"].astype(str).isin(feats.index)
    ok &= df["genotype_label"].astype(str).isin(group_map)
    ok &= df["genotype_label"].astype(str).isin(geno_map)
    out = df[ok].reset_index(drop=True)
    return out, int((~ok).sum())


def tensors_for(fit_df, inner_df, oof_df, feats, c):
    group_map, n_gates = groupings.make_grouping("class", fit_df, seed=0, col="genotype_label")
    geno_map, n_geno = groupings.make_grouping("singleton", fit_df, col="genotype_label")
    token_map = groupings.token_map(fit_df, col="genotype_label")
    paper_map = nn_data_h1.build_paper_map(fit_df) if c["paper_offset"] else {}
    fit_ok, fit_missing = valid_frame(fit_df, feats, group_map, geno_map)
    inner_ok, inner_missing = valid_frame(inner_df, feats, group_map, geno_map)
    oof_ok, oof_missing = valid_frame(oof_df, feats, group_map, geno_map)
    tensors = {
        "train": nn_data_h1.split_tensors_h1(fit_ok, feats, group_map, geno_map, token_map, paper_map),
        "inner": nn_data_h1.split_tensors_h1(inner_ok, feats, group_map, geno_map, token_map, paper_map),
        "oof": nn_data_h1.split_tensors_h1(oof_ok, feats, group_map, geno_map, token_map, paper_map),
    }
    if not c["paper_offset"]:
        for t in tensors.values():
            t["paper"] = torch.zeros(len(t["y"]), dtype=torch.long)
    return n_gates, n_geno, len(paper_map), tensors, {"fit": fit_missing, "inner": inner_missing, "oof": oof_missing}, {"fit": fit_ok, "inner": inner_ok, "oof": oof_ok}


def materialize_features(feats, raw_unimol, fit_df, c):
    phys_scaler = v2.fit_phys_scaler(feats, fit_df["ik14"], c["physchem_clip"])
    morgan_bits = torch.tensor(feats.bits, dtype=torch.float32)
    phys = torch.tensor(features.apply_scaler(feats.phys_raw, phys_scaler), dtype=torch.float32)
    emb_scaler = None
    if c["encoder"] == "unimol" and c["embedding_scaling"] == "zscore":
        emb_scaler = features_unimol.fit_scaler(feats, raw_unimol, fit_df["ik14"])
        unimol_arr = features_unimol.apply_scaler(raw_unimol, emb_scaler)
    else:
        unimol_arr = v2.apply_embedding_scaling(raw_unimol, feats, fit_df["ik14"], c["embedding_scaling"])
    unimol = torch.tensor(unimol_arr, dtype=torch.float32)
    return {"morgan": morgan_bits, "unimol": unimol}, phys, phys_scaler, emb_scaler


def predict_model(model, tensors, c, y_mean, y_std):
    model.eval()
    with torch.no_grad():
        pred = model(tensors)
    arr = pred.detach().numpy()
    if c["target_standardize"]:
        arr = arr * y_std + y_mean
    return arr


def fit_one(fold, config_name, config, seed, fit_df, inner_df, oof_df, feats, raw_unimol):
    c = deepcopy(config)
    c["seed"] = seed
    bits, phys, phys_scaler, emb_scaler = materialize_features(feats, raw_unimol, fit_df, c)
    n_gates, n_geno, n_papers, tensors, missing, frames = tensors_for(fit_df, inner_df, oof_df, feats, c)
    if len(tensors["inner"]["y"]) == 0:
        raise RuntimeError(f"empty inner validation after mapping fold={fold} config={config_name} seed={seed}")
    y_train = tensors["train"]["y"]
    y_mean_orig = float(y_train.mean())
    y_std = float(y_train.std(unbiased=False)) if c["target_standardize"] else 1.0
    y_mean_model = 0.0 if c["target_standardize"] else y_mean_orig
    model = v2.build_model(bits, phys, c, n_gates, n_geno, n_papers, y_mean_model)
    opt = v2.optimizer_for(model, c)
    sched = v2.scheduler_for(opt, c)
    g = torch.Generator().manual_seed(seed)
    best = {"mae": float("inf"), "state": None, "epoch": -1}
    bad = 0
    rows = []
    start = time.time()
    for epoch in range(c["max_epochs"]):
        model.train()
        perm = torch.randperm(len(tensors["train"]["y"]), generator=g)
        for i in range(0, len(perm), c["batch"]):
            b = {k: v[perm[i:i + c["batch"]]] for k, v in tensors["train"].items()}
            raw_pred = model(b)
            loss = v2.loss_value(raw_pred, b["y"], c, y_mean_orig, y_std)
            if c["lam"] > 0 and hasattr(model, "penalty"):
                loss = loss + c["lam"] * model.penalty()
            opt.zero_grad()
            loss.backward()
            if c["grad_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
        inner_pred = predict_model(model, tensors["inner"], c, y_mean_orig, y_std)
        inner_m = metric_block(tensors["inner"]["y"].numpy(), inner_pred)
        if sched is not None:
            sched.step(inner_m["mae"] if c["scheduler"] == "plateau" else None)
        rows.append({"epoch": epoch, "inner_mae": inner_m["mae"], "inner_mse": inner_m["mse"]})
        if inner_m["mae"] < best["mae"] - 1e-4:
            best = {"mae": inner_m["mae"], "state": {k: v.detach().clone() for k, v in model.state_dict().items()}, "epoch": epoch}
            bad = 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best["state"])
    model.eval()
    mapped_pred = predict_model(model, tensors["oof"], c, y_mean_orig, y_std)
    full_pred = np.full(len(oof_df), np.nan, dtype=float)
    full_pred[frames["oof"]["_cv_row"].to_numpy(dtype=int)] = mapped_pred
    pred_df = oof_df[["document_key", "resolved_compound_id", "ik14", "genotype_label", "class", "assay_format", "pIC50", "outer_fold"]].copy()
    pred_df = pred_df.rename(columns={"pIC50": "y_true"})
    pred_df["config"] = config_name
    pred_df["seed"] = seed
    pred_df["y_pred"] = full_pred
    seconds = time.time() - start
    return {
        "pred": pred_df,
        "epoch_log": pd.DataFrame(rows),
        "checkpoint": {"state_dict": model.state_dict(), "config": c, "phys_scaler": phys_scaler,
                       "unimol_scaler": emb_scaler, "best_epoch": best["epoch"],
                       "early_stop_epoch": rows[-1]["epoch"], "missing": missing},
        "summary": {"fold": fold, "config": config_name, "seed": seed, "best_epoch": int(best["epoch"]),
                    "early_stop_epoch": int(rows[-1]["epoch"]), "best_inner_mae": float(best["mae"]),
                    "seconds": float(seconds), **{f"missing_{k}": v for k, v in missing.items()}},
    }


def baseline_predictions(fit_df, target_df):
    train_mean = float(fit_df["pIC50"].mean())
    class_means = fit_df.groupby("class")["pIC50"].mean().to_dict()
    return {
        "train_mean": np.full(len(target_df), train_mean, dtype=float),
        "train_class_mean": target_df["class"].map(class_means).fillna(train_mean).to_numpy(dtype=float),
    }, train_mean, class_means


def pair_frame(df):
    val = df.reset_index(drop=True).copy()
    wt_groups = val[val["class"].eq("WT")].groupby(["document_key", "ik14"]).groups
    muts = val[~val["class"].eq("WT")].copy()
    rows = []
    for mi, row in muts.iterrows():
        key = (row["document_key"], row["ik14"])
        if key not in wt_groups:
            continue
        wi = int(list(wt_groups[key])[0])
        wt = val.iloc[wi]
        rows.append({"pair_index": len(rows), "mut_idx": int(mi), "wt_idx": wi, "document_key": row["document_key"],
                     "ik14": row["ik14"], "class": row["class"], "delta": float(row["pIC50"] - wt["pIC50"]),
                     "mut_true": float(row["pIC50"]), "wt_true": float(wt["pIC50"]), "outer_fold": int(row["outer_fold"])})
    return pd.DataFrame(rows)


def delta_metric_rows(base_df, pred_maps, class_mean_maps):
    pairs = pair_frame(base_df)
    rows = []
    if len(pairs) == 0:
        return rows, pairs
    for name, pred in pred_maps.items():
        mut_pred = pred[pairs["mut_idx"].to_numpy(dtype=int)]
        wt_pred = pred[pairs["wt_idx"].to_numpy(dtype=int)]
        measured_wt_pred = mut_pred - pairs["wt_true"].to_numpy(dtype=float)
        pred_delta = mut_pred - wt_pred
        rows.append({"model": name, "wt_mode": "predicted_wt", **metric_block(pairs["delta"], pred_delta),
                     "n_pairs": int(len(pairs)), "n_papers": int(pairs["document_key"].nunique())})
        rows.append({"model": name, "wt_mode": "measured_wt", **metric_block(pairs["delta"], measured_wt_pred),
                     "n_pairs": int(len(pairs)), "n_papers": int(pairs["document_key"].nunique())})
    for name, class_means in class_mean_maps.items():
        train_mean = class_means["__train_mean__"]
        wt_mean = float(class_means.get("WT", train_mean))
        pred_delta = base_df.iloc[pairs["mut_idx"].to_numpy(dtype=int)]["class"].map(class_means).fillna(train_mean).to_numpy(dtype=float) - wt_mean
        rows.append({"model": f"{name}_class_delta", "wt_mode": "class_mean_delta", **metric_block(pairs["delta"], pred_delta),
                     "n_pairs": int(len(pairs)), "n_papers": int(pairs["document_key"].nunique())})
    rows.append({"model": "zero_delta", "wt_mode": "zero_delta", **metric_block(pairs["delta"], np.zeros(len(pairs))),
                 "n_pairs": int(len(pairs)), "n_papers": int(pairs["document_key"].nunique())})
    return rows, pairs


def add_fold_metrics(rows, fold, label, df, pred):
    m = metric_block(df["pIC50"], pred)
    rows.append({"fold": fold, "model": label, **m})


def summarize_sd(metric_rows):
    df = pd.DataFrame(metric_rows)
    keep = ["model", "mae", "mse", "pearson"]
    out = []
    for model, part in df.groupby("model", sort=False):
        row = {"model": model}
        for col in keep[1:]:
            vals = part[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(np.nanmean(vals))
            row[f"{col}_sd"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else np.nan
        out.append(row)
    return out


def missing_summary(epoch_rows):
    seen = {}
    for row in epoch_rows:
        key = (row["fold"], row["config"])
        seen[key] = {"fold": row["fold"], "config": row["config"],
                     "missing_fit": row.get("missing_fit", 0),
                     "missing_inner": row.get("missing_inner", 0),
                     "missing_oof": row.get("missing_oof", 0)}
    return [seen[k] for k in sorted(seen)]


def write_report(report):
    lines = []
    lines.append("# H1 Fixed-Configuration Cross-Validation and Test")
    lines.append("")
    lines.append("## Cross-validation")
    lines.append("")
    lines.append(f"- Source rows: `{TRAIN_CSV.relative_to(cfg.ROOT)}` only.")
    lines.append(f"- Uni-Mol cache: `{UNIMOL_SAFE_NPZ.relative_to(cfg.ROOT)}` only.")
    lines.append(f"- Outer folds: {N_FOLDS}, grouped by `document_key`, seed {FOLD_SEED}.")
    lines.append(f"- Inner early-stopping split: about 15% of fold-training papers, seed base {INNER_SEED}.")
    lines.append(f"- Ensemble seeds: {SEEDS[0]}-{SEEDS[-1]}.")
    lines.append("- Blend: fixed 50/50 U10/M06. No tuning or blend selection from CV results.")
    lines.append("")
    lines.append("### Fixed Configurations")
    lines.append(markdown_table(report["config_rows"], ["config", "encoder", "lr", "scheduler", "loss", "encoder_wd", "batch", "patience", "max_epochs", "init"]))
    lines.append("")
    lines.append("### Fold Counts")
    lines.append(markdown_table(report["fold_counts"], ["fold", "papers", "rows"] + [f"class_{c}" for c in cfg.H1_CLASS_ORDER]))
    lines.append("")
    lines.append("### Paper-to-Fold Table")
    lines.append(markdown_table(report["paper_table"], ["document_key", "fold", "rows"] + [f"class_{c}" for c in cfg.H1_CLASS_ORDER]))
    lines.append("")
    lines.append("### Chosen Epochs")
    lines.append(markdown_table(report["epoch_rows"], ["fold", "config", "seed", "best_epoch", "early_stop_epoch", "best_inner_mae", "seconds", "missing_oof"]))
    lines.append("")
    lines.append("### Missing Predictions and Exclusions")
    lines.append("Rows are excluded only when a genotype is absent from that fold's fit-only genotype map. Counts are per fold/config and identical across seeds.")
    lines.append(markdown_table(missing_summary(report["epoch_rows"]), ["fold", "config", "missing_fit", "missing_inner", "missing_oof"]))
    lines.append("")
    lines.append("### Potency Metrics by Fold")
    lines.append(markdown_table(report["potency_fold_rows"], ["fold", "model", "n", "mae", "mse", "pearson"]))
    lines.append("")
    lines.append("### Potency Pooled OOF Metrics")
    lines.append(markdown_table(report["potency_pooled_rows"], ["model", "n", "mae", "mse", "pearson"]))
    lines.append("")
    lines.append("### Fold Variability")
    lines.append("SD is across the five outer folds.")
    lines.append(markdown_table(report["potency_sd_rows"], ["model", "mae_mean", "mae_sd", "mse_mean", "mse_sd", "pearson_mean", "pearson_sd"]))
    lines.append("")
    lines.append("### Matched-Pair Selectivity by Fold")
    lines.append(markdown_table(report["delta_fold_rows"], ["fold", "model", "wt_mode", "n", "n_pairs", "n_papers", "mae", "mse", "pearson"]))
    lines.append("")
    lines.append("### Matched-Pair Selectivity Pooled OOF")
    lines.append(markdown_table(report["delta_pooled_rows"], ["model", "wt_mode", "n", "n_pairs", "n_papers", "mae", "mse", "pearson"]))
    lines.append("")
    lines.append("### Outputs")
    for item in report["outputs"]:
        lines.append(f"- `{item}`")
    lines.append("")
    lines.append("## Final test: pending")
    lines.append("")
    lines.append("Part B was not run. No validation/test scoring was performed in this run.")
    REPORT_PATH.write_text("\n".join(lines) + "\n")


def main():
    require_python()
    torch.set_num_threads(4)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(TRAIN_CSV)
    assert train_df["split"].eq("train").all()
    assert len(train_df) == 6670, len(train_df)
    train_df, paper_table = make_folds(train_df)
    feats, raw_unimol = featurize_train_partition(train_df)
    configs, config_src = read_configs()
    all_seed_preds = []
    epoch_rows = []
    potency_fold_rows = []
    fold_pred_maps = []
    class_mean_maps = []
    outputs = []

    paper_table.to_csv(OUT_ROOT / "paper_to_fold.csv", index=False)
    outputs.append(str((OUT_ROOT / "paper_to_fold.csv").relative_to(cfg.ROOT)))

    for fold in range(N_FOLDS):
        oof_df = train_df[train_df["outer_fold"].eq(fold)].reset_index(drop=True)
        outer_train = train_df[~train_df["outer_fold"].eq(fold)].reset_index(drop=True)
        fit_df, inner_df = inner_split(outer_train, fold)
        fold_dir = OUT_ROOT / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        baseline_preds, train_mean, class_means = baseline_predictions(fit_df, oof_df)
        fold_preds = {**baseline_preds}
        class_means_with_mean = dict(class_means)
        class_means_with_mean["__train_mean__"] = train_mean
        class_mean_maps.append((fold, {"train": class_means_with_mean}))
        for name, pred in baseline_preds.items():
            add_fold_metrics(potency_fold_rows, fold, name, oof_df, pred)
        for config_name, config in configs.items():
            seed_preds = []
            for seed in SEEDS:
                result = fit_one(fold, config_name, config, seed, fit_df, inner_df, oof_df, feats, raw_unimol)
                pred_path = fold_dir / f"{config_name}_seed{seed}_oof_predictions.csv"
                log_path = fold_dir / f"{config_name}_seed{seed}_epoch_log.csv"
                ckpt_path = fold_dir / f"{config_name}_seed{seed}_checkpoint.pt"
                result["pred"].to_csv(pred_path, index=False)
                result["epoch_log"].to_csv(log_path, index=False)
                torch.save(result["checkpoint"], ckpt_path)
                outputs.extend([str(pred_path.relative_to(cfg.ROOT)), str(log_path.relative_to(cfg.ROOT)), str(ckpt_path.relative_to(cfg.ROOT))])
                all_seed_preds.append(result["pred"])
                seed_preds.append(result["pred"]["y_pred"].to_numpy(dtype=float))
                epoch_rows.append(result["summary"])
                print(f"CV fold={fold} config={config_name} seed={seed} best_epoch={result['summary']['best_epoch']} seconds={result['summary']['seconds']:.1f}", flush=True)
            ens = np.mean(np.stack(seed_preds), axis=0)
            fold_preds[config_name] = ens
            add_fold_metrics(potency_fold_rows, fold, config_name, oof_df, ens)
        fold_preds["blend_U10_M06_w0.5"] = 0.5 * fold_preds["U10"] + 0.5 * fold_preds["M06"]
        add_fold_metrics(potency_fold_rows, fold, "blend_U10_M06_w0.5", oof_df, fold_preds["blend_U10_M06_w0.5"])
        fold_pred_maps.append((fold, oof_df, fold_preds))

    seed_pred_all = pd.concat(all_seed_preds, ignore_index=True)
    seed_pred_all.to_csv(OUT_ROOT / "all_seed_oof_predictions.csv", index=False)
    pd.DataFrame(epoch_rows).to_csv(OUT_ROOT / "chosen_epochs.csv", index=False)
    outputs.extend([str((OUT_ROOT / "all_seed_oof_predictions.csv").relative_to(cfg.ROOT)),
                    str((OUT_ROOT / "chosen_epochs.csv").relative_to(cfg.ROOT))])

    pooled_parts = []
    delta_fold_rows = []
    for fold, oof_df, pred_map in fold_pred_maps:
        out = oof_df.copy().reset_index(drop=True)
        for name, pred in pred_map.items():
            out[f"pred_{name}"] = pred
        pooled_parts.append(out)
        class_maps = dict(class_mean_maps[fold][1])
        rows, _ = delta_metric_rows(oof_df, pred_map, class_maps)
        for row in rows:
            row["fold"] = fold
            delta_fold_rows.append(row)
    pooled = pd.concat(pooled_parts, ignore_index=True)
    pooled.to_csv(OUT_ROOT / "ensemble_oof_predictions.csv", index=False)
    outputs.append(str((OUT_ROOT / "ensemble_oof_predictions.csv").relative_to(cfg.ROOT)))

    potency_pooled_rows = []
    for name in ["U10", "M06", "blend_U10_M06_w0.5", "train_mean", "train_class_mean"]:
        potency_pooled_rows.append({"model": name, **metric_block(pooled["pIC50"], pooled[f"pred_{name}"])})

    pooled_pred_map = {name: pooled[f"pred_{name}"].to_numpy(dtype=float)
                       for name in ["U10", "M06", "blend_U10_M06_w0.5", "train_mean", "train_class_mean"]}
    delta_pooled_rows, _ = delta_metric_rows(pooled, pooled_pred_map, {})

    fold_counts = []
    for fold, part in train_df.groupby("outer_fold", sort=True):
        row = {"fold": int(fold), "papers": int(part["document_key"].nunique()), "rows": int(len(part))}
        counts = part["class"].value_counts().to_dict()
        for c in cfg.H1_CLASS_ORDER:
            row[f"class_{c}"] = int(counts.get(c, 0))
        fold_counts.append(row)

    config_rows = []
    for name, c in configs.items():
        config_rows.append({"config": name, "encoder": c["encoder"], "lr": c["lr"], "scheduler": c["scheduler"],
                            "loss": c["loss"], "encoder_wd": c["encoder_wd"], "batch": c["batch"],
                            "patience": c["patience"], "max_epochs": c["max_epochs"], "init": c["init"]})

    report = {
        "config_rows": config_rows,
        "fold_counts": fold_counts,
        "paper_table": paper_table.to_dict("records"),
        "epoch_rows": epoch_rows,
        "potency_fold_rows": potency_fold_rows,
        "potency_pooled_rows": potency_pooled_rows,
        "potency_sd_rows": summarize_sd(potency_fold_rows),
        "delta_fold_rows": delta_fold_rows,
        "delta_pooled_rows": delta_pooled_rows,
        "outputs": outputs,
    }
    (OUT_ROOT / "cv_report_data.json").write_text(json.dumps(report, indent=2))
    outputs.append(str((OUT_ROOT / "cv_report_data.json").relative_to(cfg.ROOT)))
    write_report(report)
    print(f"REPORT {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
