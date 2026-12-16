"""Rebuilds the random-group control models and checks that they reproduce the validation reference."""
import csv
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as cfg, features, features_unimol, groupings, metrics, nn_data_h1, train
from . import tune_h1_arms as arms
from . import tune_h1_ens as ens
from . import tune_h1_v2 as v2


OUT_DIR = cfg.ROOT / "h3_selectivity/outputs/models_run1/h1_random_noclass_control_test"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
PRED_DIR = OUT_DIR / "predictions"
REPORT_PATH = cfg.ROOT / "h1_cv_and_test.md"
ENSEMBLE_CSV = cfg.OUT_DIR / "h1_embeddings/h1_ensemble.csv"
H1_TEST = cfg.OUT_DIR / "h1_embeddings/h1_test_final_capped_15pct.csv"
H1_TRAIN_FINAL = cfg.OUT_DIR / "h1_embeddings/h1_train_final.csv"
H1_VAL_FINAL = cfg.OUT_DIR / "h1_embeddings/h1_val_final_capped_15pct.csv"
SAFE_CACHE = cfg.OUT_DIR / "h1_embeddings/unimol/unimol_cls_safe.npz"

ENCODERS = [("unimol", "U01"), ("morgan", "M01")]
TRAIN_SEEDS = [10, 11, 12, 13, 14]
RANDOM_MAP_SEEDS = [0, 1, 2]


def fmt(x):
    if x is None:
        return "not available"
    if isinstance(x, float) and not np.isfinite(x):
        return "not available"
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.6f}"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return str(x)


def table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(fmt(row.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def load_stored_arm_rows():
    with open(ENSEMBLE_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for row in rows:
        if row["kind"] == "ARM":
            out[row["config_a"]] = row
    return out


def fit_phys_scaler(feats, train_ik14, clip):
    rows = [feats.index[k] for k in sorted(set(train_ik14))]
    x = feats.phys_raw[rows]
    std = x.std(axis=0)
    return {"cols": cfg.PHYSCHEM_COLS, "mean": x.mean(axis=0), "std": np.where(std > 0, std, 1.0),
            "clip": float(clip), "n_train_compounds": len(rows)}


def materialize_features_with_scalers(base, c):
    feats = base["feats"]
    phys_scaler = fit_phys_scaler(feats, base["train_df"]["ik14"], c["physchem_clip"])
    phys = torch.tensor(features.apply_scaler(feats.phys_raw, phys_scaler), dtype=torch.float32)
    morgan_bits = torch.tensor(feats.bits, dtype=torch.float32)
    unimol_scaler = None
    if c["embedding_scaling"] == "zscore":
        unimol_scaler = features_unimol.fit_scaler(feats, base["raw_unimol"], base["train_df"]["ik14"])
        unimol_arr = features_unimol.apply_scaler(base["raw_unimol"], unimol_scaler)
    else:
        unimol_arr = v2.apply_embedding_scaling(base["raw_unimol"], feats, base["train_df"]["ik14"], c["embedding_scaling"])
    bits = {"morgan": morgan_bits, "unimol": torch.tensor(unimol_arr, dtype=torch.float32)}
    return bits, phys, phys_scaler, unimol_scaler


def maps_and_tensors(base, arm, map_seed, use_delta=False):
    train_df = base["train_df"]
    val_df = base["val_df"]
    feats = base["feats"]
    map_df = pd.concat([train_df, val_df], ignore_index=True)
    if arm == "class":
        group_map, n_gates = groupings.make_grouping("class", map_df, seed=0, col="genotype_label")
    elif arm == "random":
        group_map, n_gates = groupings.make_grouping("random", map_df, seed=map_seed, col="genotype_label")
    else:
        raise ValueError(arm)
    if group_map.get("WT") != max(group_map.values()):
        raise AssertionError("WT must keep its own group")
    geno_map, n_geno_full = groupings.make_grouping("singleton", map_df, col="genotype_label")
    token_map = groupings.token_map(map_df, col="genotype_label")
    tensors = {
        "train": nn_data_h1.split_tensors_h1(train_df, feats, group_map, geno_map, token_map, {}),
        "val": nn_data_h1.split_tensors_h1(val_df, feats, group_map, geno_map, token_map, {}),
    }
    tensors["train"]["paper"] = torch.zeros(len(train_df), dtype=torch.long)
    tensors["val"]["paper"] = torch.zeros(len(val_df), dtype=torch.long)
    maps = {"group_map": group_map, "geno_map": geno_map, "token_map": token_map,
            "n_gates": n_gates, "n_geno": n_geno_full if use_delta else 0, "n_papers": 0}
    return maps, tensors


def predict_model(model, tensors, c, y_mean, y_std):
    model.eval()
    with torch.no_grad():
        pred = model(tensors)
    arr = pred.detach().numpy()
    if c["target_standardize"]:
        arr = arr * y_std + y_mean
    if not np.isfinite(arr).all():
        raise RuntimeError("non-finite predictions")
    return arr


def metric_block(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - y
    pearson = np.nan if len(y) < 3 or np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])
    return {"n": int(len(y)), "mae": float(np.abs(err).mean()), "mse": float(np.mean(err * err)), "pearson": pearson}


def fit_one(base, config_name, config, encoder_label, arm, seed, map_seed=None):
    c = deepcopy(config)
    c["seed"] = int(seed)
    bits, phys, phys_scaler, unimol_scaler = materialize_features_with_scalers(base, c)
    maps, tensors = maps_and_tensors(base, arm, map_seed or 0, use_delta=False)
    y_train = tensors["train"]["y"]
    y_mean_orig = float(y_train.mean())
    y_std = float(y_train.std(unbiased=False)) if c["target_standardize"] else 1.0
    y_mean_model = 0.0 if c["target_standardize"] else y_mean_orig
    train.set_seed(seed)
    model = v2.build_model(bits, phys, c, maps["n_gates"], maps["n_geno"], maps["n_papers"], y_mean_model)
    opt = v2.optimizer_for(model, c)
    sched = v2.scheduler_for(opt, c)
    g = torch.Generator().manual_seed(seed)
    best = {"mae": float("inf"), "mse": float("inf"), "state": None, "epoch": -1}
    rows = []
    bad = 0
    start = time.time()
    for epoch in range(c["max_epochs"]):
        model.train()
        perm = torch.randperm(len(tensors["train"]["y"]), generator=g)
        for i in range(0, len(perm), c["batch"]):
            b = {k: v[perm[i:i + c["batch"]]] for k, v in tensors["train"].items()}
            raw = model(b)
            loss = v2.loss_value(raw, b["y"], c, y_mean_orig, y_std)
            if c["lam"] > 0 and hasattr(model, "penalty"):
                loss = loss + c["lam"] * model.penalty()
            opt.zero_grad()
            loss.backward()
            if c["grad_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
        val_pred = predict_model(model, tensors["val"], c, y_mean_orig, y_std)
        val_m = metric_block(tensors["val"]["y"].numpy(), val_pred)
        rows.append({"epoch": int(epoch), "val_mae": val_m["mae"], "val_mse": val_m["mse"], "val_pearson": val_m["pearson"]})
        if sched is not None:
            sched.step(val_m["mae"] if c["scheduler"] == "plateau" else None)
        if val_m["mae"] < best["mae"] - 1e-4:
            best = {"mae": val_m["mae"], "mse": val_m["mse"],
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}, "epoch": int(epoch)}
            bad = 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best["state"])
    val_pred = predict_model(model, tensors["val"], c, y_mean_orig, y_std)
    val_m = metric_block(tensors["val"]["y"].numpy(), val_pred)
    name = f"{encoder_label}_{arm}" if map_seed is None else f"{encoder_label}_{arm}_map{map_seed}"
    ckpt_path = CHECKPOINT_DIR / f"{name}_seed{seed}_best.pt"
    log_path = OUT_DIR / "epoch_logs" / f"{name}_seed{seed}_epoch_log.csv"
    pred_path = PRED_DIR / f"{name}_seed{seed}_val_predictions.npy"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(), "config_name": config_name, "encoder_label": encoder_label,
        "arm": arm, "map_seed": map_seed, "seed": int(seed), "config": c, "maps": maps,
        "phys_scaler": phys_scaler, "unimol_scaler": unimol_scaler, "y_mean_orig": y_mean_orig,
        "y_std": y_std, "best_epoch": int(best["epoch"]), "early_stop_epoch": int(rows[-1]["epoch"]),
        "best_val_mae": val_m["mae"], "best_val_mse": val_m["mse"],
    }, ckpt_path)
    pd.DataFrame(rows).to_csv(log_path, index=False)
    np.save(pred_path, val_pred.astype(np.float32))
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    reload_model = v2.build_model(bits, phys, loaded["config"], maps["n_gates"], maps["n_geno"], maps["n_papers"], y_mean_model)
    reload_model.load_state_dict(loaded["state_dict"])
    reload_pred = predict_model(reload_model, tensors["val"], loaded["config"], loaded["y_mean_orig"], loaded["y_std"])
    reload_max_abs = float(np.max(np.abs(reload_pred - val_pred)))
    if not np.allclose(reload_pred, val_pred):
        raise RuntimeError(f"reload mismatch for {name} seed {seed}: {reload_max_abs}")
    return {"name": name, "seed": int(seed), "best_epoch": int(best["epoch"]),
            "early_stop_epoch": int(rows[-1]["epoch"]), "best_val_mae": val_m["mae"],
            "best_val_mse": val_m["mse"], "seconds": float(time.time() - start),
            "checkpoint": str(ckpt_path.relative_to(cfg.ROOT)), "val_pred": val_pred,
            "reload_max_abs": reload_max_abs}


def ensemble_metric(base, preds):
    pred = np.mean(np.stack(preds), axis=0)
    y = base["val_df"]["pIC50"].to_numpy(dtype=float)
    return pred, metric_block(y, pred)


def validate_test_support(base, control_names):
    h1_test = pd.read_csv(H1_TEST)
    train_final = pd.read_csv(H1_TRAIN_FINAL)
    val_final = pd.read_csv(H1_VAL_FINAL)
    out = []
    for name, group_map in control_names.items():
        missing_genotypes = sorted(set(h1_test["genotype_label"].astype(str)) - set(group_map))
        out.append({"predictor": name, "rows": int(len(h1_test)), "papers": int(h1_test["document_key"].nunique()),
                    "missing_predictions": int(h1_test["genotype_label"].astype(str).isin(missing_genotypes).sum()),
                    "unsupported_categories": ", ".join(missing_genotypes) if missing_genotypes else "none"})
    compounds = pd.concat([f[["resolved_compound_id", "ik14", "smiles"]] for f in [train_final, val_final, h1_test]], ignore_index=True).drop_duplicates()
    feats = features.featurize(compounds)
    try:
        features_unimol.align_embeddings(feats, SAFE_CACHE)
        unimol_missing = "none"
    except AssertionError as exc:
        unimol_missing = str(exc)
    return out, unimol_missing


def paired_diff(df, control_col, ref_col):
    tmp = pd.DataFrame({"document_key": df["document_key"], "delta": df["pIC50"],
                        control_col: df[control_col], ref_col: df[ref_col]})
    diff, lo, hi = metrics.paired_mae_diff(tmp, control_col, ref_col, n_boot=2000, seed=0)
    return {"comparison": f"{control_col} - {ref_col}", "mae_diff": diff, "lo": lo, "hi": hi,
            "n_docs": int(tmp["document_key"].nunique())}


def append_report(report):
    lines = [
        "",
        "## Exploratory Control-Test: Random Groups and No-Class",
        "",
        "- Status: post-primary-test analysis; random-group validation controls were reconstructed from the original arm-comparison code, but exact 734-row H1 test scoring was not performed because the original random maps do not support a test-only genotype.",
        "- Configs: original `U01` for Uni-Mol and `M01` for Morgan; seeds 10-14; genotype embeddings off; paper offsets off; original train/validation partitions and early stopping.",
        "- Random-group provenance: `tune_h1_arms.py`, map seeds 0/1/2 via `groupings.make_grouping(\"random\")`; class-size preserving random permutation over train+validation mutant genotypes; WT kept as a separate final gate; potency labels were not shuffled.",
        "- No-class provenance: unavailable. No recoverable original H1 PyTorch pooled/no-class implementation with one shared output and no genotype embeddings was found; the existing H1 `global` grouping keeps WT as a separate gate and was not used as a replacement.",
        "- Uni-Mol test cache status: the committed frozen cache is train/validation only for this feature universe; the prior extended label-free test cache under `outputs/models_run1` is absent locally and was not regenerated.",
        "",
        "### Validation Reconstruction Gate",
        table(report["validation_rows"], ["predictor", "stored_val_mae", "reconstructed_val_mae", "abs_mae_diff", "stored_val_mse", "reconstructed_val_mse", "abs_mse_diff", "gate_status"]),
        "",
        "### Reload Checks",
        table(report["reload_rows"], ["predictor", "seed", "reload_max_abs_diff"]),
        "",
        "### Exact-Test Coverage Gate",
        table(report["coverage_rows"], ["predictor", "rows", "papers", "missing_predictions", "unsupported_categories"]),
        "",
        "### H1 Test Potency Metrics",
        table(report["h1_rows"], ["encoder", "model", "n", "papers", "mae", "mse", "pearson", "exclusions"]),
        "",
        "### H1 Test Paired Paper Bootstrap: Control Minus Robichaux",
        table(report["diff_rows"], ["comparison", "mae_diff", "lo", "hi", "n_docs"]),
        "",
        "### Local Outputs",
    ]
    for path in report["raw_outputs"]:
        lines.append(f"- `{path}`")
    with open(REPORT_PATH, "a") as f:
        f.write("\n".join(lines) + "\n")


def main():
    if Path(torch.__file__) is None:
        raise RuntimeError("torch import failed")
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stored = load_stored_arm_rows()
    base = v2.prepare_base()
    configs = {label: arms.load_config(run_id) for label, run_id in ENCODERS}
    run_rows = []
    val_ensembles = {}
    group_maps = {}
    for encoder_label, _ in ENCODERS:
        cfg_run = configs[encoder_label]
        # Reference Robichaux class predictions are reconstructed for provenance and paired-test readiness.
        class_preds = []
        for seed in TRAIN_SEEDS:
            result = fit_one(base, f"{encoder_label}_class", cfg_run, encoder_label, "class", seed)
            run_rows.append(result)
            class_preds.append(result["val_pred"])
        val_ensembles[f"{encoder_label}_class"] = ensemble_metric(base, class_preds)[0]
        for map_seed in RANDOM_MAP_SEEDS:
            preds = []
            for seed in TRAIN_SEEDS:
                result = fit_one(base, f"{encoder_label}_random_map{map_seed}", cfg_run, encoder_label, "random", seed, map_seed)
                run_rows.append(result)
                preds.append(result["val_pred"])
            val_ensembles[f"{encoder_label}_random_map{map_seed}"] = ensemble_metric(base, preds)[0]
        map_df = pd.concat([base["train_df"], base["val_df"]], ignore_index=True)
        for map_seed in RANDOM_MAP_SEEDS:
            group_maps[f"{encoder_label}_random_map{map_seed}"] = groupings.make_grouping("random", map_df, seed=map_seed, col="genotype_label")[0]
    for encoder_label, _ in ENCODERS:
        random_keys = [f"{encoder_label}_random_map{s}" for s in RANDOM_MAP_SEEDS]
        val_ensembles[f"{encoder_label}_random_mean"] = np.mean(np.stack([val_ensembles[k] for k in random_keys]), axis=0)

    validation_rows = []
    for name in ["unimol_random_map0", "unimol_random_map1", "unimol_random_map2", "unimol_random_mean",
                 "morgan_random_map0", "morgan_random_map1", "morgan_random_map2", "morgan_random_mean"]:
        stored_row = stored[name]
        pred, got = val_ensembles[name], metric_block(base["val_df"]["pIC50"], val_ensembles[name])
        mae_diff = abs(got["mae"] - float(stored_row["mae"]))
        mse_diff = abs(got["mse"] - float(stored_row["mse"]))
        validation_rows.append({"predictor": name, "stored_val_mae": float(stored_row["mae"]),
                                "reconstructed_val_mae": got["mae"], "abs_mae_diff": mae_diff,
                                "stored_val_mse": float(stored_row["mse"]), "reconstructed_val_mse": got["mse"],
                                "abs_mse_diff": mse_diff,
                                "gate_status": "pass" if mae_diff <= 0.001 and mse_diff <= 0.001 else "fail"})
    if any(r["gate_status"] != "pass" for r in validation_rows):
        raise RuntimeError("validation reproduction gate failed")

    coverage_rows, unimol_cache_status = validate_test_support(base, group_maps)
    h1_rows = []
    diff_rows = []
    for encoder_label, _ in ENCODERS:
        h1_rows.append({"encoder": encoder_label, "model": "random_mean", "n": 0, "papers": 0,
                        "mae": None, "mse": None, "pearson": None,
                        "exclusions": "not scored: unsupported test-only genotype under original random maps"})
        h1_rows.append({"encoder": encoder_label, "model": "no_class", "n": 0, "papers": 0,
                        "mae": None, "mse": None, "pearson": None,
                        "exclusions": "unavailable: no recoverable original one-shared-output implementation"})
        diff_rows.append({"comparison": f"{encoder_label}_random_mean - {encoder_label}_class", "mae_diff": None,
                          "lo": None, "hi": None, "n_docs": 0})
        diff_rows.append({"comparison": f"{encoder_label}_no_class - {encoder_label}_class", "mae_diff": None,
                          "lo": None, "hi": None, "n_docs": 0})

    summary = {
        "status": "validation_reconstructed_test_blocked",
        "validation_rows": validation_rows,
        "reload_rows": [{"predictor": r["name"], "seed": r["seed"], "reload_max_abs_diff": r["reload_max_abs"]} for r in run_rows],
        "coverage_rows": coverage_rows,
        "unimol_cache_status": unimol_cache_status,
        "h1_rows": h1_rows,
        "diff_rows": diff_rows,
        "raw_outputs": [],
    }
    summary_path = OUT_DIR / "random_noclass_control_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    for r in run_rows:
        summary["raw_outputs"].append(r["checkpoint"])
    summary["raw_outputs"].append(str(summary_path.relative_to(cfg.ROOT)))
    append_report(summary)
    print(json.dumps({"status": summary["status"], "out_dir": str(OUT_DIR.relative_to(cfg.ROOT)),
                      "n_fits": len(run_rows), "unimol_cache_status": unimol_cache_status[:200]}, indent=2))


if __name__ == "__main__":
    main()
