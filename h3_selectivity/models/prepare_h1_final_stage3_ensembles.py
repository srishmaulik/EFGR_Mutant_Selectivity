"""Stage 3: trains the 20 fixed final models (10 Morgan M06 and 10 Uni-Mol U10) and saves best-validation checkpoints."""
import ast
import csv
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as cfg, features, features_unimol, groupings, nn_data_h1, train
from . import tune_h1_v2 as v2


PYTHON = Path(sys.executable)  # the interpreter you launched this script with (was a hard-coded personal path)
SEARCH_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_search_v2.csv"
SAFE_CACHE = cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls_safe.npz"
OUT_DIR = cfg.ROOT / "h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles"
REPORT_PATH = cfg.ROOT / "h1_cv_and_test.md"
CONFIG_IDS = ["U10", "M06"]
SEEDS = list(range(10, 20))


def require_python():
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"wrong interpreter: {sys.executable}; expected {PYTHON}")


def load_configs():
    with open(SEARCH_CSV, newline="") as f:
        rows = {r["run_id"]: r for r in csv.DictReader(f)}
    missing = [rid for rid in CONFIG_IDS if rid not in rows]
    if missing:
        raise AssertionError(f"missing rows in {SEARCH_CSV}: {missing}")
    configs = {}
    for rid in CONFIG_IDS:
        c = v2.row_to_config(rows[rid])
        if list(c["widths"]) != ast.literal_eval(rows[rid]["widths"]):
            raise AssertionError(f"width parse mismatch for {rid}")
        configs[rid] = c
    return configs, rows


def fit_phys_scaler(feats, train_ik14, clip):
    rows = [feats.index[k] for k in sorted(set(train_ik14))]
    x = feats.phys_raw[rows]
    std = x.std(axis=0)
    return {"cols": cfg.PHYSCHEM_COLS, "mean": x.mean(axis=0), "std": np.where(std > 0, std, 1.0),
            "clip": float(clip), "n_train_compounds": len(rows)}


def materialize_features_with_preprocessing(base, c):
    feats = base["feats"]
    phys_scaler = fit_phys_scaler(feats, base["train_df"]["ik14"], c["physchem_clip"])
    morgan_bits = torch.tensor(feats.bits, dtype=torch.float32)
    phys = torch.tensor(features.apply_scaler(feats.phys_raw, phys_scaler), dtype=torch.float32)
    unimol_scaler = None
    if c["embedding_scaling"] == "zscore":
        unimol_scaler = features_unimol.fit_scaler(feats, base["raw_unimol"], base["train_df"]["ik14"])
        unimol_arr = features_unimol.apply_scaler(base["raw_unimol"], unimol_scaler)
    else:
        unimol_arr = v2.apply_embedding_scaling(base["raw_unimol"], feats, base["train_df"]["ik14"], c["embedding_scaling"])
    unimol = torch.tensor(unimol_arr, dtype=torch.float32)
    assert torch.isfinite(morgan_bits).all() and torch.isfinite(phys).all() and torch.isfinite(unimol).all()
    return {"morgan": morgan_bits, "unimol": unimol}, phys, phys_scaler, unimol_scaler


def maps_and_tensors_with_maps(base, c):
    train_df, val_df, feats = base["train_df"], base["val_df"], base["feats"]
    map_df = pd.concat([train_df, val_df], ignore_index=True)
    group_map, n_gates = groupings.make_grouping("class", map_df, seed=0, col="genotype_label")
    geno_map, n_geno = groupings.make_grouping("singleton", map_df, col="genotype_label")
    token_map = groupings.token_map(map_df, col="genotype_label")
    paper_map = nn_data_h1.build_paper_map(train_df) if c["paper_offset"] else {}
    tensors = {
        "train": nn_data_h1.split_tensors_h1(train_df, feats, group_map, geno_map, token_map, paper_map),
        "val": nn_data_h1.split_tensors_h1(val_df, feats, group_map, geno_map, token_map, paper_map),
    }
    if not c["paper_offset"]:
        tensors["train"]["paper"] = torch.zeros(len(train_df), dtype=torch.long)
        tensors["val"]["paper"] = torch.zeros(len(val_df), dtype=torch.long)
    assert tensors["val"]["paper"].eq(0).all()
    maps = {"group_map": group_map, "geno_map": geno_map, "token_map": token_map, "paper_map": paper_map,
            "n_gates": n_gates, "n_geno": n_geno, "n_papers": len(paper_map)}
    return maps, tensors


def predict_model(model, tensors, c, y_mean, y_std):
    model.eval()
    with torch.no_grad():
        pred = model(tensors)
    arr = pred.detach().numpy()
    if c["target_standardize"]:
        arr = arr * y_std + y_mean
    return arr


def metric_block(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - y
    pearson = np.nan if np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])
    return {"mae": float(np.abs(err).mean()), "mse": float(np.mean(err * err)), "pearson": pearson}


def scaler_to_jsonable(scaler):
    if scaler is None:
        return None
    out = {}
    for k, v in scaler.items():
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


def fit_save_verify(base, config_name, config, seed):
    c = deepcopy(config)
    c["seed"] = int(seed)
    bits, phys, phys_scaler, unimol_scaler = materialize_features_with_preprocessing(base, c)
    maps, tensors = maps_and_tensors_with_maps(base, c)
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
    bad = 0
    rows = []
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
            assert torch.isfinite(loss), "non-finite loss"
            opt.zero_grad()
            loss.backward()
            if c["grad_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
        val_pred = predict_model(model, tensors["val"], c, y_mean_orig, y_std)
        val_m = metric_block(tensors["val"]["y"].numpy(), val_pred)
        if sched is not None:
            sched.step(val_m["mae"] if c["scheduler"] == "plateau" else None)
        rows.append({"epoch": int(epoch), "val_mae": val_m["mae"], "val_mse": val_m["mse"], "val_pearson": val_m["pearson"]})
        if val_m["mae"] < best["mae"] - 1e-4:
            best = {"mae": val_m["mae"], "mse": val_m["mse"],
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}, "epoch": int(epoch)}
            bad = 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    early_stop_epoch = int(rows[-1]["epoch"])
    model.load_state_dict(best["state"])
    model.eval()
    train_pred = predict_model(model, tensors["train"], c, y_mean_orig, y_std)
    val_pred = predict_model(model, tensors["val"], c, y_mean_orig, y_std)
    val_metrics = metric_block(tensors["val"]["y"].numpy(), val_pred)
    train_metrics = metric_block(tensors["train"]["y"].numpy(), train_pred)

    config_dir = OUT_DIR / config_name
    config_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = config_dir / f"{config_name}_seed{seed}_best.pt"
    pred_path = config_dir / f"{config_name}_seed{seed}_val_predictions.npy"
    log_path = config_dir / f"{config_name}_seed{seed}_epoch_log.csv"
    checkpoint = {
        "state_dict": model.state_dict(),
        "config_name": config_name,
        "config": c,
        "seed": int(seed),
        "best_epoch": int(best["epoch"]),
        "early_stop_epoch": early_stop_epoch,
        "best_val_mae": float(val_metrics["mae"]),
        "best_val_mse": float(val_metrics["mse"]),
        "best_val_pearson": float(val_metrics["pearson"]),
        "train_metrics": train_metrics,
        "y_mean_orig": y_mean_orig,
        "y_std": y_std,
        "phys_scaler": phys_scaler,
        "unimol_scaler": unimol_scaler,
        "maps": maps,
        "feats_ids": list(base["feats"].ids),
        "safe_cache": str(SAFE_CACHE.relative_to(cfg.ROOT)),
        "note": "State dict saved after restoring best-validation weights, not final epoch.",
    }
    torch.save(checkpoint, ckpt_path)
    np.save(pred_path, val_pred.astype(np.float32))
    pd.DataFrame(rows).to_csv(log_path, index=False)

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    reload_model = v2.build_model(bits, phys, loaded["config"], maps["n_gates"], maps["n_geno"], maps["n_papers"], y_mean_model)
    reload_model.load_state_dict(loaded["state_dict"])
    reload_pred = predict_model(reload_model, tensors["val"], loaded["config"], loaded["y_mean_orig"], loaded["y_std"])
    max_abs = float(np.max(np.abs(reload_pred - val_pred)))
    reload_allclose = bool(np.allclose(reload_pred, val_pred))
    if not reload_allclose:
        raise RuntimeError(f"reload prediction mismatch {config_name} seed={seed} max_abs={max_abs}")

    meta = {k: v for k, v in checkpoint.items() if k not in {"state_dict", "phys_scaler", "unimol_scaler", "maps"}}
    meta.update({
        "checkpoint_path": str(ckpt_path.relative_to(cfg.ROOT)),
        "val_predictions_path": str(pred_path.relative_to(cfg.ROOT)),
        "epoch_log_path": str(log_path.relative_to(cfg.ROOT)),
        "phys_scaler": scaler_to_jsonable(phys_scaler),
        "unimol_scaler": scaler_to_jsonable(unimol_scaler),
        "maps": maps,
        "reload_max_abs_diff": max_abs,
        "reload_allclose": reload_allclose,
        "seconds": float(time.time() - start),
    })
    meta_path = config_dir / f"{config_name}_seed{seed}_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    meta["metadata_path"] = str(meta_path.relative_to(cfg.ROOT))
    return meta


def append_report(rows):
    lines = [
        "",
        "### Final Test Preparation - Stage 3 Fixed Ensemble Checkpoints",
        "",
        "- Status: complete; stopped before Stage 4 as requested.",
        "- Procedure: reconstructed U10 and M06 from `h1_search_v2.csv` using the original train/validation early-stopping loop from `tune_h1_v2.py`/`tune_h1_ens.py`.",
        "- Seeds: 10-19 for each config; 20 model fits total.",
        "- Test rows were not used for fitting scalers, maps, or models, and no test scoring was run.",
        "- Each checkpoint stores restored best-validation weights, full config, fitted preprocessing, category maps, and reload-verification metadata.",
        "",
        "| config | seed | best_epoch | early_stop_epoch | val_mae | val_mse | reload_max_abs_diff | checkpoint |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append("| {config_name} | {seed} | {best_epoch} | {early_stop_epoch} | {best_val_mae:.6f} | {best_val_mse:.6f} | {reload_max_abs_diff:.6g} | `{checkpoint_path}` |".format(**row))
    with open(REPORT_PATH, "a") as f:
        f.write("\n".join(lines) + "\n")


def main():
    require_python()
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if v2.UNIMOL_NPZ != SAFE_CACHE:
        raise AssertionError((v2.UNIMOL_NPZ, SAFE_CACHE))
    configs, rows_by_id = load_configs()
    base = v2.prepare_base()
    assert not base["train_df"]["split"].eq("test").any()
    assert not base["val_df"]["split"].eq("test").any()
    run_rows = []
    for config_name in CONFIG_IDS:
        for seed in SEEDS:
            row = fit_save_verify(base, config_name, configs[config_name], seed)
            run_rows.append(row)
            print(f"STAGE3 {config_name} seed={seed} best_epoch={row['best_epoch']} val_mae={row['best_val_mae']:.6f} seconds={row['seconds']:.1f}", flush=True)
    summary = {
        "status": "complete",
        "configs": CONFIG_IDS,
        "seeds": SEEDS,
        "n_fits": len(run_rows),
        "rows": run_rows,
    }
    (OUT_DIR / "stage3_fixed_ensemble_checkpoints.json").write_text(json.dumps(summary, indent=2))
    append_report(run_rows)
    print(json.dumps({"status": "complete", "n_fits": len(run_rows), "out_dir": str(OUT_DIR.relative_to(cfg.ROOT))}, indent=2), flush=True)


if __name__ == "__main__":
    main()
