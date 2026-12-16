"""Reference grouping experiments: builds the Robichaux, exon and random group maps and trains each arm."""
import ast
import csv
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as cfg, groupings, metrics, nn_data_h1, train
from . import tune_h1_ens as ens
from . import tune_h1_v2 as v2


PYTHON = Path(sys.executable)  # the interpreter you launched this script with (was a hard-coded personal path)
OUT_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_ensemble.csv"
SEARCH_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_search_v2.csv"
TRAIN_SEEDS = [10, 11, 12, 13, 14]
RANDOM_MAP_SEEDS = [0, 1, 2]


def require_python():
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"wrong interpreter: {sys.executable}; expected {PYTHON}")


def load_config(run_id):
    with open(SEARCH_CSV, newline="") as f:
        rows = {r["run_id"]: r for r in csv.DictReader(f)}
    if run_id not in rows:
        raise AssertionError(f"missing {run_id} in {SEARCH_CSV}")
    return ens.config_from_row(rows[run_id])


def append_rows(rows):
    exists = OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ens.CSV_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
        f.flush(); os.fsync(f.fileno())


def arm_maps_and_tensors(base, arm, map_seed, use_delta):
    train_df = base["train_df"]
    val_df = base["val_df"]
    feats = base["feats"]
    map_df = pd.concat([train_df, val_df], ignore_index=True)
    if arm in {"class", "class_delta"}:
        group_map, n_gates = groupings.make_grouping("class", map_df, seed=0, col="genotype_label")
    elif arm == "random":
        group_map, n_gates = groupings.make_grouping("random", map_df, seed=map_seed, col="genotype_label")
    else:
        raise ValueError(arm)
    assert group_map.get("WT") == max(group_map.values()), "WT must keep its own group"
    geno_map, n_geno_full = groupings.make_grouping("singleton", map_df, col="genotype_label")
    token_map = groupings.token_map(map_df, col="genotype_label")
    paper_map = {}
    tensors = {
        "train": nn_data_h1.split_tensors_h1(train_df, feats, group_map, geno_map, token_map, paper_map),
        "val": nn_data_h1.split_tensors_h1(val_df, feats, group_map, geno_map, token_map, paper_map),
    }
    tensors["train"]["paper"] = torch.zeros(len(train_df), dtype=torch.long)
    tensors["val"]["paper"] = torch.zeros(len(val_df), dtype=torch.long)
    assert tensors["val"]["paper"].eq(0).all()
    return n_gates, (n_geno_full if use_delta else 0), 0, tensors


def fit_seed_arm(base, config, arm, train_seed, map_seed=None):
    c = deepcopy(config)
    c["seed"] = train_seed
    use_delta = arm == "class_delta"
    bits, phys = v2.materialize_features(base, c)
    n_gates, n_geno, n_papers, tensors = arm_maps_and_tensors(base, arm, map_seed or 0, use_delta)
    y_train = tensors["train"]["y"]
    y_mean_orig = float(y_train.mean())
    y_std = float(y_train.std(unbiased=False)) if c["target_standardize"] else 1.0
    y_mean_model = 0.0 if c["target_standardize"] else y_mean_orig
    train.set_seed(train_seed)
    model = v2.build_model(bits, phys, c, n_gates, n_geno, n_papers, y_mean_model)
    opt = v2.optimizer_for(model, c)
    sched = v2.scheduler_for(opt, c)
    g = torch.Generator().manual_seed(train_seed)
    tr = tensors["train"]
    best = {"mae": float("inf"), "state": None}
    bad = 0
    start = time.time()
    for epoch in range(c["max_epochs"]):
        model.train()
        perm = torch.randperm(len(tr["y"]), generator=g)
        for i in range(0, len(perm), c["batch"]):
            b = {k: v[perm[i:i + c["batch"]]] for k, v in tr.items()}
            raw = model(b)
            loss = v2.loss_value(raw, b["y"], c, y_mean_orig, y_std)
            if c["lam"] > 0 and hasattr(model, "penalty"):
                loss = loss + c["lam"] * model.penalty()
            assert torch.isfinite(loss), "non-finite loss"
            opt.zero_grad(); loss.backward(); opt.step()
        val_pred = ens.predict_model(model, tensors["val"], c, y_mean_orig, y_std)
        val_mae = ens.metric_block(tensors["val"]["y"].numpy(), val_pred)["mae"]
        if sched is not None:
            sched.step(val_mae if c["scheduler"] == "plateau" else None)
        if val_mae < best["mae"] - 1e-4:
            best = {"mae": val_mae, "state": ens.deepcopy_state(model)}
            bad = 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best["state"]); model.eval()
    val_pred = ens.predict_model(model, tensors["val"], c, y_mean_orig, y_std)
    assert np.isfinite(val_pred).all(), "non-finite prediction"
    return {"val_pred": val_pred, "val_y": tensors["val"]["y"].numpy(), "wall_seconds": time.time() - start}


def arm_metrics_row(base, config_name, arm_name, val_pred, note):
    row = ens.blank_row("ARM", config_name, note=note)
    row["k"] = 5
    row["n_val"] = len(base["val_df"])
    ens.add_metrics(row, ens.eval_prediction(base, val_pred))
    pairs, mut_idx, wt_idx = ens.fixed_delta_indices(base)
    dm = ens.delta_metrics(pairs, val_pred[mut_idx], val_pred[wt_idx])
    dm_meas = ens.delta_metrics(pairs, val_pred[mut_idx], val_pred[wt_idx], measured_wt_variant=True)
    row.update(dm)
    row["delta_mae_measured_wt"] = dm_meas["delta_mae"]
    row["n_papers"] = pairs["document_key"].nunique()
    return row


def train_arm_ensemble(base, config, encoder_label, arm, map_seed=None):
    preds = []
    for seed in TRAIN_SEEDS:
        t0 = time.time()
        result = fit_seed_arm(base, config, arm, seed, map_seed)
        preds.append(result["val_pred"])
        suffix = f" map{map_seed}" if map_seed is not None else ""
        print(f"TRAIN {encoder_label} {arm}{suffix} seed={seed} seconds={time.time()-t0:.1f}", flush=True)
    return np.mean(np.stack(preds, axis=0), axis=0)


def bootstrap_val_row(base, encoder, first_name, second_name, first_pred, second_pred):
    row = ens.bootstrap_diff_val(base, first_name, second_name, first_pred, second_pred)
    row["kind"] = "BOOT_ARM"
    row["config_a"] = f"{encoder}_{first_name}"
    row["config_b"] = f"{encoder}_{second_name}"
    row["note"] = "pooled val MAE paired paper bootstrap"
    return row


def bootstrap_delta_row(base, encoder, first_name, second_name, first_pred, second_pred):
    pairs, mut_idx, wt_idx = ens.fixed_delta_indices(base)
    first_delta = first_pred[mut_idx] - first_pred[wt_idx]
    second_delta = second_pred[mut_idx] - second_pred[wt_idx]
    row = ens.bootstrap_delta_fixed(pairs, first_name, second_name, first_delta, second_delta)
    row["kind"] = "BOOT_ARM"
    row["config_a"] = f"{encoder}_{first_name}"
    row["config_b"] = f"{encoder}_{second_name}"
    row["note"] = "delta MAE paired paper bootstrap"
    return row


def main():
    require_python()
    torch.set_num_threads(4)
    m_cfg = load_config("M01")
    u_cfg = load_config("U01")
    base = v2.prepare_base()
    assert not base["train_df"]["split"].eq("test").any()
    assert not base["val_df"]["split"].eq("test").any()
    print("ESTIMATED_RUNTIME_SECONDS 1600", flush=True)
    check = fit_seed_arm(base, m_cfg, "class_delta", 0)
    check_mae = ens.metric_block(check["val_y"], check["val_pred"])["mae"]
    print(f"CHECK M01 class_delta seed0 val_mae={check_mae:.10f}", flush=True)
    if abs(check_mae - 0.8405902457094478) > 1e-6:
        raise AssertionError(f"Morgan class_delta parity failed: {check_mae}")
    rows = []
    boot_rows = []
    for encoder, cfg_run in [("unimol", u_cfg), ("morgan", m_cfg)]:
        preds = {}
        preds["class_delta"] = train_arm_ensemble(base, cfg_run, encoder, "class_delta")
        rows.append(arm_metrics_row(base, f"{encoder}_class_delta", "class_delta", preds["class_delta"], "class_delta arm; class gates + genotype delta"))
        preds["class"] = train_arm_ensemble(base, cfg_run, encoder, "class")
        rows.append(arm_metrics_row(base, f"{encoder}_class", "class", preds["class"], "class gates; delta off"))
        random_map_preds = []
        for map_seed in RANDOM_MAP_SEEDS:
            key = f"random_map{map_seed}"
            preds[key] = train_arm_ensemble(base, cfg_run, encoder, "random", map_seed)
            random_map_preds.append(preds[key])
            rows.append(arm_metrics_row(base, f"{encoder}_{key}", key, preds[key], f"random gates class sizes preserved; map_seed={map_seed}; delta off"))
        preds["random_mean"] = np.mean(np.stack(random_map_preds, axis=0), axis=0)
        rows.append(arm_metrics_row(base, f"{encoder}_random_mean", "random_mean", preds["random_mean"], "mean over random map0,map1,map2 rows"))
        for first, second in [("class", "class_delta"), ("random_map0", "class"), ("random_map1", "class"), ("random_map2", "class"), ("random_mean", "class")]:
            boot_rows.append(bootstrap_val_row(base, encoder, first, second, preds[first], preds[second]))
            boot_rows.append(bootstrap_delta_row(base, encoder, first, second, preds[first], preds[second]))
    append_rows(rows + boot_rows)
    print("ARMS_TABLE", flush=True)
    print("config_a\tmae\tmse\tpearson\tdelta_mae\tdelta_pearson\tdelta_mae_measured_wt", flush=True)
    for row in rows:
        print("\t".join(str(row.get(c, "")) for c in ["config_a", "mae", "mse", "pearson", "delta_mae", "delta_pearson", "delta_mae_measured_wt"]), flush=True)
    print("BOOT_ARM", flush=True)
    print("config_a\tconfig_b\tboot_diff\tboot_lo\tboot_hi\tn_papers\tnote", flush=True)
    for row in boot_rows:
        print("\t".join(str(row.get(c, "")) for c in ["config_a", "config_b", "boot_diff", "boot_lo", "boot_hi", "n_papers", "note"]), flush=True)


if __name__ == "__main__":
    main()
