"""Second round of grouping experiments, built on tune_h1_arms and tune_h1_ens."""
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import config as cfg, groupings, metrics, train
from . import tune_h1_arms as arms
from . import tune_h1_ens as ens
from . import tune_h1_v2 as v2


PYTHON = Path(sys.executable)  # the interpreter you launched this script with (was a hard-coded personal path)
OUT_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_ensemble.csv"
TRAIN_SEEDS = [10, 11, 12, 13, 14]


def require_python():
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"wrong interpreter: {sys.executable}; expected {PYTHON}")


def append_rows(rows):
    with open(OUT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ens.CSV_COLUMNS)
        writer.writerows(rows)
        f.flush(); os.fsync(f.fileno())


def arm_maps_and_tensors2(base, arm):
    train_df = base["train_df"]
    val_df = base["val_df"]
    feats = base["feats"]
    import pandas as pd
    map_df = pd.concat([train_df, val_df], ignore_index=True)
    if arm == "class":
        group_map, n_gates = groupings.make_grouping("class", map_df, seed=0, col="genotype_label")
    elif arm == "exon":
        group_map, n_gates = groupings.make_grouping("exon", map_df, seed=0, col="genotype_label")
        if "WT" in group_map:
            wt_group = max(v for g, v in group_map.items() if g != "WT") + 1
            group_map = dict(group_map)
            group_map["WT"] = wt_group
            n_gates = max(group_map.values()) + 1
    elif arm == "singleton":
        group_map, n_gates = groupings.make_grouping("singleton", map_df, seed=0, col="genotype_label")
    else:
        raise ValueError(arm)
    assert group_map.get("WT") is not None
    assert group_map["WT"] == max(group_map.values()), "WT must keep its own group"
    geno_map, _ = groupings.make_grouping("singleton", map_df, col="genotype_label")
    token_map = groupings.token_map(map_df, col="genotype_label")
    from . import nn_data_h1
    tensors = {
        "train": nn_data_h1.split_tensors_h1(train_df, feats, group_map, geno_map, token_map, {}),
        "val": nn_data_h1.split_tensors_h1(val_df, feats, group_map, geno_map, token_map, {}),
    }
    tensors["train"]["paper"] = torch.zeros(len(train_df), dtype=torch.long)
    tensors["val"]["paper"] = torch.zeros(len(val_df), dtype=torch.long)
    assert tensors["val"]["paper"].eq(0).all()
    return n_gates, 0, 0, tensors, len(set(group_map.values()))


def fit_seed_arm2(base, config, arm, seed):
    c = dict(config)
    c["seed"] = seed
    bits, phys = v2.materialize_features(base, c)
    n_gates, n_geno, n_papers, tensors, n_groups = arm_maps_and_tensors2(base, arm)
    y_train = tensors["train"]["y"]
    y_mean_orig = float(y_train.mean())
    y_std = float(y_train.std(unbiased=False)) if c["target_standardize"] else 1.0
    y_mean_model = 0.0 if c["target_standardize"] else y_mean_orig
    train.set_seed(seed)
    model = v2.build_model(bits, phys, c, n_gates, n_geno, n_papers, y_mean_model)
    opt = v2.optimizer_for(model, c)
    sched = v2.scheduler_for(opt, c)
    g = torch.Generator().manual_seed(seed)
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
    assert np.isfinite(val_pred).all()
    return {"val_pred": val_pred, "wall_seconds": time.time() - start, "n_groups": n_groups}


def train_arm(base, config, encoder, arm):
    preds = []
    n_groups = None
    for seed in TRAIN_SEEDS:
        t0 = time.time()
        result = fit_seed_arm2(base, config, arm, seed)
        preds.append(result["val_pred"])
        n_groups = result["n_groups"]
        print(f"TRAIN {encoder} {arm} seed={seed} seconds={time.time()-t0:.1f}", flush=True)
    return np.mean(np.stack(preds, axis=0), axis=0), n_groups


def existing_arm_mae(config_a):
    with open(OUT_CSV, newline="") as f:
        vals = [r for r in csv.DictReader(f) if r["kind"] == "ARM" and r["config_a"] == config_a]
    if not vals:
        raise AssertionError(f"missing existing ARM row {config_a}")
    return float(vals[-1]["mae"])


def main():
    require_python()
    torch.set_num_threads(4)
    m_cfg = arms.load_config("M01")
    u_cfg = arms.load_config("U01")
    base = v2.prepare_base()
    assert not base["train_df"]["split"].eq("test").any()
    assert not base["val_df"]["split"].eq("test").any()
    print("ESTIMATED_RUNTIME_SECONDS 900", flush=True)
    all_rows = []
    boot_rows = []
    for encoder, cfg_run in [("unimol", u_cfg), ("morgan", m_cfg)]:
        preds = {}
        groups = {}
        for arm in ["class", "exon", "singleton"]:
            preds[arm], groups[arm] = train_arm(base, cfg_run, encoder, arm)
            row = arms.arm_metrics_row(base, f"{encoder}_{arm}", arm, preds[arm], f"{arm} arm; n_groups={groups[arm]}; delta off")
            all_rows.append(row)
        got = ens.eval_prediction(base, preds["class"])["mae"]
        exp = existing_arm_mae(f"{encoder}_class")
        if abs(got - exp) > 1e-6:
            raise AssertionError(f"{encoder} class ensemble MAE mismatch: got {got}, stored {exp}")
        for first, second in [("exon", "class"), ("singleton", "class")]:
            boot_rows.append(arms.bootstrap_val_row(base, encoder, first, second, preds[first], preds[second]))
            boot_rows.append(arms.bootstrap_delta_row(base, encoder, first, second, preds[first], preds[second]))
    append_rows(all_rows + boot_rows)
    print("ARMS2_TABLE", flush=True)
    print("config_a\tmae\tmse\tpearson\tdelta_mae\tdelta_pearson\tdelta_mae_measured_wt\tnote", flush=True)
    for row in all_rows:
        print("\t".join(str(row.get(c, "")) for c in ["config_a", "mae", "mse", "pearson", "delta_mae", "delta_pearson", "delta_mae_measured_wt", "note"]), flush=True)
    print("BOOT_ARM", flush=True)
    print("config_a\tconfig_b\tboot_diff\tboot_lo\tboot_hi\tn_papers\tnote", flush=True)
    for row in boot_rows:
        print("\t".join(str(row.get(c, "")) for c in ["config_a", "config_b", "boot_diff", "boot_lo", "boot_hi", "n_papers", "note"]), flush=True)


if __name__ == "__main__":
    main()
