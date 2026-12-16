"""Seed-ensemble helpers and evaluation for the selected H1 recipes."""
import argparse
import ast
import csv
import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from . import config as cfg, metrics, train
from . import tune_h1_v2 as v2


PYTHON = Path(sys.executable)  # the interpreter you launched this script with (was a hard-coded personal path)
SEARCH_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_search_v2.csv"
OUT_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_ensemble.csv"
CONFIG_IDS = ["U01", "U10", "M01", "M06"]
SEEDS = list(range(10, 20))
CSV_COLUMNS = [
    "kind", "config_a", "config_b", "k", "w_morgan", "n_val", "mae", "mse", "rmse",
    "pearson", "spearman", "bias", "pred_sd_ratio", "calib_slope", "mae_classical_like",
    "mae_3S", "mae_3R", "mae_PACC", "mae_WT", "unseen_compound_mae", "shrink_s_mean",
    "shrink_cf_mae", "shrink_cf_mse", "n_pairs", "delta_mae", "delta_mse", "delta_pearson",
    "delta_bias", "delta_mae_classical_like", "delta_mae_3S", "delta_mae_3R",
    "delta_mae_measured_wt", "boot_diff", "boot_lo", "boot_hi", "n_papers", "note",
]


def require_python():
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"wrong interpreter: {sys.executable}; expected {PYTHON}")


def load_search_rows():
    with open(SEARCH_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {r["run_id"]: r for r in rows}
    missing = [rid for rid in CONFIG_IDS if rid not in out]
    if missing:
        raise AssertionError(f"missing h1_search_v2 rows: {missing}")
    return out


def config_from_row(row):
    cfg_row = v2.row_to_config(row)
    for key, val in cfg_row.items():
        if key == "widths":
            assert list(val) == ast.literal_eval(row[key]), (key, val, row[key])
        elif isinstance(val, bool):
            assert str(val) == row[key], (key, val, row[key])
        elif val is None:
            assert row[key] == "", (key, val, row[key])
        elif isinstance(val, float):
            assert float(row[key]) == val, (key, val, row[key])
        elif isinstance(val, int):
            assert int(float(row[key])) == val, (key, val, row[key])
        else:
            assert str(val) == row[key], (key, val, row[key])
    return cfg_row


def predict_model(model, tensors, c, y_mean, y_std):
    model.eval()
    with torch.no_grad():
        pred = model(tensors)
    assert torch.isfinite(pred).all(), "non-finite prediction"
    arr = pred.detach().numpy()
    if c["target_standardize"]:
        arr = arr * y_std + y_mean
    return arr


def fit_seed_ens(base, config, seed):
    c = deepcopy(config)
    c["seed"] = seed
    bits, phys = v2.materialize_features(base, c)
    n_gates, n_geno, n_papers, tensors = v2.maps_and_tensors(base, c)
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
    best = {"mae": float("inf"), "state": None, "epoch": -1}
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
            opt.zero_grad(); loss.backward()
            if c["grad_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
        val_pred = predict_model(model, tensors["val"], c, y_mean_orig, y_std)
        val_m = metric_block(tensors["val"]["y"].numpy(), val_pred)
        if sched is not None:
            sched.step(val_m["mae"] if c["scheduler"] == "plateau" else None)
        if val_m["mae"] < best["mae"] - 1e-4:
            best = {"mae": val_m["mae"], "state": deepcopy_state(model), "epoch": epoch}
            bad = 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best["state"]); model.eval()
    train_pred = predict_model(model, tensors["train"], c, y_mean_orig, y_std)
    val_pred = predict_model(model, tensors["val"], c, y_mean_orig, y_std)
    assert np.isfinite(train_pred).all() and np.isfinite(val_pred).all()
    return {"seed": seed, "train_pred": train_pred, "val_pred": val_pred,
            "train_y": tensors["train"]["y"].numpy(), "val_y": tensors["val"]["y"].numpy(),
            "wall_seconds": time.time() - start, "best_epoch": best["epoch"]}


def deepcopy_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def metric_block(y, pred):
    y = np.asarray(y, dtype=float); pred = np.asarray(pred, dtype=float)
    err = pred - y
    pear = np.nan if np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])
    spear = np.nan if np.ptp(y) == 0 or np.ptp(pred) == 0 else float(spearmanr(y, pred)[0])
    pred_sd_ratio = float(np.std(pred) / np.std(y)) if np.std(y) > 0 else float("nan")
    var = float(np.var(pred))
    slope = float(np.cov(pred, y, ddof=0)[0, 1] / var) if var > 0 else float("nan")
    return {"mae": float(np.abs(err).mean()), "mse": float(np.mean(err * err)),
            "rmse": float(np.sqrt(np.mean(err * err))), "pearson": pear,
            "spearman": spear, "bias": float(err.mean()), "pred_sd_ratio": pred_sd_ratio,
            "calib_slope": slope}


def eval_prediction(base, pred):
    val_df = base["val_df"]
    y = val_df["pIC50"].to_numpy(dtype=float)
    out = metric_block(y, pred)
    for cls, short in v2.CLASS_TO_COL.items():
        mask = val_df["class"].eq(cls).to_numpy()
        out[f"mae_{short}"] = metric_block(y[mask], pred[mask])["mae"] if mask.any() else ""
    unseen = val_df["unseen_compound"].to_numpy(dtype=bool)
    out["unseen_compound_mae"] = metric_block(y[unseen], pred[unseen])["mae"]
    return out


def blank_row(kind, config_a="", config_b="", note=""):
    row = {c: "" for c in CSV_COLUMNS}
    row.update({"kind": kind, "config_a": config_a, "config_b": config_b, "note": note})
    return row


def add_metrics(row, m):
    mapping = {"mae": "mae", "mse": "mse", "rmse": "rmse", "pearson": "pearson",
               "spearman": "spearman", "bias": "bias", "pred_sd_ratio": "pred_sd_ratio",
               "calib_slope": "calib_slope", "unseen_compound_mae": "unseen_compound_mae"}
    for src, dst in mapping.items():
        row[dst] = m.get(src, "")
    for short in ["classical_like", "3S", "3R", "PACC", "WT"]:
        row[f"mae_{short}"] = m.get(f"mae_{short}", "")
    row["n_val"] = len(m.get("pred", [])) if "pred" in m else ""
    return row


def write_stage(rows):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader(); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())


def subset_metrics(base, preds, k, rng):
    n = len(preds)
    if k == 1:
        mets = [eval_prediction(base, p) for p in preds]
        return average_metric_dict(mets)
    if k == 10:
        return eval_prediction(base, np.mean(np.stack(preds), axis=0))
    mets = []
    for _ in range(20):
        idx = rng.choice(n, size=k, replace=False)
        mets.append(eval_prediction(base, np.mean(np.stack([preds[i] for i in idx]), axis=0)))
    return average_metric_dict(mets)


def average_metric_dict(mets):
    keys = mets[0].keys()
    out = {}
    for k in keys:
        vals = [m[k] for m in mets if m[k] != ""]
        out[k] = float(np.mean(vals)) if vals else ""
    return out


def train_all(base, configs):
    estimate = 20 * 22 + 20 * 42
    print(f"ESTIMATED_RUNTIME_SECONDS {estimate}", flush=True)
    trained = {}
    start_all = time.time()
    for name, cfg_run in configs.items():
        trained[name] = []
        for seed in SEEDS:
            t0 = time.time()
            trained[name].append(fit_seed_ens(base, cfg_run, seed))
            dt = time.time() - t0
            print(f"TRAIN {name} seed={seed} seconds={dt:.1f}", flush=True)
    actual = time.time() - start_all
    if actual > 2 * estimate:
        raise RuntimeError(f"runtime {actual:.1f}s exceeds 2x estimate {2 * estimate:.1f}s")
    return trained


def rows_e1(base, trained):
    rows = []
    rng = np.random.default_rng(0)
    for name, seeds in trained.items():
        preds = [s["val_pred"] for s in seeds]
        for k in [1, 3, 5, 10]:
            m = subset_metrics(base, preds, k, rng)
            row = blank_row("ENS", name, note=f"ensemble curve k={k}")
            row["k"] = k; row["n_val"] = len(base["val_df"])
            add_metrics(row, m); rows.append(row)
    return rows


def rows_e2(base, trained, ensembles10):
    rows = []
    pairs = [("U01", "M01"), ("U10", "M06"), ("U01", "M06")]
    for u, m in pairs:
        for w in [0, 0.25, 0.5, 0.75, 1]:
            pred = (1 - w) * ensembles10[u] + w * ensembles10[m]
            met = eval_prediction(base, pred)
            row = blank_row("BLEND", u, m, note="primary" if w == 0.5 else "sensitivity")
            row["w_morgan"] = w; row["n_val"] = len(base["val_df"])
            add_metrics(row, met); rows.append(row)
    return rows


def train_baselines(base):
    tr = base["train_df"]; va = base["val_df"]
    train_mean = float(tr["pIC50"].mean())
    class_means = tr.groupby("class")["pIC50"].mean().to_dict()
    preds = {
        "train_mean": np.full(len(va), train_mean),
        "train_class_mean": va["class"].map(class_means).fillna(train_mean).to_numpy(dtype=float),
    }
    return preds, train_mean, class_means


def rows_e3(base):
    preds, train_mean, class_means = train_baselines(base)
    rows = []
    for name, pred in preds.items():
        row = blank_row("BASELINE", name, note="train fitted baseline")
        row["n_val"] = len(base["val_df"]); add_metrics(row, eval_prediction(base, pred)); rows.append(row)
    return rows, preds, train_mean, class_means


def shrink_cf(base, pred, train_mean):
    val = base["val_df"].reset_index(drop=True)
    y = val["pIC50"].to_numpy(dtype=float)
    docs = np.array(sorted(val["document_key"].astype(str).unique()))
    rng = np.random.default_rng(0)
    ss = np.arange(0.6, 1.0001, 0.05)
    maes = []; mses = []; chosen = []
    for _ in range(50):
        perm = rng.permutation(docs)
        a_docs = set(perm[:len(perm)//2])
        a = val["document_key"].astype(str).isin(a_docs).to_numpy()
        b = ~a
        losses = []
        for s in ss:
            pa = train_mean + s * (pred[a] - train_mean)
            losses.append(float(np.mean((pa - y[a]) ** 2)))
        s_best = float(ss[int(np.argmin(losses))])
        pb = train_mean + s_best * (pred[b] - train_mean)
        err = pb - y[b]
        maes.append(float(np.abs(err).mean())); mses.append(float(np.mean(err * err))); chosen.append(s_best)
    return float(np.mean(chosen)), float(np.mean(maes)), float(np.mean(mses))


def rows_e4(base, pred_map, train_mean):
    rows = []
    for name, pred in pred_map.items():
        s, mae, mse = shrink_cf(base, pred, train_mean)
        row = blank_row("SHRINK", name, note="cross-fitted paper split shrinkage")
        row.update({"shrink_s_mean": s, "shrink_cf_mae": mae, "shrink_cf_mse": mse, "n_val": len(base["val_df"])})
        rows.append(row)
    return rows


def delta_pairs(base):
    val = base["val_df"].reset_index(drop=True).copy()
    wt = val[val["class"].eq("WT")].copy()
    wt_mean = wt.groupby(["document_key", "ik14"])["pIC50"].mean().rename("wt_true")
    mut = val[~val["class"].eq("WT")].copy()
    pairs = mut.join(wt_mean, on=["document_key", "ik14"], how="inner")
    pairs["delta"] = pairs["pIC50"] - pairs["wt_true"]
    print(f"DELTA_PAIRS n_pairs={len(pairs)} n_papers={pairs['document_key'].nunique()}", flush=True)
    return pairs


def delta_metrics(pairs, pred_mut, pred_wt, measured_wt_variant=False):
    y = pairs["delta"].to_numpy(dtype=float)
    pred = pred_mut - (pairs["wt_true"].to_numpy(dtype=float) if measured_wt_variant else pred_wt)
    m = metric_block(y, pred)
    out = {"n_pairs": len(pairs), "delta_mae": m["mae"], "delta_mse": m["mse"], "delta_pearson": m["pearson"], "delta_bias": m["bias"]}
    for cls, short in [("Classical-Like", "classical_like"), ("T790M-like-3S", "3S"), ("T790M-like-3R", "3R")]:
        mask = pairs["class"].eq(cls).to_numpy()
        out[f"delta_mae_{short}"] = metric_block(y[mask], pred[mask])["mae"] if mask.any() else ""
    return out


def rows_e5(base, pred_map, baseline_preds, class_means):
    pairs = delta_pairs(base)
    val = base["val_df"].reset_index(drop=True)
    wt_lookup = val[val["class"].eq("WT")].groupby(["document_key", "ik14"]).groups
    mut_idx = pairs.index.to_numpy()
    wt_idx = []
    for _, row in pairs.iterrows():
        idxs = wt_lookup[(row["document_key"], row["ik14"])]
        wt_idx.append(idxs[0])
    rows = []
    sources = dict(pred_map)
    sources.update(baseline_preds)
    for name, pred in sources.items():
        mut_pred = pred[mut_idx]
        wt_pred = pred[np.array(wt_idx)]
        dm = delta_metrics(pairs, mut_pred, wt_pred)
        dm_meas = delta_metrics(pairs, mut_pred, wt_pred, measured_wt_variant=True)
        row = blank_row("DELTA", name, note="pred mutant minus predicted WT")
        row.update(dm); row["delta_mae_measured_wt"] = dm_meas["delta_mae"]; row["n_papers"] = pairs["document_key"].nunique(); rows.append(row)
    zero = np.zeros(len(pairs))
    y = pairs["delta"].to_numpy(dtype=float)
    m = metric_block(y, zero)
    row = blank_row("DELTA", "zero_delta", note="zero delta baseline")
    row.update({"n_pairs": len(pairs), "delta_mae": m["mae"], "delta_mse": m["mse"], "delta_pearson": m["pearson"], "delta_bias": m["bias"], "n_papers": pairs["document_key"].nunique()}); rows.append(row)
    train_class_delta = pairs["class"].map(class_means).to_numpy(dtype=float) - float(class_means.get("WT", base["train_df"]["pIC50"].mean()))
    m = metric_block(y, train_class_delta)
    row = blank_row("DELTA", "train_class_mean_delta", note="train class mean delta baseline")
    row.update({"n_pairs": len(pairs), "delta_mae": m["mae"], "delta_mse": m["mse"], "delta_pearson": m["pearson"], "delta_bias": m["bias"], "n_papers": pairs["document_key"].nunique()}); rows.append(row)
    return rows, pairs


def fixed_delta_indices(base):
    pairs = delta_pairs(base)
    val = base["val_df"].reset_index(drop=True)
    wt_groups = val[val["class"].eq("WT")].groupby(["document_key", "ik14"]).groups
    mut_idx = pairs.index.to_numpy(dtype=int)
    wt_idx = []
    for mi, (_, row) in zip(mut_idx, pairs.iterrows()):
        key = (row["document_key"], row["ik14"])
        if key not in wt_groups:
            raise AssertionError(f"missing WT row for {key}")
        wi = int(list(wt_groups[key])[0])
        mrow = val.iloc[mi]
        wrow = val.iloc[wi]
        assert mrow["document_key"] == wrow["document_key"] == row["document_key"]
        assert mrow["ik14"] == wrow["ik14"] == row["ik14"]
        assert wrow["class"] == "WT"
        assert mrow["class"] != "WT"
        wt_idx.append(wi)
    return pairs, mut_idx, np.array(wt_idx, dtype=int)


def rows_e5_fixed(base, pred_map, baseline_preds, class_means):
    pairs, mut_idx, wt_idx = fixed_delta_indices(base)
    rows = []
    sources = dict(pred_map)
    sources.update(baseline_preds)
    for name, pred in sources.items():
        mut_pred = pred[mut_idx]
        wt_pred = pred[wt_idx]
        dm = delta_metrics(pairs, mut_pred, wt_pred)
        dm_meas = delta_metrics(pairs, mut_pred, wt_pred, measured_wt_variant=True)
        row = blank_row("DELTA_FIXED", name, note="fixed WT index labels; pred mutant minus predicted WT")
        row.update(dm); row["delta_mae_measured_wt"] = dm_meas["delta_mae"]; row["n_papers"] = pairs["document_key"].nunique(); rows.append(row)
    y = pairs["delta"].to_numpy(dtype=float)
    zero = np.zeros(len(pairs))
    m = metric_block(y, zero)
    row = blank_row("DELTA_FIXED", "zero_delta", note="fixed zero delta baseline")
    row.update({"n_pairs": len(pairs), "delta_mae": m["mae"], "delta_mse": m["mse"], "delta_pearson": m["pearson"], "delta_bias": m["bias"], "n_papers": pairs["document_key"].nunique()}); rows.append(row)
    train_class_delta = pairs["class"].map(class_means).to_numpy(dtype=float) - float(class_means.get("WT", base["train_df"]["pIC50"].mean()))
    m = metric_block(y, train_class_delta)
    row = blank_row("DELTA_FIXED", "train_class_mean_delta", note="fixed train class mean delta baseline")
    row.update({"n_pairs": len(pairs), "delta_mae": m["mae"], "delta_mse": m["mse"], "delta_pearson": m["pearson"], "delta_bias": m["bias"], "n_papers": pairs["document_key"].nunique()}); rows.append(row)
    return rows, pairs, mut_idx, wt_idx


def bootstrap_diff_val(base, first_name, second_name, first_pred, second_pred):
    df = pd.DataFrame({"document_key": base["val_df"]["document_key"].to_numpy(), "delta": base["val_df"]["pIC50"].to_numpy(dtype=float), "a": first_pred, "b": second_pred})
    z = metrics.paired_mae_diff(pd.DataFrame({"document_key": df["document_key"], "delta": df["delta"], "a": df["a"], "b": df["a"]}), "a", "b", 2000, 0)
    assert z == (0.0, 0.0, 0.0), z
    diff, lo, hi = metrics.paired_mae_diff(df, "a", "b", 2000, 0)
    docs = df["document_key"].nunique()
    print(f"BOOT {first_name} vs {second_name} papers={docs} diff={diff} ci=[{lo},{hi}]", flush=True)
    row = blank_row("BOOT", first_name, second_name, note="paired paper bootstrap pooled val")
    row.update({"boot_diff": diff, "boot_lo": lo, "boot_hi": hi, "n_papers": docs})
    return row


def bootstrap_delta(pairs, first_name, second_name, first_pred, second_pred):
    df = pd.DataFrame({"document_key": pairs["document_key"].to_numpy(), "delta": pairs["delta"].to_numpy(dtype=float), "a": first_pred, "b": second_pred})
    diff, lo, hi = metrics.paired_mae_diff(df, "a", "b", 2000, 0)
    print(f"BOOT_DELTA {first_name} vs {second_name} papers={df['document_key'].nunique()} diff={diff} ci=[{lo},{hi}]", flush=True)
    row = blank_row("BOOT", first_name, second_name, note="paired paper bootstrap delta")
    row.update({"boot_diff": diff, "boot_lo": lo, "boot_hi": hi, "n_papers": df["document_key"].nunique()})
    return row


def append_rows(rows):
    exists = OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not exists:
            w.writeheader()
        w.writerows(rows)
        f.flush(); os.fsync(f.fileno())


def debug_m01_seed0(base, config):
    sr = fit_seed_ens(base, config, 0)
    val_mae = metric_block(sr["val_y"], sr["val_pred"])["mae"]
    print(f"DEBUG_M01_SEED0 val_mae={val_mae:.10f} expected=0.8405902457", flush=True)
    pairs, mut_idx, wt_idx = fixed_delta_indices(base)
    mut_pred = sr["val_pred"][mut_idx]
    wt_pred = sr["val_pred"][wt_idx]
    dm = delta_metrics(pairs, mut_pred, wt_pred)
    dm_meas = delta_metrics(pairs, mut_pred, wt_pred, measured_wt_variant=True)
    print(f"DEBUG_M01_SEED0_FIXED_DELTA mae={dm['delta_mae']:.6f} pearson={dm['delta_pearson']:.6f} bias={dm['delta_bias']:.6f} measured_wt_mae={dm_meas['delta_mae']:.6f}", flush=True)
    val = base["val_df"].reset_index(drop=True)
    print("DEBUG_8_PAIRS document_key\tik14\tgenotype\tmut_idx\twt_idx\tmut_y\twt_y\tmut_pred\twt_pred\ttrue_delta\tpred_delta", flush=True)
    for j in range(min(8, len(pairs))):
        mi = int(mut_idx[j]); wi = int(wt_idx[j]); prow = pairs.iloc[j]
        mrow = val.iloc[mi]; wrow = val.iloc[wi]
        assert mrow["document_key"] == wrow["document_key"] == prow["document_key"]
        assert mrow["ik14"] == wrow["ik14"] == prow["ik14"]
        assert wrow["class"] == "WT"
        print("\t".join(map(str, [prow["document_key"], prow["ik14"], prow["genotype_label"], mi, wi,
                                   float(mrow["pIC50"]), float(wrow["pIC50"]), float(sr["val_pred"][mi]),
                                   float(sr["val_pred"][wi]), float(prow["delta"]), float(sr["val_pred"][mi] - sr["val_pred"][wi])])), flush=True)
    return sr, dm


def run_delta_debug_fixed():
    require_python()
    torch.set_num_threads(4)
    rows_by_id = load_search_rows()
    configs = {rid: config_from_row(rows_by_id[rid]) for rid in CONFIG_IDS}
    base = v2.prepare_base()
    assert not base["train_df"]["split"].eq("test").any() and not base["val_df"]["split"].eq("test").any()
    _, dm_seed0 = debug_m01_seed0(base, configs["M01"])
    trained = train_all(base, configs)
    ensembles10 = {name: np.mean(np.stack([s["val_pred"] for s in seeds], axis=0), axis=0) for name, seeds in trained.items()}
    primary = {"blend_U10_M06_w0.5": 0.5 * ensembles10["U10"] + 0.5 * ensembles10["M06"]}
    baseline_rows, baseline_preds, train_mean, class_means = rows_e3(base)
    delta_sources = dict(ensembles10); delta_sources.update(primary)
    fixed_rows, pairs, mut_idx, wt_idx = rows_e5_fixed(base, delta_sources, baseline_preds, class_means)
    morgan_rows = [r for r in fixed_rows if r["config_a"] in {"M01", "M06"}]
    print("DELTA_FIXED_RESULTS", flush=True)
    for row in fixed_rows:
        print(f"{row['config_a']} delta_mae={row.get('delta_mae')} delta_pearson={row.get('delta_pearson')} measured_wt={row.get('delta_mae_measured_wt')}", flush=True)
    if not any(float(r["delta_mae"]) <= 0.86 for r in morgan_rows):
        raise RuntimeError("Morgan fixed delta MAE not at/below about 0.86: " + str([(r["config_a"], r["delta_mae"]) for r in morgan_rows]))
    best_single = min(CONFIG_IDS, key=lambda n: eval_prediction(base, ensembles10[n])["mae"])
    best_delta = ensembles10[best_single][mut_idx] - ensembles10[best_single][wt_idx]
    class_delta = pairs["class"].map(class_means).to_numpy(dtype=float) - float(class_means.get("WT", train_mean))
    boot_rows = [bootstrap_delta_fixed(pairs, best_single, "train_class_mean_delta", best_delta, class_delta),
                 bootstrap_delta_fixed(pairs, best_single, "zero_delta", best_delta, np.zeros(len(pairs)))]
    append_rows(fixed_rows + boot_rows)
    print("BOOT_FIXED_RESULTS", flush=True)
    for row in boot_rows:
        print(f"{row['config_a']} vs {row['config_b']} diff={row['boot_diff']} lo={row['boot_lo']} hi={row['boot_hi']}", flush=True)


def bootstrap_delta_fixed(pairs, first_name, second_name, first_pred, second_pred):
    row = bootstrap_delta(pairs, first_name, second_name, first_pred, second_pred)
    row["kind"] = "BOOT_FIXED"
    row["note"] = "fixed WT index labels; paired paper bootstrap delta"
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "delta_debug"], default="all")
    args = parser.parse_args()
    if args.stage == "delta_debug":
        run_delta_debug_fixed()
        return
    require_python()
    torch.set_num_threads(4)
    rows_by_id = load_search_rows()
    configs = {rid: config_from_row(rows_by_id[rid]) for rid in CONFIG_IDS}
    base = v2.prepare_base()
    assert not base["train_df"]["split"].eq("test").any() and not base["val_df"]["split"].eq("test").any()
    trained = train_all(base, configs)
    rows = []
    rows += rows_e1(base, trained); write_stage(rows)
    ensembles10 = {name: np.mean(np.stack([s["val_pred"] for s in seeds], axis=0), axis=0) for name, seeds in trained.items()}
    rows += rows_e2(base, trained, ensembles10); write_stage(rows)
    baseline_rows, baseline_preds, train_mean, class_means = rows_e3(base)
    rows += baseline_rows; write_stage(rows)
    primary_blends = {
        "blend_U10_M06_w0.5": 0.5 * ensembles10["U10"] + 0.5 * ensembles10["M06"],
        "blend_U01_M01_w0.5": 0.5 * ensembles10["U01"] + 0.5 * ensembles10["M01"],
        "blend_U01_M06_w0.5": 0.5 * ensembles10["U01"] + 0.5 * ensembles10["M06"],
    }
    shrink_inputs = dict(ensembles10); shrink_inputs.update(primary_blends)
    rows += rows_e4(base, shrink_inputs, train_mean); write_stage(rows)
    delta_sources = dict(ensembles10); delta_sources.update(primary_blends)
    delta_rows, pairs = rows_e5(base, delta_sources, baseline_preds, class_means)
    rows += delta_rows; write_stage(rows)
    best_single = min(CONFIG_IDS, key=lambda n: eval_prediction(base, ensembles10[n])["mae"])
    better_u10_m06 = min(["U10", "M06"], key=lambda n: eval_prediction(base, ensembles10[n])["mae"])
    rows += [
        bootstrap_diff_val(base, "U10", "U01", ensembles10["U10"], ensembles10["U01"]),
        bootstrap_diff_val(base, "U01", "M01", ensembles10["U01"], ensembles10["M01"]),
        bootstrap_diff_val(base, "M06", "M01", ensembles10["M06"], ensembles10["M01"]),
        bootstrap_diff_val(base, "U10", "M06", ensembles10["U10"], ensembles10["M06"]),
        bootstrap_diff_val(base, "blend_U10_M06_w0.5", better_u10_m06, primary_blends["blend_U10_M06_w0.5"], ensembles10[better_u10_m06]),
        bootstrap_diff_val(base, best_single, "train_class_mean", ensembles10[best_single], baseline_preds["train_class_mean"]),
    ]
    val = base["val_df"].reset_index(drop=True)
    wt_lookup = val[val["class"].eq("WT")].groupby(["document_key", "ik14"]).indices
    mut_idx = pairs.index.to_numpy(); wt_idx = np.array([wt_lookup[(r["document_key"], r["ik14"])][0] for _, r in pairs.iterrows()])
    best_delta = ensembles10[best_single][mut_idx] - ensembles10[best_single][wt_idx]
    class_delta = pairs["class"].map(class_means).to_numpy(dtype=float) - float(class_means.get("WT", train_mean))
    rows += [bootstrap_delta(pairs, best_single, "train_class_mean_delta", best_delta, class_delta),
             bootstrap_delta(pairs, best_single, "zero_delta", best_delta, np.zeros(len(pairs)))]
    write_stage(rows)
    print_tables(rows)


def print_table(title, rows, cols):
    print(title, flush=True)
    print("\t".join(cols), flush=True)
    for r in rows:
        print("\t".join(str(r.get(c, "")) for c in cols), flush=True)


def print_tables(rows):
    print_table("ENSEMBLE_CURVE", [r for r in rows if r["kind"] == "ENS"], ["config_a", "k", "mae", "mse", "pearson"])
    print_table("BLEND_W0.5", [r for r in rows if r["kind"] == "BLEND" and str(r["w_morgan"]) == "0.5"], ["config_a", "config_b", "w_morgan", "mae", "mse", "pearson"])
    print_table("BASELINES", [r for r in rows if r["kind"] == "BASELINE"], ["config_a", "mae", "mse", "pearson"])
    print_table("DELTA", [r for r in rows if r["kind"] == "DELTA"], ["config_a", "delta_mae", "delta_mse", "delta_pearson", "delta_mae_measured_wt"])
    print_table("SHRINK", [r for r in rows if r["kind"] == "SHRINK"], ["config_a", "shrink_s_mean", "shrink_cf_mae", "shrink_cf_mse"])
    print_table("BOOT", [r for r in rows if r["kind"] == "BOOT"], ["config_a", "config_b", "boot_diff", "boot_lo", "boot_hi", "n_papers", "note"])


if __name__ == "__main__":
    main()
