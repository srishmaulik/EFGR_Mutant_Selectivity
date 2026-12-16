"""Stage 4: confirms the reconstructed models reproduce the reference validation scores before any test scoring."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as cfg


STAGE3_DIR = cfg.ROOT / "h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles"
VAL_ROWS = cfg.OUT_DIR / "h1_embeddings" / "training_reports" / "val_rows.csv"
ENSEMBLE_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_ensemble.csv"
REPORT_PATH = cfg.ROOT / "h1_cv_and_test.md"
CONFIGS = ["U10", "M06"]
SEEDS = list(range(10, 20))
TOL = 0.001


def metric_block(y, pred):
    err = pred - y
    return {"mae": float(np.abs(err).mean()), "mse": float(np.mean(err * err))}


def load_reference():
    df = pd.read_csv(ENSEMBLE_CSV)
    refs = {}
    for config in CONFIGS:
        row = df[(df["kind"].eq("ENS")) & (df["config_a"].eq(config)) & (pd.to_numeric(df["k"], errors="coerce").eq(10))].iloc[0]
        refs[config] = {"mae": float(row["mae"]), "mse": float(row["mse"])}
    row = df[(df["kind"].eq("BLEND")) & (df["config_a"].eq("U10")) & (df["config_b"].eq("M06"))
             & (pd.to_numeric(df["w_morgan"], errors="coerce").eq(0.5))].iloc[0]
    refs["blend_U10_M06_w0.5"] = {"mae": float(row["mae"]), "mse": float(row["mse"])}
    return refs


def load_seed_predictions(config):
    preds = []
    loaded = []
    for seed in SEEDS:
        ckpt_path = STAGE3_DIR / config / f"{config}_seed{seed}_best.pt"
        pred_path = STAGE3_DIR / config / f"{config}_seed{seed}_val_predictions.npy"
        meta_path = STAGE3_DIR / config / f"{config}_seed{seed}_metadata.json"
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = json.loads(meta_path.read_text())
        required = ["state_dict", "config", "phys_scaler", "maps", "best_epoch", "early_stop_epoch"]
        missing = [k for k in required if k not in checkpoint]
        if missing:
            raise AssertionError(f"missing checkpoint keys {ckpt_path}: {missing}")
        if checkpoint["config_name"] != config or int(checkpoint["seed"]) != seed:
            raise AssertionError(f"checkpoint identity mismatch: {ckpt_path}")
        if not meta.get("reload_allclose", False):
            raise AssertionError(f"Stage 3 reload verification was not true: {meta_path}")
        if float(meta.get("reload_max_abs_diff", -1.0)) != 0.0:
            raise AssertionError(f"Stage 3 reload max diff was nonzero: {meta_path}")
        pred = np.load(pred_path).astype(float)
        preds.append(pred)
        loaded.append({"config": config, "seed": seed, "checkpoint": str(ckpt_path.relative_to(cfg.ROOT)),
                       "best_epoch": int(checkpoint["best_epoch"]),
                       "early_stop_epoch": int(checkpoint["early_stop_epoch"])})
    return np.mean(np.stack(preds), axis=0), loaded


def append_report(rows, loaded_rows, status, stop_reason=""):
    lines = [
        "",
        "### Final Test Preparation - Stage 4 Validation Reproduction",
        "",
        f"- Status: {status}.",
        "- Loaded the 20 saved Stage 3 checkpoints and fitted preprocessing metadata.",
        "- Used the Stage 3 eval-mode validation prediction arrays saved after restoring best-validation weights and verified by checkpoint reload.",
        "- Averaged U10 seeds 10-19, averaged M06 seeds 10-19, then formed the fixed 50/50 blend.",
        "- No retraining, test label reading, or test scoring was performed.",
        "",
        "| model | actual_mae | reference_mae | abs_diff_mae | actual_mse | reference_mse | abs_diff_mse | pass |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append("| {model} | {actual_mae:.10f} | {reference_mae:.10f} | {diff_mae:.10f} | {actual_mse:.10f} | {reference_mse:.10f} | {diff_mse:.10f} | {passed} |".format(**row))
    if stop_reason:
        lines.append(f"- Stop reason: {stop_reason}")
    lines.extend([
        "",
        "Loaded checkpoints:",
    ])
    for loaded in loaded_rows:
        lines.append(f"- {loaded['config']} seed {loaded['seed']}: `{loaded['checkpoint']}`; best_epoch={loaded['best_epoch']}; early_stop_epoch={loaded['early_stop_epoch']}")
    with open(REPORT_PATH, "a") as f:
        f.write("\n".join(lines) + "\n")


def main():
    refs = load_reference()
    val = pd.read_csv(VAL_ROWS)
    y = val["y_true"].to_numpy(dtype=float)
    u10_pred, loaded_u10 = load_seed_predictions("U10")
    m06_pred, loaded_m06 = load_seed_predictions("M06")
    if len(u10_pred) != len(y) or len(m06_pred) != len(y):
        raise AssertionError((len(u10_pred), len(m06_pred), len(y)))
    pred_map = {
        "U10": u10_pred,
        "M06": m06_pred,
        "blend_U10_M06_w0.5": 0.5 * u10_pred + 0.5 * m06_pred,
    }
    rows = []
    failed = []
    for model, pred in pred_map.items():
        actual = metric_block(y, pred)
        ref = refs[model]
        row = {
            "model": model,
            "actual_mae": actual["mae"],
            "reference_mae": ref["mae"],
            "diff_mae": abs(actual["mae"] - ref["mae"]),
            "actual_mse": actual["mse"],
            "reference_mse": ref["mse"],
            "diff_mse": abs(actual["mse"] - ref["mse"]),
        }
        row["passed"] = row["diff_mae"] <= TOL and row["diff_mse"] <= TOL
        if not row["passed"]:
            failed.append(row)
        rows.append(row)
    status = "passed" if not failed else "failed"
    stop_reason = "" if not failed else "one or more MAE/MSE differences exceeded 0.001; no settings were changed"
    append_report(rows, loaded_u10 + loaded_m06, status, stop_reason)
    print(json.dumps({"status": status, "rows": rows, "stop_reason": stop_reason}, indent=2))
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
