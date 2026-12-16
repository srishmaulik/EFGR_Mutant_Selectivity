"""Final test inference: averages the 20 saved models, blends 50/50, and writes the test predictions and summary."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as cfg, features, features_unimol, metrics, nn_data_h1
from . import tune_h1_v2 as v2


STAGE3_DIR = cfg.ROOT / "h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles"
EXT_CACHE = cfg.ROOT / "h3_selectivity/outputs/models_run1/h1_final_prep/unimol_cls_safe_extended_test_label_free.npz"
OUT_DIR = cfg.ROOT / "h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval"
REPORT_PATH = cfg.ROOT / "h1_cv_and_test.md"
H1_TRAIN = cfg.OUT_DIR / "h1_embeddings" / "h1_train_final.csv"
H1_VAL = cfg.OUT_DIR / "h1_embeddings" / "h1_val_final_capped_15pct.csv"
H1_TEST = cfg.OUT_DIR / "h1_embeddings" / "h1_test_final_capped_15pct.csv"
H3_TEST = cfg.OUT_DIR / "h1_embeddings" / "h3_test_unpivoted_exact.csv"
VAL_ROWS = cfg.OUT_DIR / "h1_embeddings" / "training_reports" / "val_rows.csv"
CONFIGS = ["U10", "M06"]
SEEDS = list(range(10, 20))
PREDICTORS = ["U10", "M06", "blend_U10_M06_w0.5", "train_global_mean", "train_class_mean"]
UNKNOWN_GENOTYPE = "Ex19del+L858R+T790M"


def format_float(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.6f}"
    return str(x)


def markdown_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(format_float(row.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def metric_block(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if len(y) == 0:
        return {"n": 0, "mae": np.nan, "mse": np.nan, "pearson": np.nan}
    err = pred - y
    pearson = np.nan if len(y) < 3 or np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])
    return {"n": int(len(y)), "mae": float(np.abs(err).mean()), "mse": float(np.mean(err * err)), "pearson": pearson}


def metric_rows_by_mask(df, masks, predictors, y_col="pIC50"):
    rows = []
    for name, mask in masks.items():
        part = df[mask].copy()
        for pred_col in predictors:
            rows.append({"stratum": name, "model": pred_col, **metric_block(part[y_col], part[pred_col])})
    return rows


def read_h3_test():
    df = pd.read_csv(H3_TEST)
    if "class" not in df.columns and "class_label" in df.columns:
        df = df.rename(columns={"class_label": "class"})
    if "class" not in df.columns:
        raise AssertionError("H3 test rows lack class/class_label")
    return df


def label_free_compounds(*frames):
    cols = ["resolved_compound_id", "ik14", "smiles"]
    return pd.concat([f[cols] for f in frames], ignore_index=True).drop_duplicates().reset_index(drop=True)


def load_checkpoint(config, seed):
    path = STAGE3_DIR / config / f"{config}_seed{seed}_best.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["config_name"] != config or int(ckpt["seed"]) != seed:
        raise AssertionError(f"checkpoint identity mismatch: {path}")
    return ckpt, path


def unknown_class_rows(*frames):
    rows = []
    for source, df in frames:
        if "class" not in df.columns:
            continue
        sub = df[df["genotype_label"].astype(str).eq(UNKNOWN_GENOTYPE)]
        if len(sub):
            rows.append({"source": source, "rows": int(len(sub)), "documents": int(sub["document_key"].astype(str).nunique()),
                         "class_counts": sub["class"].astype(str).value_counts().to_dict()})
    return rows


def validate_categories(df, ckpt, feats, what):
    maps = ckpt["maps"]
    missing = {}
    missing_ik14 = sorted(set(df["ik14"].astype(str)) - set(feats.index))
    if missing_ik14:
        missing["ik14"] = missing_ik14[:20]
    missing_gate = []
    missing_geno = []
    for genotype, cls in df[["genotype_label", "class"]].astype(str).drop_duplicates().itertuples(index=False):
        if genotype not in maps["group_map"]:
            if cls not in cfg.H1_CLASS_ORDER:
                missing_gate.append({"genotype": genotype, "class": cls})
        if genotype not in maps["geno_map"]:
            if cls not in cfg.H1_CLASS_ORDER:
                missing_geno.append({"genotype": genotype, "class": cls})
    if missing_gate:
        missing["group_map_genotype_without_known_class"] = missing_gate
    if missing_geno:
        missing["geno_map_genotype_without_known_class"] = missing_geno
    missing_assay = sorted(set(df["assay_format"].astype(str)) - set(cfg.H1_FORMATS))
    if missing_assay:
        missing["assay_format"] = missing_assay
    if missing:
        raise RuntimeError(f"unknown category or missing feature for {what}: {missing}")


def token_matrix(series, token_map):
    rows = []
    for genotype in series.astype(str):
        out = np.zeros(len(token_map), dtype=np.float32)
        if genotype != "WT":
            for tok in str(genotype).split("+"):
                if tok not in token_map:
                    raise RuntimeError(f"unknown mutation token for inference: {tok} in {genotype}")
                out[token_map[tok]] = 1.0
        rows.append(out)
    return torch.tensor(np.stack(rows), dtype=torch.float32) if rows else torch.zeros((0, len(token_map)), dtype=torch.float32)


def tensors_from_saved_maps(df, feats, ckpt):
    maps = ckpt["maps"]
    df = df.reset_index(drop=True).copy()
    unknown_mask = ~df["genotype_label"].astype(str).isin(maps["geno_map"])
    gate_ids = []
    geno_ids = []
    for genotype, cls in df[["genotype_label", "class"]].astype(str).itertuples(index=False):
        if genotype in maps["group_map"]:
            gate_ids.append(maps["group_map"][genotype])
        else:
            # Inference-only class fallback for unseen genotypes: use the annotated class gate.
            gate_ids.append(cfg.H1_CLASS_ORDER.index(cls))
        geno_ids.append(maps["geno_map"].get(genotype, 0))
    assay_ids = df["assay_format"].astype(str).map(nn_data_h1.H1_ASSAY_IDX)
    if assay_ids.isna().any():
        raise RuntimeError("unmapped assay format")
    tensors = {
        "mol": torch.tensor([feats.index[k] for k in df["ik14"].astype(str)], dtype=torch.long),
        "gate": torch.tensor(gate_ids, dtype=torch.long),
        "geno": torch.tensor(geno_ids, dtype=torch.long),
        "tokens": token_matrix(df["genotype_label"], maps["token_map"]),
        "assay": torch.tensor(assay_ids.to_numpy(dtype="int64"), dtype=torch.long),
        "paper": torch.zeros(len(df), dtype=torch.long),
        "unknown_genotype": torch.tensor(unknown_mask.to_numpy(dtype=bool), dtype=torch.bool),
    }
    if not ckpt["config"].get("paper_offset", False):
        tensors["paper"] = torch.zeros(len(df), dtype=torch.long)
    return tensors


def apply_saved_scaler(raw, scaler):
    z = (raw - scaler["mean"]) / scaler["std"]
    return np.clip(z, -scaler["clip"], scaler["clip"]).astype(np.float32)


def build_buffers(feats, raw_unimol, ckpt):
    phys = torch.tensor(apply_saved_scaler(feats.phys_raw, ckpt["phys_scaler"]), dtype=torch.float32)
    if ckpt["config"]["embedding_scaling"] == "zscore":
        unimol = torch.tensor(features_unimol.apply_scaler(raw_unimol, ckpt["unimol_scaler"]), dtype=torch.float32)
    else:
        raise RuntimeError(f"unsupported embedding scaling in saved checkpoint: {ckpt['config']['embedding_scaling']}")
    bits = {"morgan": torch.tensor(feats.bits, dtype=torch.float32), "unimol": unimol}
    return bits, phys


def load_weights_without_input_buffers(model, state_dict):
    filtered = {k: v for k, v in state_dict.items() if k not in {"encoder.bits", "encoder.phys"}}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    allowed_missing = {"encoder.bits", "encoder.phys"}
    if set(missing) != allowed_missing or unexpected:
        raise RuntimeError(f"state load mismatch missing={missing} unexpected={unexpected}")


def predict_checkpoint(ckpt, feats, raw_unimol, df):
    validate_categories(df, ckpt, feats, "test inference")
    bits, phys = build_buffers(feats, raw_unimol, ckpt)
    maps = ckpt["maps"]
    model = v2.build_model(bits, phys, ckpt["config"], maps["n_gates"], maps["n_geno"], maps["n_papers"], ckpt["y_mean_orig"])
    load_weights_without_input_buffers(model, ckpt["state_dict"])
    model.eval()
    tensors = tensors_from_saved_maps(df, feats, ckpt)
    with torch.no_grad():
        unknown = tensors.pop("unknown_genotype")
        if unknown.any():
            z = model.encoder(tensors["mol"])
            assay_oh = torch.nn.functional.one_hot(tensors["assay"], model.n_assay).float()
            rep = model._representation(tensors["geno"], tensors["tokens"])
            if rep is not None:
                rep = rep.clone()
                rep[unknown] = 0.0
            x = torch.cat([z, assay_oh] + ([] if rep is None else [rep]), dim=1)
            heads = model.readout(model.mlp(x))
            pred = heads.gather(1, tensors["gate"].view(-1, 1)).squeeze(1).detach().numpy()
        else:
            pred = model(tensors).detach().numpy()
    if ckpt["config"].get("target_standardize", False):
        pred = pred * ckpt["y_std"] + ckpt["y_mean_orig"]
    if not np.isfinite(pred).all():
        raise RuntimeError("non-finite predictions")
    return pred


def verify_validation_unchanged():
    base = v2.prepare_base()
    raw_unimol = base["raw_unimol"]
    feats = base["feats"]
    val_df = base["val_df"].copy()
    rows = []
    max_diff = 0.0
    for config in CONFIGS:
        for seed in SEEDS:
            ckpt, _ = load_checkpoint(config, seed)
            pred = predict_checkpoint(ckpt, feats, raw_unimol, val_df)
            saved = np.load(STAGE3_DIR / config / f"{config}_seed{seed}_val_predictions.npy").astype(float)
            diff = float(np.max(np.abs(pred - saved)))
            max_diff = max(max_diff, diff)
            rows.append({"config": config, "seed": seed, "max_abs_diff": diff})
            if not np.allclose(pred, saved):
                raise RuntimeError(f"validation prediction changed for {config} seed={seed}: max_abs={diff}")
    return {"max_abs_diff": max_diff, "rows": rows}


def ensemble_predictions(config, feats, raw_unimol, df):
    seed_preds = []
    loaded = []
    for seed in SEEDS:
        ckpt, path = load_checkpoint(config, seed)
        pred = predict_checkpoint(ckpt, feats, raw_unimol, df)
        seed_preds.append(pred)
        loaded.append(str(path.relative_to(cfg.ROOT)))
    return np.mean(np.stack(seed_preds), axis=0), loaded


def add_baselines(df, train_df):
    train_mean = float(train_df["pIC50"].mean())
    class_means = train_df.groupby("class")["pIC50"].mean().to_dict()
    df["train_global_mean"] = train_mean
    df["train_class_mean"] = df["class"].map(class_means).fillna(train_mean).to_numpy(dtype=float)
    return train_mean, class_means


def h3_pairs(h3_df):
    wt = h3_df[h3_df["class"].eq("WT")].copy()
    mut = h3_df[~h3_df["class"].eq("WT")].copy()
    wt_true = wt.groupby(["document_key", "ik14"])["pIC50"].mean().rename("wt_true")
    pairs = mut.join(wt_true, on=["document_key", "ik14"], how="inner")
    if len(pairs) == 0:
        raise RuntimeError("no H3 test mutant/WT pairs")
    for model in PREDICTORS:
        wt_pred = wt.groupby(["document_key", "ik14"])[model].mean().rename("wt_pred")
        pairs = pairs.join(wt_pred, on=["document_key", "ik14"], how="left")
        if pairs["wt_pred"].isna().any():
            raise RuntimeError(f"missing WT predictions for {model}")
        pairs[f"delta_predicted_wt_{model}"] = pairs[model] - pairs["wt_pred"]
        pairs[f"delta_measured_wt_{model}"] = pairs[model] - pairs["wt_true"]
        pairs = pairs.drop(columns=["wt_pred"])
    pairs["delta"] = pairs["pIC50"] - pairs["wt_true"]
    return pairs.reset_index(drop=True)


def bootstrap_summary(df, pred_col):
    tmp = pd.DataFrame({"document_key": df["document_key"].to_numpy(), "delta": df["delta"].to_numpy(dtype=float), pred_col: df[pred_col].to_numpy(dtype=float)})
    out = metrics.summarize(tmp, pred_col, n_boot=2000, seed=0)
    return {"mae_boot_lo": out["mae_lo"], "mae_boot_hi": out["mae_hi"], "rmse_boot_lo": out["rmse_lo"], "rmse_boot_hi": out["rmse_hi"]}


def bootstrap_model_rows(df, pred_cols, label_prefix=""):
    rows = []
    tmp = pd.DataFrame({"document_key": df["document_key"].to_numpy(), "delta": df["delta"].to_numpy(dtype=float)})
    for col in pred_cols:
        tmp[col] = df[col].to_numpy(dtype=float)
    comparisons = [
        ("blend_U10_M06_w0.5", "U10"),
        ("blend_U10_M06_w0.5", "M06"),
        ("blend_U10_M06_w0.5", "train_class_mean"),
        ("U10", "train_class_mean"),
        ("M06", "train_class_mean"),
    ]
    for a, b in comparisons:
        if a in pred_cols and b in pred_cols:
            diff, lo, hi = metrics.paired_mae_diff(tmp, a, b, n_boot=2000, seed=0)
            rows.append({"comparison": f"{label_prefix}{a} - {b}", "mae_diff": diff, "lo": lo, "hi": hi, "n_docs": int(tmp["document_key"].nunique())})
    return rows


def h1_model_rows(df):
    rows = []
    for model in PREDICTORS:
        m = metric_block(df["pIC50"], df[model])
        boot = bootstrap_summary(pd.DataFrame({"document_key": df["document_key"], "delta": df["pIC50"], model: df[model]}), model)
        rows.append({"model": model, **m, **boot})
    return rows


def h3_selectivity_rows(pairs):
    rows = []
    for model in PREDICTORS:
        for mode in ["predicted_wt", "measured_wt"]:
            col = f"delta_{mode}_{model}"
            m = metric_block(pairs["delta"], pairs[col])
            boot = bootstrap_summary(pairs.rename(columns={col: "pred_tmp"}), "pred_tmp")
            rows.append({"model": model, "wt_mode": mode, "n_pairs": int(len(pairs)), "n_papers": int(pairs["document_key"].nunique()), **m, **boot})
    return rows


def append_report(report):
    lines = [
        "",
        "## Final Held-Out Test Evaluation",
        "",
        "- Status: complete; inference only.",
        "- Reused verified Stage 3 checkpoints, saved preprocessing/category maps, and the Stage 2 extended Uni-Mol cache.",
        "- No retraining, tuning, installs, downloads, commits, pushes, or model changes were performed.",
        "- Input-buffer tensors were rebuilt for the approved test molecule universe; learned weights and saved preprocessing/maps were reused.",
        f"- Validation unchanged check max absolute difference: `{report['validation_check']['max_abs_diff']}`.",
        f"- Unknown-genotype class source: `{report['unknown_class_source']}`.",
        f"- Unknown-genotype affected rows: H1 test `{report['unknown_h1_rows']}`, H3 test `{report['unknown_h3_rows']}`.",
        "",
        "### Counts and Exclusions",
        markdown_table(report["count_rows"], ["item", "expected", "scored", "missing_predictions", "exclusions"]),
        "",
        "### H1 Test Overall Metrics",
        markdown_table(report["h1_overall"], ["model", "n", "mae", "mse", "pearson", "mae_boot_lo", "mae_boot_hi", "rmse_boot_lo", "rmse_boot_hi"]),
        "",
        "### H1 Test Per-Class Metrics",
        markdown_table(report["h1_class"], ["stratum", "model", "n", "mae", "mse", "pearson"]),
        "",
        "### H1 Test Seen vs Unseen Compound Metrics",
        markdown_table(report["h1_seen"], ["stratum", "model", "n", "mae", "mse", "pearson"]),
        "",
        "### H1 Test Paired Paper Bootstrap Comparisons",
        markdown_table(report["h1_boot_compare"], ["comparison", "mae_diff", "lo", "hi", "n_docs"]),
        "",
        "### H3 Test Matched-Pair Selectivity",
        markdown_table(report["h3_selectivity"], ["model", "wt_mode", "n", "n_pairs", "n_papers", "mae", "mse", "pearson", "mae_boot_lo", "mae_boot_hi", "rmse_boot_lo", "rmse_boot_hi"]),
        "",
        "### H3 Test Selectivity Paired Paper Bootstrap Comparisons",
        markdown_table(report["h3_boot_compare"], ["comparison", "mae_diff", "lo", "hi", "n_docs"]),
        "",
        "### Raw Prediction Files",
    ]
    for path in report["raw_outputs"]:
        lines.append(f"- `{path}`")
    with open(REPORT_PATH, "a") as f:
        f.write("\n".join(lines) + "\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validation_check = verify_validation_unchanged()
    train_df = pd.read_csv(H1_TRAIN)
    val_features = pd.read_csv(H1_VAL, usecols=["resolved_compound_id", "ik14", "smiles"])
    h1_test = pd.read_csv(H1_TEST)
    h3_test = read_h3_test()
    if not h1_test["split"].eq("test").all() or not h3_test["split"].eq("test").all():
        raise AssertionError("non-test rows entered final test evaluation")

    h3_for_model = h3_test.rename(columns={"class_label": "class"}) if "class_label" in h3_test.columns else h3_test.copy()
    if "class" not in h3_for_model.columns:
        raise AssertionError("H3 test rows lack class")
    h3_for_model["assay_format"] = h3_for_model["assay_format"].where(
        h3_for_model["assay_format"].isin(cfg.H1_FORMATS), "unknown_or_mixed")
    unknown_sources = unknown_class_rows(("h1_train_final", train_df), ("h1_val_final_capped_15pct", pd.read_csv(H1_VAL)),
                                         ("h1_test_final_capped_15pct", h1_test), ("h3_test_unpivoted_exact", h3_for_model))
    h1_unknown = h1_test[h1_test["genotype_label"].astype(str).eq(UNKNOWN_GENOTYPE)]
    h3_unknown = h3_for_model[h3_for_model["genotype_label"].astype(str).eq(UNKNOWN_GENOTYPE)]
    if len(h1_unknown) and set(h1_unknown["class"].astype(str)) != {"T790M-like-3S"}:
        raise RuntimeError(f"unexpected class annotation for {UNKNOWN_GENOTYPE}: {h1_unknown['class'].value_counts().to_dict()}")

    compounds = label_free_compounds(train_df, val_features, h1_test, h3_for_model)
    feats = features.featurize(compounds)
    raw_unimol = features_unimol.align_embeddings(feats, EXT_CACHE)

    h1_pred = h1_test.copy()
    h3_pred = h3_for_model.copy()
    loaded = {}
    for config in CONFIGS:
        h1_pred[config], loaded[f"h1_{config}"] = ensemble_predictions(config, feats, raw_unimol, h1_pred)
        h3_pred[config], loaded[f"h3_{config}"] = ensemble_predictions(config, feats, raw_unimol, h3_pred)
    h1_pred["blend_U10_M06_w0.5"] = 0.5 * h1_pred["U10"] + 0.5 * h1_pred["M06"]
    h3_pred["blend_U10_M06_w0.5"] = 0.5 * h3_pred["U10"] + 0.5 * h3_pred["M06"]
    train_mean, class_means = add_baselines(h1_pred, train_df)
    h3_pred["train_global_mean"] = train_mean
    h3_pred["train_class_mean"] = h3_pred["class"].map(class_means).fillna(train_mean).to_numpy(dtype=float)

    for model in PREDICTORS:
        if h1_pred[model].isna().any() or h3_pred[model].isna().any():
            raise RuntimeError(f"missing predictions for {model}")

    pairs = h3_pairs(h3_pred)
    h1_path = OUT_DIR / "h1_test_predictions.csv"
    h3_rows_path = OUT_DIR / "h3_test_single_row_predictions.csv"
    h3_pairs_path = OUT_DIR / "h3_test_pair_predictions.csv"
    h1_pred.to_csv(h1_path, index=False)
    h3_pred.to_csv(h3_rows_path, index=False)
    pairs.to_csv(h3_pairs_path, index=False)

    h1_class_masks = {str(c): h1_pred["class"].eq(c) for c in cfg.H1_CLASS_ORDER}
    h1_seen_masks = {
        "seen_compound": h1_pred["ik14"].astype(str).isin(set(train_df["ik14"].astype(str))),
        "unseen_compound": ~h1_pred["ik14"].astype(str).isin(set(train_df["ik14"].astype(str))),
    }
    h3_boot_compare = []
    for mode in ["predicted_wt", "measured_wt"]:
        tmp = pairs[["document_key", "delta"]].copy()
        cols = []
        for model in PREDICTORS:
            simple = model
            col = f"delta_{mode}_{model}"
            tmp[simple] = pairs[col].to_numpy(dtype=float)
            cols.append(simple)
        h3_boot_compare.extend(bootstrap_model_rows(tmp, cols, label_prefix=f"{mode} "))

    report = {
        "validation_check": validation_check,
        "unknown_class_source": "h1_test_final_capped_15pct.csv class column; 4 rows in document CHEMBL5726142, all T790M-like-3S; not present in train/validation or H3 test",
        "unknown_class_sources_detail": unknown_sources,
        "unknown_h1_rows": int(len(h1_unknown)),
        "unknown_h3_rows": int(len(h3_unknown)),
        "count_rows": [
            {"item": "H1 test rows", "expected": int(len(h1_test)), "scored": int(len(h1_pred)), "missing_predictions": 0, "exclusions": 0},
            {"item": "H3 test exact single rows", "expected": int(len(h3_test)), "scored": int(len(h3_pred)), "missing_predictions": 0, "exclusions": 0},
            {"item": "H3 test mutant-WT pairs", "expected": int(len(pairs)), "scored": int(len(pairs)), "missing_predictions": 0, "exclusions": 0},
        ],
        "h1_overall": h1_model_rows(h1_pred),
        "h1_class": metric_rows_by_mask(h1_pred, h1_class_masks, PREDICTORS),
        "h1_seen": metric_rows_by_mask(h1_pred, h1_seen_masks, PREDICTORS),
        "h1_boot_compare": bootstrap_model_rows(pd.DataFrame({"document_key": h1_pred["document_key"], "delta": h1_pred["pIC50"], **{m: h1_pred[m] for m in PREDICTORS}}), PREDICTORS),
        "h3_selectivity": h3_selectivity_rows(pairs),
        "h3_boot_compare": h3_boot_compare,
        "raw_outputs": [str(h1_path.relative_to(cfg.ROOT)), str(h3_rows_path.relative_to(cfg.ROOT)), str(h3_pairs_path.relative_to(cfg.ROOT))],
        "loaded_checkpoints": loaded,
    }
    summary_path = OUT_DIR / "final_test_eval_summary.json"
    summary_path.write_text(json.dumps(report, indent=2))
    report["raw_outputs"].append(str(summary_path.relative_to(cfg.ROOT)))
    append_report(report)
    print(json.dumps({"status": "complete", "h1_rows": len(h1_pred), "h3_rows": len(h3_pred), "h3_pairs": len(pairs), "out_dir": str(OUT_DIR.relative_to(cfg.ROOT))}, indent=2))


if __name__ == "__main__":
    main()
