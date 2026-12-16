"""Compares Robichaux, exon and random groupings on the 730 rows supported by every random map, with paired bootstrap."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as cfg, features, features_unimol, metrics, nn_data_h1
from . import tune_h1_ens as ens
from . import tune_h1_v2 as v2


ROOT = cfg.ROOT
RANDOM_DIR = ROOT / "h3_selectivity/outputs/models_run1/h1_random_noclass_control_test"
GROUPING_DIR = ROOT / "h3_selectivity/outputs/models_run1/h1_grouping_test_compare"
OUT_DIR = ROOT / "h3_selectivity/outputs/models_run1/h1_random_common_subset_test"
PRED_DIR = OUT_DIR / "predictions"
REPORT_PATH = ROOT / "h1_cv_and_test.md"
H1_TRAIN = cfg.OUT_DIR / "h1_embeddings/h1_train_final.csv"
H1_VAL = cfg.OUT_DIR / "h1_embeddings/h1_val_final_capped_15pct.csv"
H1_TEST_PRED = GROUPING_DIR / "predictions/h1_test_grouping_predictions.csv"
EXT_CACHE = ROOT / "h3_selectivity/outputs/models_run1/h1_final_prep/unimol_cls_safe_extended_test_label_free.npz"

ENCODERS = ["unimol", "morgan"]
SEEDS = [10, 11, 12, 13, 14]
MAP_SEEDS = [0, 1, 2]


def fmt(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "not available"
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.6f}"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return str(x)


def markdown_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(fmt(row.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def metric_block(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - y
    pearson = np.nan if len(y) < 3 or np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])
    return {"n": int(len(y)), "mae": float(np.abs(err).mean()), "mse": float(np.mean(err * err)), "pearson": pearson}


def load_ckpt(encoder, name, seed):
    path = RANDOM_DIR / "checkpoints" / f"{encoder}_{name}_seed{seed}_best.pt"
    if not path.exists():
        raise RuntimeError(f"missing checkpoint: {path}")
    return torch.load(path, map_location="cpu", weights_only=False), path


def load_weights_without_buffers(model, state_dict):
    filtered = {k: v for k, v in state_dict.items() if k not in {"encoder.bits", "encoder.phys"}}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    allowed = {"encoder.bits", "encoder.phys"}
    if set(missing) != allowed or unexpected:
        raise RuntimeError(f"state load mismatch missing={missing} unexpected={unexpected}")


def compound_union(*frames):
    cols = ["resolved_compound_id", "ik14", "smiles"]
    return pd.concat([f[cols] for f in frames], ignore_index=True).drop_duplicates().reset_index(drop=True)


def build_buffers(feats, raw_unimol, ckpt):
    c = ckpt["config"]
    phys = torch.tensor(features.apply_scaler(feats.phys_raw, ckpt["phys_scaler"]), dtype=torch.float32)
    if c["embedding_scaling"] != "zscore":
        raise RuntimeError(f"unsupported embedding scaling: {c['embedding_scaling']}")
    unimol = torch.tensor(features_unimol.apply_scaler(raw_unimol, ckpt["unimol_scaler"]), dtype=torch.float32)
    return {"morgan": torch.tensor(feats.bits, dtype=torch.float32), "unimol": unimol}, phys


def tensors_for_random_inference(df, feats, ckpt):
    group_map = ckpt["maps"]["group_map"]
    missing_geno = sorted(set(df["genotype_label"].astype(str)) - set(group_map))
    if missing_geno:
        raise RuntimeError(f"unsupported genotypes for random map: {missing_geno}")
    missing_ik14 = sorted(set(df["ik14"].astype(str)) - set(feats.index))
    if missing_ik14:
        raise RuntimeError(f"missing ik14 features: {missing_ik14[:20]}")
    assay = df["assay_format"].astype(str).where(df["assay_format"].astype(str).isin(cfg.H1_FORMATS), "unknown_or_mixed")
    assay_ids = assay.map(nn_data_h1.H1_ASSAY_IDX)
    if assay_ids.isna().any():
        raise RuntimeError("unsupported assay format")
    return {
        "mol": torch.tensor([feats.index[k] for k in df["ik14"].astype(str)], dtype=torch.long),
        "gate": torch.tensor([group_map[g] for g in df["genotype_label"].astype(str)], dtype=torch.long),
        "geno": torch.zeros(len(df), dtype=torch.long),
        "tokens": torch.zeros((len(df), 0), dtype=torch.float32),
        "assay": torch.tensor(assay_ids.to_numpy(dtype="int64"), dtype=torch.long),
        "paper": torch.zeros(len(df), dtype=torch.long),
    }


def predict_random_checkpoint(ckpt, feats, raw_unimol, df):
    bits, phys = build_buffers(feats, raw_unimol, ckpt)
    c = ckpt["config"]
    y_mean_model = 0.0 if c["target_standardize"] else ckpt["y_mean_orig"]
    model = v2.build_model(bits, phys, c, ckpt["maps"]["n_gates"], ckpt["maps"]["n_geno"], ckpt["maps"]["n_papers"], y_mean_model)
    load_weights_without_buffers(model, ckpt["state_dict"])
    model.eval()
    tensors = tensors_for_random_inference(df, feats, ckpt)
    return ens.predict_model(model, tensors, c, ckpt["y_mean_orig"], ckpt["y_std"])


def paired_diff(df, control_col, ref_col):
    tmp = pd.DataFrame({"document_key": df["document_key"], "delta": df["pIC50"],
                        control_col: df[control_col], ref_col: df[ref_col]})
    diff, lo, hi = metrics.paired_mae_diff(tmp, control_col, ref_col, n_boot=2000, seed=0)
    return {"comparison": f"{control_col} - {ref_col}", "mae_diff": diff, "lo": lo, "hi": hi,
            "n_docs": int(tmp["document_key"].nunique())}


def append_report(report):
    lines = [
        "",
        "### Common Supported Subset Random-Group Test Comparison",
        "",
        f"- Status: complete; exploratory common-subset test comparison using fixed predictions only.",
        f"- Common subset: `{report['subset_rows']}` rows and `{report['subset_papers']}` papers from the original 734 H1 test rows, selected using genotype-map coverage only before scoring.",
        f"- Exclusions: `{report['excluded_rows']}` rows, all `{report['excluded_genotypes']}`.",
        "- Controls: original `U01`/`M01`, model seeds 10-14, genotype embeddings off. Robichaux and exon predictions were reused from saved grouping-test predictions; random predictions were scored from reconstructed saved checkpoints and training-fitted preprocessing.",
        "- Random combined predictor: mean of the three assignment-level ensemble predictions (`map0`, `map1`, `map2`); no assignment was selected after seeing test results.",
        "- No-class remains unavailable and was not trained or substituted.",
        "",
        "#### Frozen Subset and Coverage",
        markdown_table(report["coverage_rows"], ["item", "rows", "papers", "exclusions", "excluded_genotypes", "path"]),
        "",
        "#### H1 Common-Subset Potency Metrics",
        markdown_table(report["metric_rows"], ["encoder", "model", "rows", "papers", "mae", "mse", "pearson", "exclusions"]),
        "",
        "#### Paired Paper Bootstrap on Common Subset",
        markdown_table(report["diff_rows"], ["comparison", "mae_diff", "lo", "hi", "n_docs"]),
        "",
        "#### Local Outputs",
    ]
    for path in report["outputs"]:
        lines.append(f"- `{path}`")
    with open(REPORT_PATH, "a") as f:
        f.write("\n".join(lines) + "\n")


def main():
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for path in [H1_TEST_PRED, EXT_CACHE]:
        if not path.exists():
            raise RuntimeError(f"missing required artifact: {path}")

    h1 = pd.read_csv(H1_TEST_PRED).reset_index(drop=True)
    if len(h1) != 734:
        raise RuntimeError(f"expected 734 original H1 test rows, got {len(h1)}")
    h1.insert(0, "original_h1_test_row_id", np.arange(len(h1), dtype=int))

    random_maps = []
    for encoder in ENCODERS:
        for map_seed in MAP_SEEDS:
            ckpt, _ = load_ckpt(encoder, f"random_map{map_seed}", 10)
            random_maps.append((f"{encoder}_random_map{map_seed}", set(ckpt["maps"]["group_map"])))
    supported = pd.Series(True, index=h1.index)
    for _, keys in random_maps:
        supported &= h1["genotype_label"].astype(str).isin(keys)
    supported_df = h1.loc[supported].copy().reset_index(drop=True)
    excluded_df = h1.loc[~supported].copy().reset_index(drop=True)
    excluded_genotypes = sorted(excluded_df["genotype_label"].astype(str).unique())
    if len(supported_df) != 730 or len(excluded_df) != 4 or excluded_genotypes != ["Ex19del+L858R+T790M"]:
        raise RuntimeError({"supported": len(supported_df), "excluded": len(excluded_df), "excluded_genotypes": excluded_genotypes})

    subset_path = OUT_DIR / "h1_test_common_supported_730_rows.csv"
    excluded_path = OUT_DIR / "h1_test_common_supported_exclusions.csv"
    supported_df[["original_h1_test_row_id", "document_key", "resolved_compound_id", "ik14", "genotype_label", "class", "assay_format", "pIC50"]].to_csv(subset_path, index=False)
    excluded_df[["original_h1_test_row_id", "document_key", "resolved_compound_id", "ik14", "genotype_label", "class", "assay_format", "pIC50"]].to_csv(excluded_path, index=False)

    train_df = pd.read_csv(H1_TRAIN)
    val_df = pd.read_csv(H1_VAL)
    feats = features.featurize(compound_union(train_df, val_df, h1))
    raw_unimol = features_unimol.align_embeddings(feats, EXT_CACHE)

    pred_df = supported_df.copy()
    for encoder in ENCODERS:
        map_preds = []
        for map_seed in MAP_SEEDS:
            seed_preds = []
            for seed in SEEDS:
                ckpt, _ = load_ckpt(encoder, f"random_map{map_seed}", seed)
                seed_preds.append(predict_random_checkpoint(ckpt, feats, raw_unimol, pred_df))
            col = f"{encoder}_random_map{map_seed}"
            pred_df[col] = np.mean(np.stack(seed_preds), axis=0)
            map_preds.append(pred_df[col].to_numpy(dtype=float))
        pred_df[f"{encoder}_random_mean"] = np.mean(np.stack(map_preds), axis=0)

    required_cols = ["unimol_class", "unimol_exon", "morgan_class", "morgan_exon",
                     "unimol_random_map0", "unimol_random_map1", "unimol_random_map2", "unimol_random_mean",
                     "morgan_random_map0", "morgan_random_map1", "morgan_random_map2", "morgan_random_mean"]
    for col in required_cols:
        if pred_df[col].isna().any() or not np.isfinite(pred_df[col].to_numpy(dtype=float)).all():
            raise RuntimeError(f"missing/non-finite predictions for {col}")

    pred_path = PRED_DIR / "h1_test_common_supported_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    metric_rows = []
    for encoder in ENCODERS:
        for model in ["class", "exon", "random_map0", "random_map1", "random_map2", "random_mean"]:
            col = f"{encoder}_{model}"
            m = metric_block(pred_df["pIC50"], pred_df[col])
            metric_rows.append({"encoder": encoder, "model": model, "rows": len(pred_df),
                                "papers": int(pred_df["document_key"].nunique()), **m,
                                "exclusions": "4 unsupported test-only genotype rows excluded before scoring"})

    diff_rows = []
    for encoder in ENCODERS:
        diff_rows.append(paired_diff(pred_df, f"{encoder}_random_mean", f"{encoder}_class"))
        diff_rows.append(paired_diff(pred_df, f"{encoder}_exon", f"{encoder}_class"))

    report = {
        "subset_rows": int(len(pred_df)),
        "subset_papers": int(pred_df["document_key"].nunique()),
        "excluded_rows": int(len(excluded_df)),
        "excluded_genotypes": ",".join(excluded_genotypes),
        "coverage_rows": [
            {"item": "common_supported_subset", "rows": int(len(pred_df)), "papers": int(pred_df["document_key"].nunique()),
             "exclusions": int(len(excluded_df)), "excluded_genotypes": ",".join(excluded_genotypes), "path": str(subset_path.relative_to(ROOT))},
            {"item": "excluded_rows", "rows": int(len(excluded_df)), "papers": int(excluded_df["document_key"].nunique()),
             "exclusions": int(len(excluded_df)), "excluded_genotypes": ",".join(excluded_genotypes), "path": str(excluded_path.relative_to(ROOT))},
        ],
        "metric_rows": metric_rows,
        "diff_rows": diff_rows,
        "outputs": [str(subset_path.relative_to(ROOT)), str(excluded_path.relative_to(ROOT)), str(pred_path.relative_to(ROOT))],
    }
    summary_path = OUT_DIR / "h1_random_common_subset_summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    report["outputs"].append(str(summary_path.relative_to(ROOT)))
    append_report(report)
    print(json.dumps({"status": "complete", "rows": report["subset_rows"], "papers": report["subset_papers"],
                      "excluded_rows": report["excluded_rows"], "out_dir": str(OUT_DIR.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
