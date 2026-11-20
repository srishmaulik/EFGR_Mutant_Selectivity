from __future__ import annotations

import numpy as np
import pandas as pd

from common import add_class, eligible_ic50, ensure_out, load_all, metrics, quantile_summary, table, write_report


def combo_noise(df: pd.DataFrame, value_col: str, combo_cols: list[str], class_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    docs = df.groupby(combo_cols + ["document_key"], dropna=False).agg(
        value=(value_col, "median"),
        assay_format=("assay_format", lambda s: ";".join(sorted(set(map(str, s.dropna()))))),
        class_value=(class_col, lambda s: sorted(set(str(x) for x in s.fillna("") if str(x).strip()))[0] if any(str(x).strip() for x in s.fillna("")) else ""),
    ).reset_index()
    keep = docs.groupby(combo_cols)["document_key"].nunique()
    keep = keep[keep >= 2].index
    docs = docs.set_index(combo_cols).loc[keep].reset_index()
    rows = []
    preds = []
    for key, sub in docs.groupby(combo_cols, dropna=False):
        vals = sub["value"].to_numpy(float)
        cls = sub["class_value"].iloc[0]
        fmts = [x for x in sub["assay_format"].astype(str) if x and x.lower() != "unknown"]
        same_fmt = len(set(fmts)) == 1 and len(fmts) == len(sub)
        rows.append({"class": cls, "n_docs": len(sub), "range": float(vals.max() - vals.min()), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "same_nonunknown_assay_format": same_fmt, "key": key})
        for i, (_, r) in enumerate(sub.iterrows()):
            other = np.delete(vals, i)
            preds.append({"class": cls, "actual": vals[i], "pred": float(np.median(other))})
    return pd.DataFrame(rows), pd.DataFrame(preds)


def summarize_noise(label: str, stats: pd.DataFrame, preds: pd.DataFrame) -> list[str]:
    lines = [label, f"combos_with_2plus_documents={len(stats)}"]
    if stats.empty:
        return lines
    lines.append("Document-count distribution: " + str(stats["n_docs"].value_counts().sort_index().to_dict()))
    for group, sub in [("overall", stats)] + [(str(k), v) for k, v in stats.groupby("class", dropna=False)]:
        q_range = quantile_summary(sub["range"])
        q_sd = quantile_summary(sub["sd"])
        lines.append(f"{group}: range_median={q_range['median']:.3f} range_iqr=({q_range['q1']:.3f},{q_range['q3']:.3f}) sd_median={q_sd['median']:.3f} share_range_gt1={(sub['range']>1).mean():.3f} share_range_gt2={(sub['range']>2).mean():.3f}")
    for same, sub in stats.groupby("same_nonunknown_assay_format"):
        q = quantile_summary(sub["range"])
        lines.append(f"same_nonunknown_assay_format={same}: n={len(sub)} range_median={q['median']:.3f}")
    if not preds.empty:
        mae, rmse = metrics(preds["actual"].to_numpy(float), preds["pred"].to_numpy(float))
        lines.append(f"LODO overall: n_values={len(preds)} MAE={mae:.3f} RMSE={rmse:.3f}")
        for cls, sub in preds.groupby("class", dropna=False):
            mae, rmse = metrics(sub["actual"].to_numpy(float), sub["pred"].to_numpy(float))
            lines.append(f"LODO class={cls}: n_values={len(sub)} MAE={mae:.3f} RMSE={rmse:.3f}")
    return lines


def main() -> None:
    data, split, cmap, pairs = load_all()
    e = add_class(eligible_ic50(data), cmap)
    potency_stats, potency_preds = combo_noise(e, "pIC50", ["resolved_compound_id", "genotype_label"], "class")
    exact_pairs = pairs[pairs["delta_kind"].eq("EXACT")].copy()
    exact_pairs["assay_format"] = exact_pairs["assay_format_mut"].astype(str) + "/" + exact_pairs["assay_format_wt"].astype(str)
    delta_stats, delta_preds = combo_noise(exact_pairs.rename(columns={"mutant_genotype": "genotype_label"}), "delta", ["resolved_compound_id", "genotype_label"], "class")
    top = potency_stats.sort_values("range", ascending=False).head(10).copy()
    lines = ["H3 noise-floor report"]
    lines += summarize_noise("Eligible IC50 potency noise", potency_stats, potency_preds)
    lines.append("Top 10 potency ranges:")
    lines += table(top[["class", "n_docs", "range", "sd", "same_nonunknown_assay_format", "key"]], 10)
    lines += summarize_noise("Exact delta pIC50 noise", delta_stats, delta_preds)
    write_report(ensure_out() / "noise_floor_report.txt", lines)


if __name__ == "__main__":
    main()
