#!/usr/bin/env python3
import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
EXP = PROJECT / "experiment1_setup"
OUT = Path(__file__).resolve().parent


def reason_for_population(row):
    status = row["genotype_status"]
    label = str(row["genotype_label"])
    if status == "MUTANT" and label and "AMBIG" not in label.upper():
        return "primary", "MUTANT named genotype task"
    if status == "WT":
        return "wt_arm", "WT context task; not a selectivity claim"
    if status in {"CONSTRUCT_ONLY", "MUTANT_CONSTRUCT"}:
        return "construct", "construct-context task"
    if status == "UNANNOTATED":
        return "auxiliary", "UNANNOTATED auxiliary potency task"
    return "excluded", "ambiguous or unsupported population"


def main():
    tasks = pd.read_csv(EXP / "reports" / "retained_task_manifest.csv")
    cov = pd.read_csv(EXP / "reports" / "split_coverage.csv")
    merged = tasks.merge(cov, on="task_key", how="left")
    populations = {k: {"include": [], "exclude": []} for k in ["primary", "wt_arm", "construct", "auxiliary"]}
    rows = []
    for _, r in merged.iterrows():
        pop, reason = reason_for_population(r)
        item = {"task_key": r["task_key"], "reason": reason, "train_compounds": int(r.get("train_compounds", 0)), "val_compounds": int(r.get("val_compounds", 0)), "test_compounds": int(r.get("test_compounds", 0)), "val_reportable": bool(r.get("val_reportable", False)), "test_reportable": bool(r.get("test_reportable", False))}
        for name in populations:
            if pop == name:
                populations[name]["include"].append(item)
            else:
                populations[name]["exclude"].append({"task_key": r["task_key"], "reason": f"belongs_to_{pop}: {reason}"})
        rows.append({"task_key": r["task_key"], "population": pop, "reason": reason, "train_compounds": item["train_compounds"], "val_compounds": item["val_compounds"], "test_compounds": item["test_compounds"], "val_reportable": item["val_reportable"], "test_reportable": item["test_reportable"]})
    cfg = {
        "claim": "This evaluation supports predicting potency for new compounds on genotypes seen in training. It is not a selectivity result and not an unseen-mutation result. Val/test are skewed toward lightly assayed compounds because the greedy split locked rare-task compounds to train and preferentially moved small compound groups to eval, so scores are not a representative potency benchmark.",
        "reporting_threshold_eval_compounds": 10,
        "split_names": ["val", "test"],
        "selection_metric": {"population": "primary", "split": "val", "metric": "pooled_rmse"},
        "populations": populations,
    }
    (OUT / "eval_config.json").write_text(json.dumps(cfg, indent=2))
    pd.DataFrame(rows).to_csv(OUT / "population_task_membership.csv", index=False)
    counts = pd.DataFrame(rows).groupby("population").agg(tasks=("task_key", "size"), val_reportable=("val_reportable", "sum"), test_reportable=("test_reportable", "sum")).reset_index()
    counts.to_csv(OUT / "population_counts.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
