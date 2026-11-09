#!/usr/bin/env python3
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parents[1]


def family(status, label):
    if status in {"MUTANT_CONSTRUCT", "CONSTRUCT_ONLY"}:
        return "construct"
    if status == "WT":
        return "WT"
    if status == "UNANNOTATED":
        return "UNANNOTATED_auxiliary"
    if status == "MUTANT":
        if "T790M" in label:
            return "T790M_family"
        if "C797S" in label:
            return "C797S_family"
        if "L858R" in label:
            return "L858R_family"
        if "Ex20ins" in label or "ins" in label.lower():
            return "Ex20ins_family"
        return "other_mutant"
    return "other_mutant"


def append_summary(text):
    with (EXP / "reports" / "summary.md").open("a") as f:
        f.write(text.rstrip() + "\n")


def table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def main():
    tasks = pd.read_csv(EXP / "reports" / "retained_task_manifest.csv")
    class_path = PROJECT / "Data" / "00-egfr_capstone_data_package_v2" / "robichaux_mutation_classes.csv"
    class_map = {}
    if class_path.exists():
        cdf = pd.read_csv(class_path, dtype=str)
        dup = cdf.groupby("mutation")["robichaux_class"].nunique()
        for _, r in cdf.iterrows():
            if dup.get(r["mutation"], 0) == 1:
                class_map[str(r["mutation"])] = str(r["robichaux_class"])
    rows = []
    for _, r in tasks.iterrows():
        status = r["genotype_status"]
        label = r["genotype_label"]
        rows.append({
            "task_key": r["task_key"],
            "family": family(status, label),
            "structural_class": class_map.get(str(label), ""),
            "endpoint": r["endpoint"],
            "assay_format": r["assay_format"],
        })
    out = pd.DataFrame(rows)
    out.to_csv(EXP / "reports" / "task_family_map.csv", index=False)
    fam = out.groupby("family").size().reset_index(name="tasks")
    append_summary("## Provisional Task Families\n")
    append_summary(f"Family map rows: {len(out)}. Tasks with unambiguous structural_class from `{class_path.relative_to(PROJECT)}`: {int(out['structural_class'].astype(str).ne('').sum())}. These families are reporting groups only, not structural classes and not model-head sharing.\n")
    append_summary(table(fam))
    print("task_families.py PASS")


if __name__ == "__main__":
    main()
