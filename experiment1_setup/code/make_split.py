#!/usr/bin/env python3
import random
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
PROJECT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parents[1]


def append_summary(text):
    with (EXP / "reports" / "summary.md").open("a") as f:
        f.write(text.rstrip() + "\n")


def md_table(df, max_rows=50):
    if df is None or df.empty:
        return "No rows."
    v = df.head(max_rows)
    cols = list(v.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in v.iterrows():
        lines.append("| " + " | ".join(str(r.get(c, "")).replace("|", "\\|") for c in cols) + " |")
    if len(df) > max_rows:
        lines.append(f"\nShowing first {max_rows} of {len(df)} rows.")
    return "\n".join(lines)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    rows = pd.read_csv(EXP / "reports" / "audit_retained_rows.csv")
    tasks = pd.read_csv(EXP / "reports" / "retained_task_manifest.csv")
    old_docs = set(pd.read_csv(EXP / "reports" / "old_holdout_protection_docs.csv")["document_id"].astype(str))
    old_compounds = set(pd.read_csv(EXP / "reports" / "old_holdout_protection_compounds.csv")["id_value"].astype(str))
    task_compounds = rows.groupby("task_key")["compound_group_key"].nunique().to_dict()
    task_tier = {}
    for t, c in task_compounds.items():
        task_tier[t] = "all_splits" if c >= 30 else ("train_plus_eval" if c >= 10 else "train_only")
    group_stats = rows.groupby("compound_group_key").agg(n_rows=("array_row_index", "size"), n_tasks=("task_key", "nunique"), tasks=("task_key", lambda x: sorted(set(x)))).reset_index()
    group_stats["touches_train_only"] = group_stats["tasks"].map(lambda ts: any(task_tier.get(t) == "train_only" for t in ts))
    group_stats = group_stats.sort_values(["touches_train_only", "n_tasks", "n_rows", "compound_group_key"], ascending=[False, False, True, True])
    split = {g: "train" for g in group_stats["compound_group_key"]}
    locked = set(group_stats.loc[group_stats["touches_train_only"], "compound_group_key"])
    task_to_groups = rows.groupby("task_key")["compound_group_key"].apply(lambda s: sorted(set(s))).to_dict()

    def count_task(t, s):
        return sum(1 for g in task_to_groups[t] if split.get(g) == s)

    # Coverage first: pick smallest unlocked groups for required eval coverage.
    group_rows = group_stats.set_index("compound_group_key")["n_rows"].to_dict()
    for t in sorted(task_to_groups, key=lambda k: (-task_compounds[k], k)):
        tier = task_tier[t]
        c = task_compounds[t]
        if tier == "train_only":
            continue
        candidates = [g for g in task_to_groups[t] if g not in locked]
        candidates = sorted(candidates, key=lambda g: (group_rows[g], g))
        if tier == "all_splits":
            targets = [("val", 10), ("test", 10)]
        else:
            targets = [("val", min(10, max(1, c - 1)))]
        for s, target in targets:
            for g in candidates:
                if count_task(t, s) >= target:
                    break
                if split[g] == "train" and count_task(t, "train") > 1:
                    split[g] = s

    # Row-ratio fill using groups that do not touch train-only tasks.
    total_rows = int(group_stats["n_rows"].sum())
    target_rows = {"val": int(round(total_rows * 0.10)), "test": int(round(total_rows * 0.10))}
    for s in ["val", "test"]:
        current = sum(group_rows[g] for g, sp in split.items() if sp == s)
        for g in sorted([x for x in split if split[x] == "train" and x not in locked], key=lambda x: (group_rows[x], x)):
            if current >= target_rows[s]:
                break
            split[g] = s
            current += group_rows[g]

    rows["split"] = rows["compound_group_key"].map(split)
    assignments = rows[["array_row_index", "compound_group_key", "task_key", "split"]].copy()
    assignments.to_csv(EXP / "splits" / "split_assignments.csv", index=False)
    # Coverage table.
    cov_rows = []
    exceptions = []
    for t in sorted(task_to_groups):
        sub = rows[rows["task_key"] == t]
        rec = {"task_key": t, "coverage_tier": task_tier[t]}
        for s in ["train", "val", "test"]:
            ss = sub[sub["split"] == s]
            rec[f"{s}_rows"] = len(ss)
            rec[f"{s}_compounds"] = ss["compound_group_key"].nunique()
            rec[f"{s}_reportable"] = ss["compound_group_key"].nunique() >= 10
        # Exceptions against policy.
        if task_tier[t] == "all_splits" and not (rec["train_compounds"] > 0 and rec["val_compounds"] > 0 and rec["test_compounds"] > 0):
            exceptions.append({"task_key": t, "rule": "C>=30 aim train,val,test", "observed": str(rec), "reason": "compound-sharing constraints/rare-task locks made greedy coverage infeasible"})
        if task_tier[t] == "train_plus_eval" and not (rec["train_compounds"] > 0 and (rec["val_compounds"] > 0 or rec["test_compounds"] > 0)):
            exceptions.append({"task_key": t, "rule": "10<=C<30 aim train plus eval", "observed": str(rec), "reason": "compound-sharing constraints/rare-task locks made greedy coverage infeasible"})
        if task_tier[t] == "train_only" and (rec["val_compounds"] > 0 or rec["test_compounds"] > 0):
            exceptions.append({"task_key": t, "rule": "C<10 train-only", "observed": str(rec), "reason": "compound group also needed by higher-coverage task"})
        cov_rows.append(rec)
    cov = pd.DataFrame(cov_rows)
    exc = pd.DataFrame(exceptions, columns=["task_key", "rule", "observed", "reason"])
    cov.to_csv(EXP / "reports" / "split_coverage.csv", index=False)
    exc.to_csv(EXP / "reports" / "split_coverage_exceptions.csv", index=False)

    # Verification.
    ver = []
    def add(check, ok, detail):
        ver.append({"check": check, "result": "PASS" if ok else "FAIL", "detail": detail})
    leaks = assignments.groupby("compound_group_key")["split"].nunique().max()
    add("compound_disjoint", leaks == 1, f"max_splits_per_compound={leaks}")
    quarantined = pd.read_csv(EXP / "reports" / "quarantined_unresolved_identity.csv")
    qset = set(quarantined.get("array_row_index", pd.Series(dtype=int)).astype(str))
    add("no_quarantined_rows_split", len(set(assignments["array_row_index"].astype(str)) & qset) == 0, f"quarantine_overlap={len(set(assignments['array_row_index'].astype(str)) & qset)}")
    eval_rows = rows[rows["split"].isin(["val", "test"])]
    doc_overlap = set(eval_rows["document_key"].dropna().astype(str)) & old_docs
    comp_overlap = set(eval_rows["compound_group_key"].dropna().astype(str)) & old_compounds
    add("no_old_holdout_doc_overlap", len(doc_overlap) == 0, f"overlap={sorted(doc_overlap)[:10]}")
    add("no_old_holdout_compound_overlap", len(comp_overlap) == 0, f"overlap_count={len(comp_overlap)}")
    add("coverage_table_written", len(cov) == len(task_to_groups), f"coverage_rows={len(cov)} tasks={len(task_to_groups)} exceptions={len(exc)}")
    pd.DataFrame(ver).to_csv(EXP / "reports" / "verification_results.csv", index=False)
    split_counts = assignments.groupby("split").agg(rows=("array_row_index", "size"), compounds=("compound_group_key", "nunique")).reset_index()
    tier_counts = pd.Series(task_tier).value_counts().rename_axis("tier").reset_index(name="tasks")
    append_summary("## Compound-Disjoint Split\n")
    append_summary("Split counts:\n" + md_table(split_counts) + "\n")
    append_summary("Coverage tiers:\n" + md_table(tier_counts) + "\n")
    append_summary(f"Coverage exceptions: {len(exc)}. Per-task metrics are reportable only with at least 10 eval compounds. This split evaluates prediction for compounds not seen in training; the old 1,176/71/70 selectivity benchmark remains frozen and separate, including its known internal overlap.\n")
    append_summary("Verification:\n" + md_table(pd.DataFrame(ver)) + "\n")
    if any(v["result"] == "FAIL" for v in ver):
        raise SystemExit(2)
    print("make_split.py PASS")


if __name__ == "__main__":
    main()
