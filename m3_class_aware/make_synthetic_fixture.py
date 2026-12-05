#!/usr/bin/env python3
"""
make_synthetic_fixture.py (M3) - extends m1_baseline's synthetic fixture with
genotype-bearing task_keys and a tiny fake catalog, so class_mapper.py and
train_class_aware.py can be run and checked end-to-end before the real
task_manifest/catalog files are both available.

Produces everything m1_baseline's fixture does (mtl_training_matrices.npz,
row_manifest.csv, task_manifest.csv, split_assignments.csv) PLUS:
  <out>/synthetic_st4_catalog.csv - a tiny fake Robichaux catalog, same
      columns load_catalog() expects.

Task keys follow 'MUTANT|<genotype>|IC50|biochemical', matching the one
piece of real evidence we have about the naming convention (see
class_mapper.py's docstring). One task per CLASS_BUCKETS entry (minus
Other_Unresolved, which gets its own deliberately-unmatched genotype) plus
one deliberately excluded ambiguous-panel task.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m1_baseline"))
from data_loader import EXCLUDED_TASK  # noqa: E402

# genotype -> (paper_class, paper_subdivision) for the fake catalog.
# WT_reference/C797S_only are handled by class_mapper's sentinel check and
# deliberately NOT put in the catalog (matches the real situation: these
# aren't in Robichaux's ST4 at all).
FAKE_CATALOG_ENTRIES = [
    ("L858R", "Classical-Like", ""),
    ("G719A S768I", "PACC", ""),
    ("A767_V769dupASV", "Ex20ins", "Near-loop"),
    ("H773_V774insNPH", "Ex20ins", "Far-loop"),
    ("T790M L858R", "T790M-like", "3S"),
    ("T790M C797S L858R", "T790M-like", "3R"),
]
# genotype -> expected class bucket, task order matches TASK_GENOTYPES below
TASK_GENOTYPES = [
    "L858R",                  # -> Classical-Like
    "G719A S768I",             # -> PACC
    "A767_V769dupASV",        # -> Ex20ins_NearLoop
    "H773_V774insNPH",        # -> Ex20ins_FarLoop
    "T790M L858R",             # -> T790Mlike_3S
    "T790M C797S L858R",       # -> T790Mlike_3R
    "C797S",                   # -> C797S_only (sentinel, not in catalog)
    "WT",                       # -> WT_reference (sentinel, not in catalog)
    "Q1492Z_NOT_IN_CATALOG",   # -> Other_Unresolved (genuinely unknown)
]


def write_fake_catalog(path: Path):
    columns = ["row_id", "st4_column", "genotype_printed", "genotype_printed_lines",
               "genotype_normalized", "genotype_key", "paper_class", "paper_subdivision",
               "cell_top", "cell_bottom", "parse_note", "source"]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for i, (genotype, cls, sub) in enumerate(FAKE_CATALOG_ENTRIES):
            key = "|".join(sorted(p.upper() for p in genotype.split(" ") if p))
            writer.writerow({
                "row_id": f"FAKE-{i:03d}", "st4_column": f"{cls} Mutations",
                "genotype_printed": genotype, "genotype_printed_lines": genotype,
                "genotype_normalized": genotype, "genotype_key": key,
                "paper_class": cls, "paper_subdivision": sub,
                "cell_top": "", "cell_bottom": "", "parse_note": "", "source": "synthetic fixture",
            })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-train-per-task", type=int, default=40)
    parser.add_argument("--n-val-per-task", type=int, default=6)
    parser.add_argument("--n-test-per-task", type=int, default=6)
    parser.add_argument("--n-excluded-rows", type=int, default=15)
    parser.add_argument("--fp-dim", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    write_fake_catalog(out / "synthetic_st4_catalog.csv")

    n_tasks = len(TASK_GENOTYPES)
    task_keys = np.array([f"MUTANT|{g}|IC50|biochemical" for g in TASK_GENOTYPES] + [EXCLUDED_TASK])
    n_all_tasks = n_tasks + 1

    n_per_task = args.n_train_per_task + args.n_val_per_task + args.n_test_per_task
    n_split_rows = n_per_task * n_tasks
    n_rows = n_split_rows + args.n_excluded_rows

    task_assignment = np.empty(n_rows, dtype=np.int64)
    for t in range(n_tasks):
        task_assignment[t * n_per_task:(t + 1) * n_per_task] = t
    task_assignment[n_split_rows:] = n_tasks  # excluded task

    X = rng.normal(size=(n_rows, args.fp_dim)).astype(np.float32)
    true_w = rng.normal(size=(n_all_tasks, args.fp_dim)).astype(np.float32) * 0.01
    Y = np.zeros((n_rows, n_all_tasks), dtype=np.float32)
    M = np.zeros((n_rows, n_all_tasks), dtype=np.float32)
    for r in range(n_rows):
        t = task_assignment[r]
        Y[r, t] = X[r] @ true_w[t] + rng.normal(scale=0.1)
        M[r, t] = 1.0
    assert np.all(M.sum(axis=1) == 1)

    split = np.empty(n_rows, dtype=object)
    for t in range(n_tasks):
        lo = t * n_per_task
        labels = (["train"] * args.n_train_per_task + ["val"] * args.n_val_per_task
                  + ["test"] * args.n_test_per_task)
        rng.shuffle(labels)
        split[lo:lo + n_per_task] = labels
    split[n_split_rows:] = "EXCLUDED"

    row_ids = np.array([f"row_{i:05d}" for i in range(n_rows)])

    np.savez(out / "mtl_training_matrices.npz", X=X, Y=Y, M=M, task_keys=task_keys)

    pd.DataFrame({
        "row_id": row_ids, "array_row_index": np.arange(n_rows),
        "task_key": task_keys[task_assignment],
    }).to_csv(out / "row_manifest.csv", index=False)

    pd.DataFrame({
        "task_key": task_keys, "task_index": np.arange(n_all_tasks),
    }).to_csv(out / "task_manifest.csv", index=False)

    keep = split != "EXCLUDED"
    pd.DataFrame({
        "row_id": row_ids[keep], "array_row_index": np.arange(n_rows)[keep],
        "task_key": task_keys[task_assignment[keep]], "split": split[keep],
    }).to_csv(out / "split_assignments.csv", index=False)

    print(f"Wrote M3 synthetic fixture to {out}")
    print(f"  {n_tasks} retained tasks (genotypes: {TASK_GENOTYPES}) + 1 excluded")
    print(f"  {n_split_rows} split rows + {args.n_excluded_rows} excluded-task rows")
    print(f"  fake catalog: {out / 'synthetic_st4_catalog.csv'}")


if __name__ == "__main__":
    main()
