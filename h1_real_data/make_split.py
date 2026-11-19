"""
Builds a document-grouped train/val/test split over the 10,906-row
eligible subset of measurements_genotype_named.csv (via
mgn_eligible_fingerprints.npz).

Why document-grouped: the frozen 135-task split only grouped by
compound, not by document/paper. That let the same paper's rows land
in both train and test, which can leak information (same assay
conditions, same paper's reporting conventions). Grouping by
document_key fixes that -- every row from one paper goes entirely
into one split.

Approach: assign whole documents to train/val/test using a greedy
bin-packing by row count (largest documents first, each one assigned
to whichever split is furthest below its target share). This isn't
randomized -- it's deterministic and reproducible, and it tends to
hit the 80/10/10 target more exactly than random assignment would at
this scale (349 documents).

Output: split_assignments.csv with columns:
    document_key, split, n_rows
and a second file, row_splits.csv, with:
    measurement_key, document_key, split, task_key, genotype_label
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FP_FILE = HERE / "mgn_eligible_fingerprints.npz"
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.8, 0.1, 0.1


def main():
    if not FP_FILE.exists():
        print(f"Missing {FP_FILE}. Run compute_fingerprints.py first.", file=sys.stderr)
        sys.exit(1)

    d = np.load(FP_FILE, allow_pickle=True)
    doc_keys = d["document_key"]
    measurement_keys = d["measurement_key"]
    task_keys = d["task_key"]
    genotype_labels = d["genotype_label"]
    n_rows = len(doc_keys)

    # Count rows per document.
    doc_row_count = defaultdict(int)
    for dk in doc_keys:
        doc_row_count[dk] += 1

    targets = {
        "train": TRAIN_FRAC * n_rows,
        "val": VAL_FRAC * n_rows,
        "test": TEST_FRAC * n_rows,
    }
    assigned = {"train": 0, "val": 0, "test": 0}
    doc_split = {}

    # Largest documents first -- placing big ones first and letting small
    # ones fill gaps gets closer to the target split sizes.
    docs_sorted = sorted(doc_row_count.items(), key=lambda kv: -kv[1])
    for dk, cnt in docs_sorted:
        # Assign to whichever split is furthest below its target (in rows).
        deficits = {s: targets[s] - assigned[s] for s in targets}
        best_split = max(deficits, key=deficits.get)
        doc_split[dk] = best_split
        assigned[best_split] += cnt

    print("Document-grouped split sizes (rows):")
    for s in ("train", "val", "test"):
        pct = 100.0 * assigned[s] / n_rows
        print(f"  {s}: {assigned[s]} rows ({pct:.1f}%)")
    print(f"  total: {n_rows} rows, {len(doc_row_count)} documents")

    # Per-task-key coverage check: flag any task that is missing from a split
    # entirely, since that task can't be evaluated there.
    task_split_counts = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for dk, tk in zip(doc_keys, task_keys):
        task_split_counts[tk][doc_split[dk]] += 1

    missing_from_val_or_test = []
    for tk, counts in task_split_counts.items():
        if counts["val"] == 0 or counts["test"] == 0:
            missing_from_val_or_test.append((tk, counts))

    print(f"\n{len(task_split_counts)} distinct task_keys total.")
    print(
        f"{len(missing_from_val_or_test)} task_keys have zero rows in val "
        "and/or test (can't be evaluated there -- expected for rare "
        "genotype/endpoint combos with very few measurements):"
    )
    for tk, counts in sorted(missing_from_val_or_test, key=lambda x: -sum(x[1].values()))[:15]:
        print(f"  {tk}: train={counts['train']} val={counts['val']} test={counts['test']}")
    if len(missing_from_val_or_test) > 15:
        print(f"  ... and {len(missing_from_val_or_test) - 15} more")

    # Write outputs.
    with open(HERE / "split_assignments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["document_key", "split", "n_rows"])
        for dk, split in sorted(doc_split.items()):
            w.writerow([dk, split, doc_row_count[dk]])

    with open(HERE / "row_splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measurement_key", "document_key", "split", "task_key", "genotype_label"])
        for mk, dk, tk, gl in zip(measurement_keys, doc_keys, task_keys, genotype_labels):
            w.writerow([mk, dk, doc_split[dk], tk, gl])

    print(f"\nWrote split_assignments.csv ({len(doc_split)} documents)")
    print(f"Wrote row_splits.csv ({n_rows} rows)")


if __name__ == "__main__":
    main()
