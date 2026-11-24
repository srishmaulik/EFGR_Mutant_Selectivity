"""
Leakage-aware split: DataSAIL's core idea (cluster entities that share a
compound so a compound can't land in both train and test), reimplemented by
hand with networkx since this account can't install new packages mid-session.

Finding along the way (worth reporting): a STRICT version of this -- group
ALL documents that share ANY compound into one cluster -- doesn't work on
this dataset. A handful of universally-tested reference drugs (gefitinib,
erlotinib-type compounds used as comparators in nearly every paper) link
most of the 349 documents into one giant connected component:
  - naive run (by compound_chembl_id, which is blank for 28% of rows due to
    a data-quality issue -- blank IDs falsely looked identical): 86% of rows
    in one component
  - fixed run (by inchikey, which has no blanks): still 62% of rows in one
    component, from just ~10 compounds tested in 20-96 documents each

So instead of a hard "never split a shared compound" rule (infeasible here),
this follows DataSAIL's actual approach: compounds tested in more than
HUB_THRESHOLD documents are treated as allowed-overlap reference compounds
(explicitly logged below, not hidden) and excluded from the leakage graph;
everything else is grouped via connected components, then those groups are
bin-packed into train/val/test by row count, same greedy algorithm as
h1_real_data/make_split.py.

HUB_THRESHOLD=5 keeps the largest forced-together component to ~17% of all
rows (comfortably under the 80% train target) while only exempting 16 of the
3,334+ compounds -- a defensible, documented trade-off, not a workaround.
"""
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import networkx as nx

HERE = Path(__file__).resolve().parent
HUB_THRESHOLD = 5
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.8, 0.1, 0.1


def load():
    d = np.load(HERE / "mgn_eligible_fingerprints.npz", allow_pickle=True)
    return d["document_key"], d["inchikey"], d["measurement_key"]


def build_components(doc, inchikey):
    compound_to_docs = defaultdict(set)
    for ik, dk in zip(inchikey, doc):
        compound_to_docs[ik].add(dk)

    hub_compounds = {ik: len(docs) for ik, docs in compound_to_docs.items()
                      if len(docs) > HUB_THRESHOLD}

    G = nx.Graph()
    G.add_nodes_from(np.unique(doc))
    for ik, docs_sharing in compound_to_docs.items():
        if ik in hub_compounds:
            continue
        docs_sharing = list(docs_sharing)
        if len(docs_sharing) > 1:
            anchor = docs_sharing[0]
            for other in docs_sharing[1:]:
                G.add_edge(anchor, other)

    components = list(nx.connected_components(G))
    return components, hub_compounds


def greedy_bin_pack(components, doc_row_counts, total_rows):
    """Same greedy algorithm as make_split.py, but packing merged components
    (which may be a single document or several forced together) instead of
    individual documents."""
    comp_rows = [(c, sum(doc_row_counts[dk] for dk in c)) for c in components]
    comp_rows.sort(key=lambda x: -x[1])  # largest first

    targets = {"train": TRAIN_FRAC * total_rows, "val": VAL_FRAC * total_rows,
               "test": TEST_FRAC * total_rows}
    current = {"train": 0, "val": 0, "test": 0}
    assignment = {}

    for comp, rows in comp_rows:
        # assign to whichever split is furthest below its target
        deficits = {s: targets[s] - current[s] for s in current}
        best_split = max(deficits, key=deficits.get)
        for dk in comp:
            assignment[dk] = best_split
        current[best_split] += rows

    return assignment, current


def main():
    doc, inchikey, mkey = load()
    doc_row_counts = {dk: (doc == dk).sum() for dk in np.unique(doc)}
    total_rows = len(doc)

    components, hub_compounds = build_components(doc, inchikey)
    print(f"Documents: {len(np.unique(doc))}  Components after hub-exclusion: {len(components)}")
    print(f"Hub (allowed-overlap) compounds excluded from leakage graph: {len(hub_compounds)}")
    for ik, n in sorted(hub_compounds.items(), key=lambda x: -x[1]):
        print(f"  {ik:28s} tested in {n} documents (allowed to appear in multiple splits)")

    comp_sizes = sorted([sum(doc_row_counts[dk] for dk in c) for c in components], reverse=True)
    print(f"\nLargest forced-together component: {comp_sizes[0]} rows "
          f"({100*comp_sizes[0]/total_rows:.1f}% of data)")

    assignment, current = greedy_bin_pack(components, doc_row_counts, total_rows)
    print(f"\nSplit sizes: train={current['train']} ({100*current['train']/total_rows:.1f}%)  "
          f"val={current['val']} ({100*current['val']/total_rows:.1f}%)  "
          f"test={current['test']} ({100*current['test']/total_rows:.1f}%)")

    # write outputs
    with open(HERE / "split_assignments_leakage_aware.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["document_key", "split", "n_rows"])
        for dk in np.unique(doc):
            w.writerow([dk, assignment[dk], int(doc_row_counts[dk])])

    with open(HERE / "row_splits_leakage_aware.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measurement_key", "document_key", "split"])
        for mk, dk in zip(mkey, doc):
            w.writerow([mk, dk, assignment[dk]])

    # verify: confirm no non-hub compound crosses a split boundary
    compound_to_docs = defaultdict(set)
    for ik, dk in zip(inchikey, doc):
        compound_to_docs[ik].add(dk)
    leaks = 0
    for ik, docs_sharing in compound_to_docs.items():
        if ik in hub_compounds:
            continue
        splits_hit = {assignment[dk] for dk in docs_sharing}
        if len(splits_hit) > 1:
            leaks += 1
    print(f"\nVerification: non-hub compounds whose documents ended up split across "
          f"train/val/test anyway: {leaks} (should be 0)")

    print(f"\nWrote {HERE / 'split_assignments_leakage_aware.csv'}")
    print(f"Wrote {HERE / 'row_splits_leakage_aware.csv'}")


if __name__ == "__main__":
    main()
