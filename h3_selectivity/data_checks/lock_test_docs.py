from __future__ import annotations

import hashlib

import pandas as pd

from common import add_class, eligible_ic50, ensure_out, load_all, write_report


def main() -> None:
    data, split, cmap, pairs = load_all()
    e = add_class(eligible_ic50(data), cmap)
    test_docs = split[split["split"].eq("test")][["document_key"]].copy()
    rows = []
    for doc in sorted(test_docs["document_key"]):
        sub = e[e["document_key"].eq(doc)]
        pp = pairs[pairs["document_key"].eq(doc)]
        comp = ";".join(f"{k}:{v}" for k, v in sub["class"].fillna("").astype(str).value_counts().sort_index().items())
        rows.append({"document_key": doc, "n_eligible_ic50_rows": len(sub), "n_pairs": len(pp), "class_composition": comp})
    out_dir = ensure_out()
    out = out_dir / "test_documents_snapshot.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    lines = ["H3 locked test document snapshot", "This is a snapshot, not a decision; the split was not changed.", f"test_documents={len(rows)}", f"snapshot_sha256={h}"]
    write_report(out_dir / "lock_test_docs_report.txt", lines)


if __name__ == "__main__":
    main()
