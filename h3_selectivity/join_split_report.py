from __future__ import annotations

import pandas as pd

from selectivity_builder import OUTPUT_DIR, SPLIT_ASSIGNMENTS, ensure_output_dir


def main() -> None:
    pairs_path = OUTPUT_DIR / "delta_pic50_pairs.csv"
    pairs = pd.read_csv(pairs_path)
    split = pd.read_csv(SPLIT_ASSIGNMENTS)
    if split["document_key"].duplicated().any():
        raise RuntimeError("split_assignments.csv has duplicate document_key values")
    joined = pairs.merge(split[["document_key", "split"]], on="document_key", how="left", validate="m:1")
    missing = joined[joined["split"].isna()]
    by_class_split = joined.groupby(["class", "split"], dropna=False).agg(
        pairs=("document_key", "size"),
        documents=("document_key", "nunique"),
    ).reset_index().sort_values(["class", "split"])
    flags = []
    for cls, grp in joined.groupby("class", dropna=False):
        split_docs = grp.groupby("split")["document_key"].nunique().to_dict()
        for required in ["val", "test"]:
            if split_docs.get(required, 0) == 0:
                flags.append({"class": cls, "missing_split": required})
    flags_df = pd.DataFrame(flags)
    lines = [
        "H3 split join report",
        f"split_file={SPLIT_ASSIGNMENTS}",
        f"split_rows={len(split)}",
        f"split_documents={split['document_key'].nunique()}",
        f"pairs_total={len(pairs)}",
        f"documents_total={pairs['document_key'].nunique()}",
        f"missing_split_pairs={len(missing)}",
        f"missing_split_documents={missing['document_key'].nunique()}",
        f"missing_split_examples={sorted(missing['document_key'].dropna().unique().tolist())[:20]}",
        "",
        "Pairs and documents per class x split:",
        by_class_split.to_string(index=False),
        "",
        "Classes with zero paired documents in validation or test:",
        flags_df.to_string(index=False) if len(flags_df) else "none",
    ]
    text = "\n".join(lines) + "\n"
    out = ensure_output_dir() / "split_join_report.txt"
    out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
