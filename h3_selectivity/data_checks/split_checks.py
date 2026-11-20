from __future__ import annotations

import pandas as pd

from common import add_class, eligible_ic50, ensure_out, expected_lines, load_all, table, write_report


def leakage_view(df: pd.DataFrame, key_col: str) -> pd.DataFrame:
    train = set(df.loc[df["split"].eq("train"), key_col].dropna())
    rows = []
    for split in ["val", "test"]:
        sub = df[df["split"].eq(split)]
        shared = sub[sub[key_col].isin(train)]
        rows.append({
            "key": key_col,
            "split": split,
            "compounds": sub[key_col].nunique(),
            "also_in_train": shared[key_col].nunique(),
            "share": shared[key_col].nunique() / max(1, sub[key_col].nunique()),
            "rows_affected": len(shared),
        })
    return pd.DataFrame(rows)


def main() -> None:
    data, split, cmap, pairs = load_all()
    e = add_class(eligible_ic50(data), cmap).merge(split, on="document_key", how="left", validate="m:1")
    e["inchikey14"] = e["inchikey"].fillna("").astype(str).str[:14]
    pairs_split = pairs.merge(split, on="document_key", how="left", validate="m:1")
    train_docs = set(split.loc[split["split"].eq("train"), "document_key"])
    train_compounds = set(e.loc[e["document_key"].isin(train_docs), "resolved_compound_id"])
    pair_leak = pairs_split[(~pairs_split["document_key"].isin(train_docs)) & pairs_split["resolved_compound_id"].isin(train_compounds)]

    lines = ["H3 split and compound-leakage checks"]
    lines += expected_lines(e, split, pairs)
    lines.append(f"split_document_key_unique={not split['document_key'].duplicated().any()}")
    lines.append("")
    lines.append("ELIGIBLE_IC50 rows/docs per split:")
    lines += table(e.groupby("split", dropna=False).agg(rows=("measurement_key", "size"), compounds=("resolved_compound_id", "nunique"), documents=("document_key", "nunique")).reset_index())
    lines.append("")
    lines.append("Class potency view per split:")
    lines += table(e.groupby(["split", "class"], dropna=False).agg(rows=("measurement_key", "size"), compounds=("resolved_compound_id", "nunique"), documents=("document_key", "nunique")).reset_index(), 30)
    lines.append("")
    gt = e.groupby(["genotype_label", "split"]).document_key.nunique().unstack(fill_value=0)
    missing = gt[(gt.get("val", 0) == 0) | (gt.get("test", 0) == 0)].reset_index()
    lines.append("Genotypes with zero val or test documents:")
    lines += table(missing, 25)
    lines.append("")
    pacc = e[e["class"].eq("PACC")]
    lines.append("PACC docs/rows/source_db by split:")
    lines += table(pacc.groupby(["split", "source_db"], dropna=False).agg(rows=("measurement_key", "size"), docs=("document_key", "nunique")).reset_index())
    lines.append("")
    lines.append("Top 5 documents by rows per split:")
    for sp, sub in e.groupby("split", dropna=False):
        total = len(sub)
        top = sub.groupby("document_key").size().sort_values(ascending=False).head(5).reset_index(name="rows")
        top["share_of_split"] = top["rows"] / total
        lines.append(f"split={sp}")
        lines += table(top)
    missing_split = sorted(e.loc[e["split"].isna(), "document_key"].dropna().unique())
    lines.append(f"Eligible IC50 documents missing split count={len(missing_split)} examples={missing_split[:20]}")
    lines.append("")
    lines.append("Compound leakage overall:")
    lines += table(pd.concat([leakage_view(e, "resolved_compound_id"), leakage_view(e, "inchikey14")], ignore_index=True))
    lines.append("Pair compounds appearing in train through different document, per class:")
    lines += table(pair_leak.groupby("class").agg(pairs=("document_key", "size"), documents=("document_key", "nunique"), compounds=("resolved_compound_id", "nunique")).reset_index())
    examples = pair_leak[["resolved_compound_id", "document_key", "mutant_genotype", "class", "delta_kind"]].head(20)
    lines.append("Pair leakage examples:")
    lines += table(examples)
    write_report(ensure_out() / "split_checks_report.txt", lines)


if __name__ == "__main__":
    main()
