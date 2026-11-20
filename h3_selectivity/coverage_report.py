from __future__ import annotations

import pandas as pd

from selectivity_builder import (
    ACTIVE_MEASUREMENTS,
    CLASS_MAP,
    SPLIT_ASSIGNMENTS,
    REPO_ROOT,
    build_delta_pairs,
    eligible_exact_ic50,
    ensure_output_dir,
    load_class_map,
    load_measurements,
    verify_measurement_copies,
)


def table(df: pd.DataFrame) -> str:
    return df.to_string(index=False) if len(df) else "none"


def main() -> None:
    hashes = verify_measurement_copies()
    df = load_measurements(ACTIVE_MEASUREMENTS)
    class_map = load_class_map(CLASS_MAP)
    split = pd.read_csv(SPLIT_ASSIGNMENTS)
    if split["document_key"].duplicated().any():
        raise RuntimeError("split_assignments.csv has duplicate document_key values")

    eligible = df[df["primary_status"].eq("eligible")].copy()
    exact = eligible_exact_ic50(df).merge(class_map[["genotype_label", "class"]], on="genotype_label", how="left", validate="m:1")
    pairs = build_delta_pairs(df, class_map)

    wt_docs = set(exact.loc[exact["genotype_label"].eq("WT"), "document_key"].dropna())
    mut_docs = set(exact.loc[exact["genotype_label"].ne("WT"), "document_key"].dropna())
    mapped_mut = exact[(exact["genotype_label"].ne("WT")) & exact["class"].fillna("").astype(str).str.strip().ne("")]
    mapped_mut_docs = set(mapped_mut["document_key"].dropna())
    missing_split_docs = sorted(set(exact["document_key"].dropna()) - set(split["document_key"].dropna()))

    class_summary = exact.groupby("class", dropna=False).agg(
        rows=("measurement_key", "size"),
        compounds=("resolved_compound_id", "nunique"),
        documents=("document_key", "nunique"),
        genotypes=("genotype_label", "nunique"),
    ).reset_index().sort_values("rows", ascending=False)
    genotype_summary = exact.groupby(["genotype_label", "class"], dropna=False).agg(
        rows=("measurement_key", "size"),
        compounds=("resolved_compound_id", "nunique"),
        documents=("document_key", "nunique"),
    ).reset_index().sort_values("rows", ascending=False)
    triple_summary = pairs[pairs["delta_kind"].eq("EXACT")].groupby("class", dropna=False).agg(
        triples=("document_key", "size"),
        compounds=("resolved_compound_id", "nunique"),
        documents=("document_key", "nunique"),
        genotypes=("mutant_genotype", "nunique"),
    ).reset_index().sort_values("triples", ascending=False)
    any_kind_docs = pairs.groupby("class", dropna=False).agg(
        pairs_any_kind=("document_key", "size"),
        documents_any_kind=("document_key", "nunique"),
    ).reset_index().sort_values("pairs_any_kind", ascending=False)

    readme = (REPO_ROOT / "README.md").read_text(errors="replace")
    split_note = "README says h1_real_data/ is the document-grouped train/val/test split built on the active dataset."
    if "h1_real_data" not in readme:
        split_note = "README did not document h1_real_data split filter."

    lines = [
        "H3 coverage report",
        f"active_measurements={hashes['active_path']}",
        f"active_sha256={hashes['active_sha256']}",
        f"reference_measurements={hashes['reference_path']}",
        f"reference_sha256={hashes['reference_sha256']}",
        f"measurement_shape={df.shape[0]} rows x {df.shape[1]} columns",
        f"eligible_total={len(eligible)}",
        f"eligible_by_endpoint={eligible['endpoint'].value_counts().to_dict()}",
        f"eligible_ic50_drop_ambiguous={len(exact)}",
        f"eligible_ic50_documents={exact['document_key'].nunique()}",
        f"eligible_ic50_compounds={exact['resolved_compound_id'].nunique()}",
        f"split_file={SPLIT_ASSIGNMENTS}",
        f"split_rows={len(split)}",
        f"split_documents={split['document_key'].nunique()}",
        f"split_filter_note={split_note}",
        f"eligible_ic50_documents_missing_split={len(missing_split_docs)}",
        f"missing_split_examples={missing_split_docs[:20]}",
        "",
        "Definition A: documents with both WT and any mutant eligible exact IC50 rows.",
        f"definition_A_documents={len(wt_docs & mut_docs)}",
        "Definition B: documents with WT and class-mapped mutant EXACT delta triples.",
        f"definition_B_documents={pairs[pairs['delta_kind'].eq('EXACT')]['document_key'].nunique()}",
        "Definition C: documents with at least one class-mapped pair of ANY delta_kind.",
        f"definition_C_documents_any_delta_kind={pairs['document_key'].nunique()}",
        "",
        "Rows/compounds/documents by class:",
        table(class_summary),
        "",
        "Rows/compounds/documents by genotype:",
        table(genotype_summary),
        "",
        "EXACT triple coverage by class:",
        table(triple_summary),
        "",
        "Any-delta-kind pair coverage by class:",
        table(any_kind_docs),
    ]
    text = "\n".join(lines) + "\n"
    out = ensure_output_dir() / "coverage_report.txt"
    out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
