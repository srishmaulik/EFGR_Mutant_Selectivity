from __future__ import annotations

import pandas as pd

from common import OUT_DIR, ensure_out, key_list, load_all, table, write_report
from pair_checks import hand_check_sample, independent_pairs, source_counts


V2_PAIRS = OUT_DIR.parent.parent / "outputs/delta_pic50_pairs_v2.csv"


def main() -> None:
    data, split, cmap, _ = load_all()
    pairs = pd.read_csv(V2_PAIRS, keep_default_na=False)
    source_db, missing_keys = source_counts(pairs, data)
    by_kind = pairs.groupby(["class", "delta_kind"]).agg(pairs=("document_key", "size"), documents=("document_key", "nunique")).reset_index()
    indep = independent_pairs(data, cmap)
    indep.loc[indep["independent_delta_kind"].eq("SKIP"), "independent_delta"] = pd.NA
    merged = pairs.merge(indep[["resolved_compound_id", "document_key", "mutant_genotype", "independent_delta", "independent_delta_kind"]], on=["resolved_compound_id", "document_key", "mutant_genotype"], how="left")
    d_pipeline = pd.to_numeric(merged["delta"], errors="coerce")
    d_ind = pd.to_numeric(merged["independent_delta"], errors="coerce")
    delta_mis_mask = (d_pipeline - d_ind).abs().gt(1e-9) | (d_pipeline.isna() != d_ind.isna())
    kind_mis_mask = merged["delta_kind"].ne(merged["independent_delta_kind"])
    merged["mismatch_cause"] = [
        "missing_independent_pair" if pd.isna(k) else "delta_and_kind_diff" if dm and km else "delta_diff" if dm else "kind_diff" if km else ""
        for dm, km, k in zip(delta_mis_mask, kind_mis_mask, merged["independent_delta_kind"])
    ]
    mismatches = merged[merged["mismatch_cause"].ne("")].copy()
    hand = hand_check_sample(merged)
    raw = data.set_index("measurement_key", drop=False)
    hand_rows = []
    for _, r in hand.iterrows():
        for side_col, side in [("measurement_keys_mut", "mut"), ("measurement_keys_wt", "wt")]:
            for k in key_list(r[side_col]):
                rr = raw.loc[k] if k in raw.index else None
                hand_rows.append({
                    "pair_compound": r["resolved_compound_id"], "pair_document": r["document_key"], "mutant_genotype": r["mutant_genotype"], "class": r["class"], "delta_kind": r["delta_kind"], "side": side,
                    "measurement_key": k, "raw_found": rr is not None,
                    "relation": rr["relation"] if rr is not None else "", "value_nM": rr["value_nM"] if rr is not None else "", "primary_status": rr["primary_status"] if rr is not None else "",
                    "quarantine_hit": rr["quarantine_hit"] if rr is not None else "", "holdout_doc_overlap": rr["holdout_doc_overlap"] if rr is not None else "", "holdout_compound_overlap": rr["holdout_compound_overlap"] if rr is not None else "", "assay_format": rr["assay_format"] if rr is not None else "",
                    "pipeline_pIC50_mut": r["pIC50_mut"], "pipeline_pIC50_wt": r["pIC50_wt"], "pipeline_delta": r["delta"], "independent_delta": r["independent_delta"],
                })
    pd.DataFrame(hand_rows).to_csv(ensure_out() / "pair_hand_check_v2.csv", index=False)
    lines = [
        "H3 pair-quality and independent re-check V2",
        "Independent side precedence: exact eligible sides win; censored rows ignored when exact exists. Otherwise censored sides are used. If both > and < censored rows exist on a side, pair is SKIP.",
        "Independent bounds: '>' uses largest IC50 value -> smallest pIC50 upper bound; '<' uses smallest IC50 value -> largest pIC50 lower bound.",
        "Pairs/documents per class x delta_kind:",
    ]
    lines += table(by_kind, 30)
    lines.append("Source_db counts behind pair measurement keys: " + str(source_db))
    lines.append(f"missing_measurement_keys_count={len(missing_keys)} examples={missing_keys[:20]}")
    lines.append(f"independent_delta_mismatches={int(delta_mis_mask.sum())} independent_delta_kind_mismatches={int(kind_mis_mask.sum())} total_mismatches={len(mismatches)}")
    lines.append("Mismatch causes:")
    lines += table(mismatches["mismatch_cause"].value_counts().reset_index().rename(columns={"index": "cause", "mismatch_cause": "rows"}), 20)
    lines.append("Mismatch examples:")
    if len(mismatches):
        lines += table(mismatches[["resolved_compound_id", "document_key", "mutant_genotype", "delta_kind", "independent_delta_kind", "delta", "independent_delta", "mismatch_cause"]], 20)
    else:
        lines.append("none")
    write_report(ensure_out() / "pair_checks_v2_report.txt", lines)


if __name__ == "__main__":
    main()
