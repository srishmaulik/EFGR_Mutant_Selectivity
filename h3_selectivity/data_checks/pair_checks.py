from __future__ import annotations

import numpy as np
import pandas as pd

from common import FLAGS, add_class, eligible_ic50, ensure_out, key_list, load_all, no_flags, table, write_report, evenly_spaced_indices


def side_table(data: pd.DataFrame) -> pd.DataFrame:
    exact = eligible_ic50(data)
    exact_side = exact.groupby(["resolved_compound_id", "genotype_label", "document_key"], dropna=False).agg(
        status=("primary_status", lambda s: "EXACT"),
        pIC50=("pIC50", "median"),
        raw_keys=("measurement_key", lambda s: "|".join(sorted(map(str, s)))),
    ).reset_index()
    cen = data[data["endpoint"].eq("IC50") & data["primary_status"].eq("censored") & data["relation"].isin([">", "<"]) & no_flags(data)].copy()
    cen["value_nM_num"] = pd.to_numeric(cen["value_nM"], errors="coerce")
    cen = cen[cen["value_nM_num"].gt(0)]
    rows = []
    exact_keys = set(zip(exact_side.resolved_compound_id, exact_side.genotype_label, exact_side.document_key))
    for key, sub in cen.groupby(["resolved_compound_id", "genotype_label", "document_key"], dropna=False):
        if key in exact_keys:
            continue
        rels = set(sub["relation"])
        if rels == {">"}:
            v = sub["value_nM_num"].max()
            status = "GT"
        elif rels == {"<"}:
            v = sub["value_nM_num"].min()
            status = "LT"
        else:
            v = np.nan
            status = "MIXED_CENSORED"
        rows.append({
            "resolved_compound_id": key[0], "genotype_label": key[1], "document_key": key[2],
            "status": status, "pIC50": 9 - np.log10(v) if pd.notna(v) else np.nan,
            "raw_keys": "|".join(sorted(map(str, sub["measurement_key"])))
        })
    return pd.concat([exact_side, pd.DataFrame(rows)], ignore_index=True, sort=False)


def kind(mut_status: str, wt_status: str) -> str:
    if mut_status == "EXACT" and wt_status == "EXACT":
        return "EXACT"
    if (wt_status == "GT" and mut_status == "EXACT") or (mut_status == "LT" and wt_status == "EXACT"):
        return "LOWER_BOUND_ON_SELECTIVITY"
    if (wt_status == "LT" and mut_status == "EXACT") or (mut_status == "GT" and wt_status == "EXACT"):
        return "UPPER_BOUND_ON_SELECTIVITY"
    return "SKIP"


def independent_pairs(data: pd.DataFrame, cmap: pd.DataFrame) -> pd.DataFrame:
    sides = side_table(data)
    wt = sides[sides["genotype_label"].eq("WT")]
    mut = sides[~sides["genotype_label"].eq("WT")].merge(cmap[["genotype_label", "class"]], on="genotype_label", how="left")
    mut = mut[mut["class"].fillna("").astype(str).str.strip().ne("")]
    out = mut.merge(wt, on=["resolved_compound_id", "document_key"], suffixes=("_mut", "_wt"))
    out["independent_delta"] = out["pIC50_mut"] - out["pIC50_wt"]
    out["independent_delta_kind"] = [kind(m, w) for m, w in zip(out["status_mut"], out["status_wt"])]
    return out.rename(columns={"genotype_label_mut": "mutant_genotype"})


def source_counts(pairs: pd.DataFrame, data: pd.DataFrame) -> tuple[dict, list[str]]:
    src = dict(zip(data["measurement_key"].astype(str), data["source_db"].astype(str)))
    counts = {}
    missing = []
    for col in ["measurement_keys_mut", "measurement_keys_wt"]:
        for value in pairs[col]:
            for k in key_list(value):
                if k in src:
                    counts[src[k]] = counts.get(src[k], 0) + 1
                else:
                    missing.append(k)
    return counts, sorted(set(missing))


def hand_check_sample(pairs: pd.DataFrame) -> pd.DataFrame:
    samples = []
    for _, sub in pairs.sort_values(["class", "delta_kind", "document_key", "resolved_compound_id"]).groupby(["class", "delta_kind"], dropna=False):
        idx = evenly_spaced_indices(len(sub), min(max(2, 36 // max(1, pairs.groupby(["class", "delta_kind"]).ngroups)), len(sub)))
        samples.append(sub.iloc[idx])
    return pd.concat(samples).drop_duplicates(subset=["resolved_compound_id", "document_key", "mutant_genotype", "delta_kind"]).head(36)


def main() -> None:
    data, split, cmap, pairs = load_all()
    source_db, missing_keys = source_counts(pairs, data)
    by_kind = pairs.groupby(["class", "delta_kind"]).agg(pairs=("document_key", "size"), documents=("document_key", "nunique")).reset_index()
    assay = pairs.groupby(["class", "delta_kind", "assay_format_mut", "assay_format_wt"]).size().reset_index(name="pairs").sort_values("pairs", ascending=False)
    per_doc = pairs.groupby(["class", "document_key"]).size().reset_index(name="pairs")
    exact = pairs[pairs["delta_kind"].eq("EXACT")]
    top_share = exact.groupby(["class", "document_key"]).size().reset_index(name="pairs").sort_values(["class", "pairs"], ascending=[True, False])
    indep = independent_pairs(data, cmap)
    merged = pairs.merge(indep[["resolved_compound_id", "document_key", "mutant_genotype", "independent_delta", "independent_delta_kind"]], on=["resolved_compound_id", "document_key", "mutant_genotype"], how="left")
    delta_mis = merged[pd.to_numeric(merged["delta"], errors="coerce").sub(pd.to_numeric(merged["independent_delta"], errors="coerce")).abs().gt(1e-9)]
    kind_mis = merged[merged["delta_kind"].ne(merged["independent_delta_kind"])]
    no_split_docs = set(pairs[~pairs["document_key"].isin(set(split["document_key"]))]["document_key"])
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
    pd.DataFrame(hand_rows).to_csv(ensure_out() / "pair_hand_check.csv", index=False)
    lines = [
        "H3 pair-quality and independent re-check",
        "Independent side precedence: exact eligible sides win; censored rows ignored when exact exists. Otherwise censored sides are used. If both > and < censored rows exist on a side, pair is SKIP.",
        "Independent bounds: '>' uses largest IC50 value -> smallest pIC50 upper bound; '<' uses smallest IC50 value -> largest pIC50 lower bound.",
        "Pairs/documents per class x delta_kind:",
    ]
    lines += table(by_kind, 30)
    lines.append("Source_db counts behind pair measurement keys: " + str(source_db))
    lines.append(f"missing_measurement_keys_count={len(missing_keys)} examples={missing_keys[:20]}")
    lines.append("Top assay_format combinations:")
    lines += table(assay, 20)
    lines.append("Pairs per document by class:")
    lines += table(per_doc.groupby("class").agg(median=("pairs", "median"), max=("pairs", "max"), documents=("document_key", "nunique")).reset_index())
    lines.append("Top 5 exact documents per class:")
    lines += table(top_share.groupby("class").head(5), 30)
    lines.append(f"No-split documents={sorted(no_split_docs)}")
    lines += table(pairs[pairs["document_key"].isin(no_split_docs)][["resolved_compound_id", "document_key", "class", "delta_kind"]], 20)
    lines.append(f"independent_delta_mismatches={len(delta_mis)} independent_delta_kind_mismatches={len(kind_mis)}")
    lines.append("Mismatch examples:")
    lines += table(pd.concat([delta_mis, kind_mis]).drop_duplicates().head(20)[["resolved_compound_id", "document_key", "mutant_genotype", "delta_kind", "independent_delta_kind", "delta", "independent_delta"]], 20)
    write_report(ensure_out() / "pair_checks_report.txt", lines)


if __name__ == "__main__":
    main()
