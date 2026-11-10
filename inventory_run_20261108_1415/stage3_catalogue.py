#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pandas as pd


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def records(df: pd.DataFrame, group_cols: list[str], name: str) -> list[dict]:
    if df.empty or any(c not in df.columns for c in group_cols):
        return []
    out = df.groupby(group_cols, dropna=False).size().reset_index(name=name)
    return out.to_dict(orient="records")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    run = Path(args.run_dir).resolve()
    audit = run / "audit"
    catalogue = run / "catalogue"

    eligible = read_csv(catalogue / "measurements_eligible.csv")
    pending = read_csv(catalogue / "measurements_pending.csv")
    pairs = read_csv(catalogue / "delta_pair_candidates.csv")
    pending_pairs = read_csv(audit / "delta_pair_candidates_pending.csv")

    counts = {
        "eligible_measurements_total": int(len(eligible)),
        "pending_measurements_total": int(len(pending)),
        "eligible_by_endpoint_source": records(eligible, ["endpoint_class", "source_pool"], "rows"),
        "pending_by_endpoint_source": records(pending, ["endpoint_class", "source_pool"], "rows"),
        "eligible_per_genotype_endpoint": records(eligible, ["genotype", "endpoint_class"], "rows"),
        "eligible_unique_inchikeys": int(eligible["inchikey"].nunique()) if "inchikey" in eligible.columns else 0,
        "qualified_delta_pair_candidates_total": int(len(pairs[pairs.get("is_original", False).astype(str).str.lower().ne("true")])) if not pairs.empty and "is_original" in pairs.columns else 0,
        "original_pair_candidates_total": int(len(pairs[pairs.get("is_original", False).astype(str).str.lower().eq("true")])) if not pairs.empty and "is_original" in pairs.columns else int(len(pairs)),
        "pending_delta_pair_candidates_total": int(len(pending_pairs)),
        "exactness_counts": eligible["exactness_status"].value_counts(dropna=False).to_dict() if "exactness_status" in eligible.columns else {},
        "genotype_confidence_counts": eligible["genotype_confidence"].value_counts(dropna=False).to_dict() if "genotype_confidence" in eligible.columns else {},
        "overlap_counts": {
            "doc_in_old_heldout": eligible["doc_in_old_heldout"].value_counts(dropna=False).to_dict() if "doc_in_old_heldout" in eligible.columns else {},
            "mol_in_old_heldout": eligible["mol_in_old_heldout"].value_counts(dropna=False).to_dict() if "mol_in_old_heldout" in eligible.columns else {},
            "pair_in_old_heldout": eligible["pair_in_old_heldout"].value_counts(dropna=False).to_dict() if "pair_in_old_heldout" in eligible.columns else {},
            "scaffold_in_old_heldout": eligible["scaffold_in_old_heldout"].value_counts(dropna=False).to_dict() if "scaffold_in_old_heldout" in eligible.columns else {},
        },
    }
    (catalogue / "catalogue_counts.json").write_text(json.dumps(counts, indent=2, sort_keys=True, default=str))

    rows = []
    for item in counts["eligible_by_endpoint_source"]:
        item = dict(item)
        item["status"] = "eligible"
        rows.append(item)
    for item in counts["pending_by_endpoint_source"]:
        item = dict(item)
        item["status"] = "pending"
        rows.append(item)
    pd.DataFrame(rows).to_csv(catalogue / "catalogue_endpoint_summary.csv", index=False)

    print("Catalogue counts")
    print(json.dumps(counts, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
