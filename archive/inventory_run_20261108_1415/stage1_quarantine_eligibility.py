#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


QUARANTINE_IDS = {
    "18060504", "18060505", "18060532", "18060536", "18060537", "18060538", "18060567", "18060587",
    "18060591", "18060594", "18060600", "18060614", "18060622", "18060628", "18060629", "18060631",
    "18060632", "18060634", "18060635", "18060658", "18060662", "18060664", "18060665", "18060687",
    "18060693", "18060699", "18060724", "18060725", "18060728", "18060739", "18060741", "18060775",
}

POOL_TO_ENDPOINT = {
    "POOL_A": "biochem_ic50_exact",
    "POOL_B": "cellular_ic50_exact",
    "POOL_C": "biochem_ic50_censored",
    "POOL_D": "ki_exact",
    "POOL_E": "kd_exact",
    "POOL_F": "unspecified_ic50_exact",
}

OUTPUT_COLUMNS = [
    "row_uid", "source_file", "source_pool", "activity_id", "molecule_chembl_id", "canonical_smiles",
    "endpoint_class", "relation", "standard_value", "standard_units", "pchembl_value", "genotype",
    "genotype_confidence", "context", "assay_chembl_id", "assay_type", "bao_label", "assay_description",
    "document_chembl_id", "tier", "mol_in_vt", "exactness_status", "quarantine_status", "eligibility_status",
    "eligibility_reason", "data_validity_comment", "potential_duplicate",
]


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", **kwargs)


def rel(path: Path, root: Path) -> str:
    return str(path.resolve().relative_to(root.resolve()))


def string_id(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return text


def is_missing(value) -> bool:
    return pd.isna(value) or str(value).strip() == ""


def smiles_ok(value) -> bool:
    if is_missing(value):
        return False
    return Chem.MolFromSmiles(str(value)) is not None


def canonical_inchikey(value) -> tuple[str, str, str]:
    mol = Chem.MolFromSmiles(str(value)) if not is_missing(value) else None
    if mol is None:
        return "", "", "smiles_parse_failed"
    return Chem.MolToSmiles(mol, isomericSmiles=True), Chem.MolToInchiKey(mol), ""


def exactness(relation) -> str:
    r = str(relation).strip() if not pd.isna(relation) else ""
    if r == "=":
        return "exact"
    if r in {"<", ">", "<=", ">="}:
        return "censored"
    return "approximate/unknown"


def audit_status_map(tierb_paths: list[Path]) -> dict[str, str]:
    status = {}
    for path in tierb_paths:
        df = read_csv(path)
        activity_cols = [c for c in df.columns if "activity" in c.lower() and "id" in c.lower()]
        if not activity_cols:
            continue
        text_cols = [c for c in df.columns if any(k in c.lower() for k in ["status", "disposition", "confirm", "discrep", "verif", "comment", "reason"])]
        for _, row in df.iterrows():
            joined = " ".join(str(row.get(c, "")) for c in text_cols).lower()
            for activity_col in activity_cols:
                aid = string_id(row.get(activity_col))
                if not aid:
                    continue
                if "discrep" in joined and ("confirm" in joined or "confirmed" in joined):
                    status[aid] = "confirmed_discrepant"
                elif aid not in status:
                    status[aid] = "unverified"
    return status


def standardize_pool(df: pd.DataFrame, source_file: str, source_pool: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["source_file"] = source_file
    out["source_pool"] = source_pool
    out["activity_id"] = df.get("activity_id", pd.Series([np.nan] * len(df))).map(string_id)
    for dst, src in [
        ("molecule_chembl_id", "molecule_chembl_id"), ("canonical_smiles", "canonical_smiles"),
        ("relation", "standard_relation"), ("standard_value", "standard_value"), ("standard_units", "standard_units"),
        ("pchembl_value", "pchembl_value"), ("genotype", "genotype"), ("context", "ctx"),
        ("assay_chembl_id", "assay_chembl_id"), ("assay_type", "assay_type"), ("bao_label", "bao_label"),
        ("assay_description", "assay_description"), ("document_chembl_id", "document_chembl_id"),
        ("tier", "tier"), ("mol_in_vt", "mol_in_vt"), ("data_validity_comment", "data_validity_comment"),
        ("potential_duplicate", "potential_duplicate"),
    ]:
        out[dst] = df.get(src, pd.Series([np.nan] * len(df)))
    out["endpoint_class"] = POOL_TO_ENDPOINT[source_pool]
    if source_pool == "POOL_B":
        out["genotype_confidence"] = "cell_context"
    elif source_pool == "POOL_F":
        out["genotype_confidence"] = "unknown_unlabeled_not_wt"
    else:
        out["genotype_confidence"] = "labeled_construct_or_description"
    out["exactness_status"] = out["relation"].map(exactness)
    return out


def classify_row(row: pd.Series) -> tuple[str, str]:
    ep = row["endpoint_class"]
    genotype = str(row.get("genotype", "")).strip()
    units = str(row.get("standard_units", "")).strip()
    relation = str(row.get("relation", "")).strip() if not pd.isna(row.get("relation")) else ""
    validity = row.get("data_validity_comment")
    missing_bits = []
    if not is_missing(validity):
        missing_bits.append("data_validity_flag")
    if is_missing(row.get("standard_value")):
        missing_bits.append("missing_standard_value")
    if row.get("endpoint_class") != "biochem_ic50_censored" and is_missing(row.get("pchembl_value")):
        missing_bits.append("missing_pchembl_value")
    if not smiles_ok(row.get("canonical_smiles")):
        missing_bits.append("missing_or_unparseable_smiles")
    if missing_bits:
        return "excluded", "invalid_or_missing:" + ";".join(missing_bits)
    if ep in {"biochem_ic50_exact", "cellular_ic50_exact", "ki_exact", "kd_exact"}:
        if relation != "=":
            return "pending", "approximate_or_unknown_relation_not_exact"
    if ep == "biochem_ic50_censored" and relation not in {"<", ">", "<=", ">="}:
        return "pending", "censored_pool_relation_unresolved"
    if ep != "unspecified_ic50_exact":
        if not genotype or genotype.upper() == "UNLABELED" or "AMBIG" in genotype.upper():
            return "excluded", "genotype_ambiguous"
    else:
        if genotype.upper() != "UNLABELED":
            return "pending", "unspecified_pool_genotype_not_unlabeled"
    if units.lower() != "nm":
        return "excluded", "invalid_or_missing:units_not_nm"
    return "eligible", "passed_endpoint_relation_value_smiles_genotype_gates"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    root = Path(args.project_root).resolve()
    run = Path(args.run_dir).resolve()
    audit = run / "audit"
    catalogue = run / "catalogue"
    audit.mkdir(exist_ok=True)
    catalogue.mkdir(exist_ok=True)
    summary = json.loads((audit / "phase0_summary.json").read_text())

    tierb_paths = [root / p for p in summary.get("tierb_audit_paths", [])]
    audit_status = audit_status_map(tierb_paths)

    frames = []
    source_funnels = []
    unresolved = []
    for pool in ["POOL_A", "POOL_B", "POOL_C", "POOL_D", "POOL_E", "POOL_F"]:
        paths = summary["pool_paths"].get(pool, [])
        if len(paths) != 1:
            unresolved.append({"source_pool": pool, "reason": "missing_or_ambiguous_pool", "path_count": len(paths)})
            continue
        path = root / paths[0]
        df = read_csv(path)
        std = standardize_pool(df, paths[0], pool)
        frames.append(std)
        source_funnels.append({"source": pool, "stage": "rows_in", "rows": len(std), "reason": "input_rows"})
    if unresolved:
        pd.DataFrame(unresolved).to_csv(audit / "unresolved_pools.csv", index=False)
    else:
        pd.DataFrame(columns=["source_pool", "reason", "path_count"]).to_csv(audit / "unresolved_pools.csv", index=False)

    measurements = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OUTPUT_COLUMNS)
    measurements["row_uid"] = [f"claude_{i:08d}" for i in range(len(measurements))]
    measurements["quarantine_status"] = measurements["activity_id"].map(lambda x: audit_status.get(string_id(x), "unverified") if string_id(x) in QUARANTINE_IDS else "not_quarantined")

    qmask = measurements["activity_id"].isin(QUARANTINE_IDS)
    quarantined = measurements.loc[qmask].copy()
    quarantined.to_csv(audit / "quarantined_rows.csv", index=False)
    for pool, grp in measurements.groupby("source_pool", dropna=False):
        source_funnels.append({"source": pool, "stage": "quarantine", "rows": int((grp["activity_id"].isin(QUARANTINE_IDS)).sum()), "reason": "quarantined_activity_id"})

    remaining = measurements.loc[~qmask].copy()
    statuses = remaining.apply(classify_row, axis=1, result_type="expand")
    remaining["eligibility_status"] = statuses[0]
    remaining["eligibility_reason"] = statuses[1]

    # Deduplicate only exact duplicate activity IDs after quarantine and row gates.
    dup_mask = remaining["activity_id"].duplicated(keep="first") & remaining["activity_id"].ne("")
    dupes = remaining.loc[dup_mask].copy()
    dupes["eligibility_status"] = "excluded"
    dupes["eligibility_reason"] = "duplicate_activity_id"
    remaining.loc[dup_mask, "eligibility_status"] = "excluded"
    remaining.loc[dup_mask, "eligibility_reason"] = "duplicate_activity_id"
    dupes.to_csv(audit / "duplicate_activity_ids.csv", index=False)

    eligible = remaining[remaining["eligibility_status"] == "eligible"].copy()
    pending = remaining[remaining["eligibility_status"] == "pending"].copy()
    excluded = remaining[remaining["eligibility_status"] == "excluded"].copy()
    excluded = pd.concat([quarantined.assign(eligibility_status="excluded", eligibility_reason="quarantined_activity_id"), excluded], ignore_index=True)

    for frame_name, frame in [("eligible", eligible), ("pending", pending), ("excluded", excluded)]:
        counts = frame.groupby(["source_pool", "eligibility_reason"], dropna=False).size().reset_index(name="rows") if len(frame) else pd.DataFrame(columns=["source_pool", "eligibility_reason", "rows"])
        for _, row in counts.iterrows():
            source_funnels.append({"source": row["source_pool"], "stage": frame_name, "rows": int(row["rows"]), "reason": row["eligibility_reason"]})

    for frame in [eligible, pending, excluded]:
        if len(frame):
            can = frame["canonical_smiles"].apply(canonical_inchikey)
            frame["rdkit_canonical_smiles"] = [x[0] for x in can]
            frame["inchikey"] = [x[1] for x in can]
            frame["smiles_issue"] = [x[2] for x in can]

    eligible.to_csv(catalogue / "measurements_eligible_preoverlap.csv", index=False)
    pending.to_csv(catalogue / "measurements_pending_preoverlap.csv", index=False)
    excluded.to_csv(audit / "measurements_excluded.csv", index=False)
    pd.DataFrame(source_funnels).to_csv(audit / "stage1_funnel.csv", index=False)

    reps = []
    if len(eligible):
        for key, grp in eligible.groupby(["molecule_chembl_id", "genotype", "endpoint_class", "assay_chembl_id"], dropna=False):
            if len(grp) < 2:
                continue
            vals = pd.to_numeric(grp["pchembl_value"], errors="coerce")
            spread = float(vals.max() - vals.min()) if vals.notna().any() else np.nan
            reps.append({
                "molecule_chembl_id": key[0], "genotype": key[1], "endpoint_class": key[2], "assay_chembl_id": key[3],
                "n_measurements": len(grp), "activity_ids": ";".join(grp["activity_id"].astype(str)),
                "pchembl_min": vals.min(), "pchembl_max": vals.max(), "pchembl_spread": spread,
                "spread_gt_1_log_unit": bool(pd.notna(spread) and spread > 1.0),
            })
    pd.DataFrame(reps).to_csv(audit / "replicate_groups.csv", index=False)

    # Original pair quarantine check without reading any delta/target column.
    orig_path = root / summary["original_pairs_path"]
    header = list(pd.read_csv(orig_path, nrows=0).columns)
    safe_cols = [c for c in header if "delta" not in c.lower() and "target" not in c.lower()]
    orig = read_csv(orig_path, usecols=safe_cols)
    activity_cols = [c for c in orig.columns if "activity" in c.lower() and "id" in c.lower()]
    if activity_cols:
        hit = pd.Series(False, index=orig.index)
        for c in activity_cols:
            hit = hit | orig[c].map(string_id).isin(QUARANTINE_IDS)
        orig["quarantine_hit"] = hit
        orig.loc[hit].to_csv(audit / "quarantine_hits_original_pairs.csv", index=False)
        impact = f"{int(hit.sum())} original pairs hit the 32 quarantined activity IDs."
    else:
        orig["quarantine_hit"] = False
        pd.DataFrame(columns=list(orig.columns) + ["reason"]).to_csv(audit / "quarantine_hits_original_pairs.csv", index=False)
        impact = "The original 1,317 pairs could not be checked against the 32 quarantined activity IDs because no activity-ID mapping exists; the original dataset is used unchanged and provisional, not cleared."
    orig.to_csv(catalogue / "original_pairs_provenance_no_targets.csv", index=False)
    (audit / "original_pairs_quarantine_impact.txt").write_text(impact + "\n")
    (audit / "original_delta_sign_convention.txt").write_text("UNKNOWN: original delta target columns were not loaded in order to avoid reading protected test targets.\n")

    print("Stage 1 funnel")
    funnel = pd.DataFrame(source_funnels)
    if len(funnel):
        print(funnel.groupby(["source", "stage", "reason"], dropna=False)["rows"].sum().reset_index().to_string(index=False))
    print(impact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
