from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
ACTIVE_MEASUREMENTS = REPO_ROOT / "modeling_prep_mtl_20261108_204359 2/measurements_genotype_named.csv"
REFERENCE_MEASUREMENTS = REPO_ROOT / "modeling_prep_mtl_20261108_204359/measurements_genotype_named.csv"
CLASS_MAP = REPO_ROOT / "egfr_clean/genotype_to_class.csv"
SPLIT_ASSIGNMENTS = REPO_ROOT / "h1_real_data/split_assignments.csv"
OUTPUT_DIR = REPO_ROOT / "h3_selectivity/outputs"

FLAG_COLUMNS = ["quarantine_hit", "holdout_doc_overlap", "holdout_compound_overlap"]
ALLOWED_CLASSES = {"WT", "Classical-Like", "T790M-like-3S", "T790M-like-3R", "PACC", ""}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_measurement_copies(active_path: Path = ACTIVE_MEASUREMENTS,
                              reference_path: Path = REFERENCE_MEASUREMENTS) -> dict:
    active_hash = sha256_file(active_path)
    reference_hash = sha256_file(reference_path)
    if active_hash != reference_hash:
        raise RuntimeError(
            "measurement CSV copies differ: "
            f"{active_path}={active_hash}, {reference_path}={reference_hash}"
        )
    return {"active_path": str(active_path), "active_sha256": active_hash,
            "reference_path": str(reference_path), "reference_sha256": reference_hash}


def load_measurements(path: Path = ACTIVE_MEASUREMENTS) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def load_class_map(path: Path = CLASS_MAP) -> pd.DataFrame:
    class_map = pd.read_csv(path, keep_default_na=False)
    expected = ["genotype_label", "class", "evidence"]
    if list(class_map.columns) != expected:
        raise ValueError(f"class map columns must be {expected}, got {list(class_map.columns)}")
    if class_map["genotype_label"].duplicated().any():
        dupes = sorted(class_map.loc[class_map["genotype_label"].duplicated(keep=False), "genotype_label"].unique())
        raise ValueError(f"duplicate genotype_label in class map: {dupes}")
    bad_classes = sorted(set(class_map["class"]) - ALLOWED_CLASSES)
    if bad_classes:
        raise ValueError(f"unexpected class labels: {bad_classes}")
    return class_map


def truthy(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.fillna(False).astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def no_exclusion_flags(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col in FLAG_COLUMNS:
        if col in df.columns:
            mask &= ~truthy(df[col])
    return mask


def eligible_exact_ic50(df: pd.DataFrame) -> pd.DataFrame:
    out = df[
        df["primary_status"].eq("eligible")
        & df["endpoint"].eq("IC50")
        & df["genotype_label"].ne("AMBIGUOUS_PANEL")
        & no_exclusion_flags(df)
    ].copy()
    out["pIC50"] = pd.to_numeric(out["pActivity"], errors="coerce")
    out = out[out["pIC50"].notna()].copy()
    out["status"] = "EXACT"
    return out


def usable_censored_ic50(df: pd.DataFrame) -> pd.DataFrame:
    out = df[
        df["primary_status"].eq("censored")
        & df["endpoint"].eq("IC50")
        & df["relation"].isin([">", "<"])
        & df["genotype_label"].ne("AMBIGUOUS_PANEL")
        & no_exclusion_flags(df)
    ].copy()
    value = pd.to_numeric(out["value_nM"], errors="coerce")
    out = out[value.gt(0)].copy()
    value = pd.to_numeric(out["value_nM"], errors="coerce")
    out["pIC50"] = 9 - np.log10(value)
    out["status"] = out["relation"].map({">": "GT", "<": "LT"})
    return out


def assay_chembl_id_from_metadata(value) -> str:
    if pd.isna(value):
        return ""
    try:
        obj = json.loads(str(value))
    except Exception:
        return ""
    if not isinstance(obj, dict):
        return ""
    assay_id = obj.get("assay_chembl_id", "")
    if pd.isna(assay_id):
        return ""
    return str(assay_id).strip()


def _join_unique(values: pd.Series) -> str:
    vals = sorted(set(str(x) for x in values.dropna() if str(x).strip()))
    return "|".join(vals)


def collapse_side_replicates(rows: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["resolved_compound_id", "genotype_label", "document_key", "status"]
    return rows.groupby(group_cols, as_index=False, dropna=False).agg(
        pIC50=("pIC50", "median"),
        assay_format=("assay_format", _join_unique),
        n_side_rows=("measurement_key", "size"),
        measurement_keys=("measurement_key", _join_unique),
    )


def collapse_side_precedence(measurements: pd.DataFrame) -> pd.DataFrame:
    exact = eligible_exact_ic50(measurements)
    censored = usable_censored_ic50(measurements)
    exact["assay_chembl_id"] = exact.get("condition_metadata", pd.Series(index=exact.index, dtype=object)).map(assay_chembl_id_from_metadata)
    censored["assay_chembl_id"] = censored.get("condition_metadata", pd.Series(index=censored.index, dtype=object)).map(assay_chembl_id_from_metadata)
    all_keys = pd.concat([
        exact[["resolved_compound_id", "genotype_label", "document_key"]],
        censored[["resolved_compound_id", "genotype_label", "document_key"]],
    ], ignore_index=True).drop_duplicates()
    rows = []
    key_cols = ["resolved_compound_id", "genotype_label", "document_key"]
    exact_groups = {key: grp for key, grp in exact.groupby(key_cols, dropna=False)}
    censored_groups = {key: grp for key, grp in censored.groupby(key_cols, dropna=False)}
    for _, key_row in all_keys.sort_values(key_cols).iterrows():
        key = tuple(key_row[c] for c in key_cols)
        exact_grp = exact_groups.get(key)
        cens_grp = censored_groups.get(key)
        if exact_grp is not None and len(exact_grp):
            used = exact_grp
            status = "EXACT"
            pIC50 = float(used["pIC50"].median())
        elif cens_grp is not None and len(cens_grp):
            relations = set(cens_grp["relation"].astype(str))
            if relations == {">"}:
                used = cens_grp
                status = "GT"
                value = pd.to_numeric(used["value_nM"], errors="coerce").max()
                pIC50 = float(9 - np.log10(value))
            elif relations == {"<"}:
                used = cens_grp
                status = "LT"
                value = pd.to_numeric(used["value_nM"], errors="coerce").min()
                pIC50 = float(9 - np.log10(value))
            else:
                used = cens_grp
                status = "CONFLICT"
                pIC50 = np.nan
        else:
            continue
        assay_ids = sorted(set(x for x in used["assay_chembl_id"].astype(str) if x.strip()))
        rows.append({
            "resolved_compound_id": key[0],
            "genotype_label": key[1],
            "document_key": key[2],
            "status": status,
            "pIC50": pIC50,
            "assay_format": _join_unique(used["assay_format"]),
            "n_side_rows": len(used),
            "measurement_keys": _join_unique(used["measurement_key"]),
            "n_assay_ids": len(assay_ids),
            "assay_chembl_ids": "|".join(assay_ids),
        })
    return pd.DataFrame(rows)


def delta_kind(mut_status: str, wt_status: str) -> str:
    if mut_status == "EXACT" and wt_status == "EXACT":
        return "EXACT"
    if (wt_status == "GT" and mut_status == "EXACT") or (mut_status == "LT" and wt_status == "EXACT"):
        return "LOWER_BOUND_ON_SELECTIVITY"
    if (wt_status == "LT" and mut_status == "EXACT") or (mut_status == "GT" and wt_status == "EXACT"):
        return "UPPER_BOUND_ON_SELECTIVITY"
    return "SKIP"


def build_delta_pairs(measurements: pd.DataFrame, class_map: pd.DataFrame) -> pd.DataFrame:
    sides = collapse_side_precedence(measurements)

    wt = sides[sides["genotype_label"].eq("WT")].copy()
    mut = sides[~sides["genotype_label"].eq("WT")].copy()
    mut = mut.merge(class_map[["genotype_label", "class", "evidence"]], on="genotype_label", how="left", validate="m:1")
    mut = mut[mut["class"].fillna("").astype(str).str.strip().ne("")].copy()

    pairs = mut.merge(wt, on=["resolved_compound_id", "document_key"], suffixes=("_mut", "_wt"))
    if pairs.empty:
        return pairs
    pairs["delta_kind"] = [delta_kind(m, w) for m, w in zip(pairs["status_mut"], pairs["status_wt"])]
    pairs["delta"] = pairs["pIC50_mut"] - pairs["pIC50_wt"]
    pairs.loc[pairs["delta_kind"].eq("SKIP"), "delta"] = np.nan
    pairs["usable_exact"] = pairs["delta_kind"].eq("EXACT")
    pairs["usable_bound"] = pairs["delta_kind"].isin(["LOWER_BOUND_ON_SELECTIVITY", "UPPER_BOUND_ON_SELECTIVITY"])
    pairs["assay_format_match"] = pairs["assay_format_mut"].fillna("").eq(pairs["assay_format_wt"].fillna(""))
    pairs["multi_assay"] = pairs["n_assay_ids_mut"].gt(1) | pairs["n_assay_ids_wt"].gt(1)
    pairs = pairs.rename(columns={"genotype_label_mut": "mutant_genotype"})
    cols = [
        "resolved_compound_id", "document_key", "mutant_genotype", "class", "evidence",
        "delta", "delta_kind", "pIC50_mut", "pIC50_wt", "status_mut", "status_wt",
        "usable_exact", "usable_bound",
        "assay_format_mut", "assay_format_wt", "assay_format_match",
        "n_assay_ids_mut", "n_assay_ids_wt", "multi_assay", "assay_chembl_ids_mut", "assay_chembl_ids_wt",
        "n_side_rows_mut", "n_side_rows_wt", "measurement_keys_mut", "measurement_keys_wt",
    ]
    return pairs[cols].sort_values(["class", "document_key", "resolved_compound_id", "mutant_genotype", "delta_kind"]).reset_index(drop=True)


def summarize_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame(columns=["class", "delta_kind", "pairs", "share"])
    summary = pairs.groupby(["class", "delta_kind"], as_index=False).size().rename(columns={"size": "pairs"})
    totals = summary.groupby("class")["pairs"].transform("sum")
    summary["share"] = summary["pairs"] / totals
    return summary.sort_values(["class", "delta_kind"]).reset_index(drop=True)


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR
