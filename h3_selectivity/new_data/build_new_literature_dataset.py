from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.*")


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "h3_selectivity" / "new_data"

CANDIDATE_GLOB = REPO_ROOT / "Data" / "literature_candidates"
EXISTING_MEASUREMENTS = REPO_ROOT / "modeling_prep_mtl_20261108_204359 2" / "measurements_genotype_named.csv"
GENOTYPE_MAP = REPO_ROOT / "egfr_clean" / "genotype_to_class.csv"
SPLIT_ASSIGNMENTS = REPO_ROOT / "h1_real_data" / "split_assignments.csv"
TEST_SNAPSHOT = REPO_ROOT / "h3_selectivity" / "data_checks" / "outputs" / "test_documents_snapshot.csv"
PAIRS_V2 = REPO_ROOT / "h3_selectivity" / "outputs" / "delta_pic50_pairs_v2.csv"
BUILDER = REPO_ROOT / "h3_selectivity" / "selectivity_builder.py"
EXTERNAL_LOOKUP = OUT_DIR / "external_smiles_lookup.csv"

REFERENCE_TABLES = [
    ("egfr_chembl37_labeled", REPO_ROOT / "Data" / "00-egfr_capstone_data_package_v2" / "egfr_chembl37_labeled.csv"),
    ("measurements_ledger", REPO_ROOT / "modeling_prep_mtl_20261108_202106" / "measurements_ledger.csv"),
    ("measurements_genotype_named", EXISTING_MEASUREMENTS),
    ("verified_structures", REPO_ROOT / "Data" / "integration" / "egfr_compound_resolution_20261109_v2" / "verified_structures.csv"),
]

REQUIRED_COLUMNS = [
    "doi", "pmid", "first_author", "year", "compound_label_in_paper", "compound_name", "smiles",
    "smiles_source", "chembl_compound_id", "genotype_as_printed", "genotype_label", "endpoint",
    "assay_format", "assay_detail", "condition_tag", "atp_uM", "enzyme_nM", "relation",
    "value_reported", "unit_reported", "value_nM", "sd_or_error", "n_replicates", "reused_from",
    "source_location", "notes",
]
ALLOWED_ENDPOINTS = {"IC50", "Ki", "Kd"}
ALLOWED_RELATIONS = {"=", ">", "<"}
ALLOWED_FORMATS = {"biochemical", "cellular", "unknown"}
ELIGIBLE_FORMATS = {"biochemical", "cellular"}
MUTATION_ORDER = ["C797S", "Ex19del", "Ex20ins", "G719C", "G719S", "L858R", "L861Q", "S768I", "T790M"]
NAME_LIKE_RE = re.compile(r"[A-Za-z]{2,}")
LOCAL_LABEL_RE = re.compile(r"^\d+[a-z]?$", re.I)


@dataclass(frozen=True)
class StructureHit:
    smiles: str
    chembl_id: str
    source: str
    rule: str


def norm_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def norm_doi(value) -> str:
    text = norm_text(value).lower()
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text)
    return text.rstrip(".")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonicalize_smiles(smiles: str) -> tuple[str, str, str]:
    smiles = norm_text(smiles)
    if not smiles:
        return "", "", ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", "", ""
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    inchikey = Chem.MolToInchiKey(mol)
    return canonical, inchikey, inchikey[:14]


def name_terms(row: pd.Series) -> list[str]:
    terms = []
    for col in ["compound_name", "compound_label_in_paper"]:
        text = norm_text(row.get(col, ""))
        if not text:
            continue
        if col == "compound_label_in_paper" and (LOCAL_LABEL_RE.match(text) or not NAME_LIKE_RE.search(text)):
            continue
        terms.append(text.lower())
    return sorted(set(terms))


def normalize_genotype(value: str) -> str:
    text = norm_text(value)
    if not text:
        return ""
    collapsed = re.sub(r"[\s_/,-]+", "+", text.strip())
    if collapsed.upper() in {"WT", "WILDTYPE", "WILD+TYPE", "EGFR", "EGFR+WT"}:
        return "WT"
    found = []
    lower = collapsed.lower()
    aliases = {
        "exon19deletion": "Ex19del",
        "ex19del": "Ex19del",
        "del19": "Ex19del",
        "exon20insertion": "Ex20ins",
        "ex20ins": "Ex20ins",
    }
    compact = re.sub(r"[^a-z0-9]", "", text.lower())
    for key, val in aliases.items():
        if key in compact:
            found.append(val)
    for mut in MUTATION_ORDER:
        if mut.lower() in lower or mut.lower() in compact:
            found.append(mut)
    found = sorted(set(found), key=MUTATION_ORDER.index)
    return "+".join(found)


def value_to_nm(value, unit: str) -> float:
    try:
        val = float(value)
    except Exception:
        return np.nan
    unit_norm = norm_text(unit).replace("µ", "u").lower()
    if unit_norm == "nm":
        return val
    if unit_norm in {"um", "μm"}:
        return val * 1000.0
    if unit_norm == "mm":
        return val * 1_000_000.0
    if unit_norm in {"pic50", "pki", "pkd"}:
        return 10 ** (9.0 - val)
    return np.nan


def read_csv_str(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False, **kwargs)


def assert_inputs() -> list[Path]:
    required = [EXISTING_MEASUREMENTS, GENOTYPE_MAP, SPLIT_ASSIGNMENTS, TEST_SNAPSHOT, PAIRS_V2, BUILDER]
    missing = [p for p in required if not p.exists()]
    candidates = sorted(CANDIDATE_GLOB.glob("*.csv"))
    if not candidates:
        missing.append(CANDIDATE_GLOB / "*.csv")
    if missing:
        raise FileNotFoundError("missing required inputs: " + ", ".join(str(p) for p in missing))
    return candidates


def load_candidates(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = read_csv_str(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")
        df = df[REQUIRED_COLUMNS].copy()
        df["source_file"] = path.name
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "row_id", [f"LIT{idx:06d}" for idx in range(1, len(out) + 1)])
    return out


def is_not_extractable(df: pd.DataFrame) -> pd.Series:
    return df["doi"].str.upper().str.contains("NOT_EXTRACTABLE", na=False) | df["notes"].str.upper().str.contains("NOT_EXTRACTABLE", na=False)


def validate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rejects = []
    valid_mask = pd.Series(True, index=df.index)
    for idx, row in df.iterrows():
        reasons = []
        if norm_text(row["endpoint"]) not in ALLOWED_ENDPOINTS:
            reasons.append("BAD_ENDPOINT")
        if norm_text(row["relation"]) not in ALLOWED_RELATIONS:
            reasons.append("BAD_RELATION")
        if norm_text(row["assay_format"]) not in ALLOWED_FORMATS:
            reasons.append("BAD_ASSAY_FORMAT")
        if math.isnan(value_to_nm(row["value_reported"], row["unit_reported"])):
            reasons.append("BAD_VALUE_OR_UNIT")
        for col in ["atp_uM", "enzyme_nM", "value_nM"]:
            text = norm_text(row[col])
            if text:
                try:
                    float(text)
                except Exception:
                    reasons.append(f"BAD_NUMERIC_{col}")
        if reasons:
            rec = row.to_dict()
            rec["reject_reason"] = ";".join(sorted(set(reasons)))
            rejects.append(rec)
            valid_mask.loc[idx] = False
    return df[valid_mask].copy(), pd.DataFrame(rejects)


def first_existing(row: pd.Series, names: list[str]) -> str:
    for name in names:
        if name in row and norm_text(row[name]):
            return norm_text(row[name])
    return ""


def build_reference_hits(candidates: pd.DataFrame | None = None) -> dict[str, list[dict[str, str]]]:
    hits: dict[str, list[dict[str, str]]] = {"chembl": [], "doi_label": [], "name": []}
    needed_chembl: set[str] | None = None
    needed_doi_label: set[str] | None = None
    needed_names: set[str] | None = None
    if candidates is not None:
        needed_chembl = {norm_text(x).upper() for x in candidates.get("chembl_compound_id", pd.Series(dtype=str)) if norm_text(x)}
        needed_doi_label = {
            f"{norm_doi(r.get('doi', ''))}||{norm_text(r.get('compound_label_in_paper', '')).lower()}"
            for _, r in candidates.iterrows()
            if norm_doi(r.get("doi", "")) and norm_text(r.get("compound_label_in_paper", ""))
        }
        needed_names = set()
        for _, r in candidates.iterrows():
            needed_names.update(name_terms(r))
    for table_name, path in REFERENCE_TABLES:
        if not path.exists():
            continue
        df = read_csv_str(path)
        for _, row in df.iterrows():
            chembl_key = first_existing(row, ["molecule_chembl_id", "compound_chembl_id", "chembl_id", "resolved_compound_id"]).upper()
            doi = norm_doi(first_existing(row, ["doi", "document_key"]))
            label = first_existing(row, ["compound_label_in_paper", "source_record_id"])
            doi_label_key = f"{doi}||{label.strip().lower()}" if doi and label else ""
            row_names = [norm_text(row[col]).lower() for col in ["molecule_pref_name", "source_name"] if col in row and norm_text(row[col])]
            if candidates is not None:
                possible = False
                possible |= bool(needed_chembl and chembl_key in needed_chembl)
                possible |= bool(needed_doi_label and doi_label_key in needed_doi_label)
                possible |= bool(needed_names and any(name in needed_names for name in row_names))
                if not possible:
                    continue
            smiles = first_existing(row, ["canonical_smiles", "smiles_canonical", "smiles", "smiles_raw"])
            canonical, inchikey, inchikey14 = canonicalize_smiles(smiles)
            if not canonical:
                continue
            chembl = chembl_key
            rec = {
                "table": table_name,
                "canonical_smiles": canonical,
                "inchikey": inchikey,
                "inchikey14": inchikey14,
                "chembl_id": chembl,
            }
            if chembl:
                item = rec.copy()
                item["key"] = chembl.upper()
                hits["chembl"].append(item)
            if doi_label_key:
                item = rec.copy()
                item["key"] = doi_label_key
                hits["doi_label"].append(item)
            for name in row_names:
                item = rec.copy()
                item["key"] = name
                hits["name"].append(item)
    return hits


def choose_unambiguous(candidates: list[dict[str, str]]) -> dict[str, str] | None:
    if not candidates:
        return None
    keys = {c["inchikey14"] for c in candidates if c.get("inchikey14")}
    if len(keys) != 1:
        return None
    return candidates[0]


def load_external_hits() -> dict[str, list[dict[str, str]]]:
    hits: dict[str, list[dict[str, str]]] = {"doi_label": [], "doi_name": []}
    if not EXTERNAL_LOOKUP.exists():
        return hits
    df = read_csv_str(EXTERNAL_LOOKUP)
    if df.empty or "lookup_status" not in df.columns:
        return hits
    df = df[df["lookup_status"].eq("RESOLVED") & df["canonical_smiles"].astype(str).str.strip().ne("")].copy()
    if df.empty:
        return hits
    df["priority"] = df["smiles_source"].astype(str).str.startswith("ChEMBL_API:").map({True: 0, False: 1})
    df = df.sort_values(["priority", "doi", "compound_label_in_paper", "compound_name", "smiles_source"])
    for _, row in df.iterrows():
        canonical, inchikey, inchikey14 = canonicalize_smiles(row["canonical_smiles"])
        if not canonical:
            continue
        rec = {
            "canonical_smiles": canonical,
            "inchikey": inchikey,
            "inchikey14": inchikey14,
            "chembl_id": norm_text(row.get("chembl_compound_id", "")),
            "smiles_source": norm_text(row.get("smiles_source", "")),
        }
        doi = norm_doi(row.get("doi", ""))
        label = norm_text(row.get("compound_label_in_paper", "")).lower()
        name = norm_text(row.get("compound_name", "")).lower()
        if doi and label:
            item = rec.copy()
            item["key"] = f"{doi}||{label}"
            hits["doi_label"].append(item)
        if doi and name:
            item = rec.copy()
            item["key"] = f"{doi}||{name}"
            hits["doi_name"].append(item)
    return hits


def lookup_external_structure(row: pd.Series, external_hits: dict[str, list[dict[str, str]]]) -> tuple[StructureHit | None, str]:
    doi = norm_doi(row.get("doi", ""))
    label = norm_text(row.get("compound_label_in_paper", "")).lower()
    name = norm_text(row.get("compound_name", "")).lower()
    candidates = []
    if doi and label:
        candidates.append(("doi_label", f"{doi}||{label}"))
    if doi and name:
        candidates.append(("doi_name", f"{doi}||{name}"))
    for bucket, key_value in candidates:
        matches = [r for r in external_hits.get(bucket, []) if r["key"] == key_value]
        if not matches:
            continue
        hit = choose_unambiguous(matches)
        if hit:
            return StructureHit(hit["canonical_smiles"], hit["chembl_id"], hit["smiles_source"], "external_lookup"), ""
        return None, "AMBIGUOUS_EXTERNAL_LOOKUP"
    return None, "NO_EXTERNAL_STRUCTURE_MATCH"


def lookup_structure(row: pd.Series, ref_hits: dict[str, list[dict[str, str]]]) -> tuple[StructureHit | None, str]:
    chembl = norm_text(row.get("chembl_compound_id", ""))
    if chembl:
        matches = [r for r in ref_hits["chembl"] if r["key"] == chembl.upper()]
        hit = choose_unambiguous(matches)
        if hit:
            return StructureHit(hit["canonical_smiles"], hit["chembl_id"], hit["table"], "chembl_compound_id"), ""
        if matches:
            return None, "AMBIGUOUS_CHEMBL_ID"
    doi_label = f"{norm_doi(row.get('doi', ''))}||{norm_text(row.get('compound_label_in_paper', '')).lower()}"
    matches = [r for r in ref_hits["doi_label"] if r["key"] == doi_label]
    hit = choose_unambiguous(matches)
    if hit:
        return StructureHit(hit["canonical_smiles"], hit["chembl_id"], hit["table"], "doi_compound_label"), ""
    if matches:
        return None, "AMBIGUOUS_DOI_LABEL"
    for term in name_terms(row):
        matches = [r for r in ref_hits["name"] if r["key"] == term]
        hit = choose_unambiguous(matches)
        if hit:
            return StructureHit(hit["canonical_smiles"], hit["chembl_id"], hit["table"], "compound_name"), ""
        if matches:
            return None, "AMBIGUOUS_NAME"
    return None, "NO_LOCAL_STRUCTURE_MATCH"


def resolve_structures(df: pd.DataFrame) -> pd.DataFrame:
    ref_hits = build_reference_hits(df)
    external_hits = load_external_hits()
    out = df.copy()
    for col in ["canonical_smiles", "inchikey", "inchikey14", "structure_resolution_status"]:
        out[col] = ""
    for idx, row in out.iterrows():
        smiles = norm_text(row["smiles"])
        source = norm_text(row["smiles_source"])
        if not smiles:
            hit, reason = lookup_structure(row, ref_hits)
            if hit:
                smiles = hit.smiles
                source = f"local_chembl37_lookup:{hit.source}:{hit.rule}"
                if not norm_text(row["chembl_compound_id"]) and hit.chembl_id:
                    out.at[idx, "chembl_compound_id"] = hit.chembl_id
                out.at[idx, "smiles"] = smiles
                out.at[idx, "smiles_source"] = source
                out.at[idx, "structure_resolution_status"] = "RESOLVED_LOCAL"
            else:
                external_hit, external_reason = lookup_external_structure(row, external_hits)
                if external_hit:
                    smiles = external_hit.smiles
                    source = external_hit.source
                    if not norm_text(row["chembl_compound_id"]) and external_hit.chembl_id:
                        out.at[idx, "chembl_compound_id"] = external_hit.chembl_id
                    out.at[idx, "smiles"] = smiles
                    out.at[idx, "smiles_source"] = source
                    out.at[idx, "structure_resolution_status"] = "RESOLVED_EXTERNAL"
                else:
                    out.at[idx, "structure_resolution_status"] = reason if external_reason == "NO_EXTERNAL_STRUCTURE_MATCH" else external_reason
        canonical, inchikey, inchikey14 = canonicalize_smiles(smiles)
        out.at[idx, "canonical_smiles"] = canonical
        out.at[idx, "inchikey"] = inchikey
        out.at[idx, "inchikey14"] = inchikey14
        if smiles and not canonical:
            out.at[idx, "structure_resolution_status"] = "INVALID_SMILES"
        elif canonical and not out.at[idx, "structure_resolution_status"]:
            out.at[idx, "structure_resolution_status"] = "PROVIDED_VALID"
    return out


def normalize_measurements(df: pd.DataFrame, class_map: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["genotype_label_original"] = out["genotype_label"]
    out["genotype_label"] = [normalize_genotype(a) or normalize_genotype(b) for a, b in zip(out["genotype_label"], out["genotype_as_printed"])]
    out = out.merge(class_map[["genotype_label", "class"]], on="genotype_label", how="left")
    out["computed_value_nM"] = [value_to_nm(v, u) for v, u in zip(out["value_reported"], out["unit_reported"])]
    supplied = pd.to_numeric(out["value_nM"], errors="coerce")
    computed = pd.to_numeric(out["computed_value_nM"], errors="coerce")
    out["value_nM_mismatch_gt_1pct"] = supplied.notna() & computed.notna() & ((supplied - computed).abs() / computed.replace(0, np.nan).abs()).gt(0.01)
    out["value_nM"] = computed
    out["pActivity"] = np.where(computed.gt(0), 9 - np.log10(computed), np.nan)
    out["pair_group"] = out["doi"].map(norm_doi) + "#" + out["condition_tag"].map(norm_text)
    out["verification_status"] = "UNVERIFIED"
    return out


def gate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rejected = []
    keep = []
    for idx, row in df.iterrows():
        reasons = []
        if row["endpoint"] not in ALLOWED_ENDPOINTS:
            reasons.append("BAD_ENDPOINT")
        if not norm_text(row["genotype_label"]):
            reasons.append("MISSING_GENOTYPE")
        if norm_text(row.get("class", "")) == "" and row["genotype_label"] != "WT":
            reasons.append("UNMAPPED_CLASS")
        if row["assay_format"] not in ELIGIBLE_FORMATS:
            reasons.append("INELIGIBLE_ASSAY_FORMAT")
        if not norm_text(row["canonical_smiles"]) or not norm_text(row["inchikey14"]):
            reasons.append("MISSING_VALID_SMILES")
        if not pd.notna(row["value_nM"]) or float(row["value_nM"]) <= 0:
            reasons.append("NONPOSITIVE_VALUE_NM")
        if norm_text(row["reused_from"]):
            reasons.append("REUSED_FROM")
        if reasons:
            rec = row.to_dict()
            rec["gate_status"] = "REJECTED"
            rec["gate_reason"] = ";".join(reasons)
            rejected.append(rec)
            keep.append(False)
        else:
            keep.append(True)
    usable = df[pd.Series(keep, index=df.index)].copy()
    usable["gate_status"] = "USABLE"
    usable["gate_reason"] = ""
    return usable, pd.DataFrame(rejected)


def existing_with_inchikey14(path: Path) -> pd.DataFrame:
    df = read_csv_str(path)
    if "inchikey14" not in df.columns:
        df["inchikey14"] = df.get("inchikey", "").astype(str).str[:14]
    return df


def truthy(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def overlap_audit(usable: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    existing = existing_with_inchikey14(EXISTING_MEASUREMENTS)
    ledger = existing_with_inchikey14(REPO_ROOT / "modeling_prep_mtl_20261108_202106" / "measurements_ledger.csv")
    refs = pd.concat([existing.assign(reference_table="existing_measurements"), ledger.assign(reference_table="measurements_ledger")], ignore_index=True, sort=False)
    snapshot_docs = set(read_csv_str(TEST_SNAPSHOT)["document_key"].map(norm_text))
    holdout_compounds = set(refs.loc[
        truthy(refs.get("quarantine_hit", pd.Series(False, index=refs.index)))
        | truthy(refs.get("holdout_doc_overlap", pd.Series(False, index=refs.index)))
        | truthy(refs.get("holdout_compound_overlap", pd.Series(False, index=refs.index)))
        | refs.get("document_key", pd.Series("", index=refs.index)).map(norm_text).isin(snapshot_docs),
        "inchikey14",
    ].astype(str))
    audit_rows = []
    for _, row in usable.iterrows():
        candidates = refs[
            refs["inchikey14"].astype(str).eq(row["inchikey14"])
            & refs["genotype_label"].astype(str).eq(row["genotype_label"])
            & refs["endpoint"].astype(str).eq(row["endpoint"])
        ].copy()
        val = float(row["value_nM"])
        ref_vals = pd.to_numeric(candidates.get("value_nM"), errors="coerce") if len(candidates) else pd.Series(dtype=float)
        within_1 = bool(((ref_vals - val).abs() / val).le(0.01).any()) if val > 0 else False
        within_5 = bool(((ref_vals - val).abs() / val).le(0.05).any()) if val > 0 else False
        holdout = row["inchikey14"] in holdout_compounds
        audit_rows.append({
            "row_id": row["row_id"],
            "doi": row["doi"],
            "compound_label_in_paper": row["compound_label_in_paper"],
            "inchikey14": row["inchikey14"],
            "genotype_label": row["genotype_label"],
            "endpoint": row["endpoint"],
            "value_nM": val,
            "matches_existing_count": len(candidates),
            "value_match_within_1pct": within_1,
            "value_match_within_5pct": within_5,
            "ALREADY_PRESENT": within_5,
            "HOLDOUT_COMPOUND_MATCH": holdout,
        })
    audit = pd.DataFrame(audit_rows)
    if not audit.empty:
        doc_match = audit.groupby("doi")["ALREADY_PRESENT"].mean().ge(0.5).to_dict()
        audit["ALREADY_IN_TABLE"] = audit["doi"].map(doc_match).fillna(False)
        flagged = set(audit.loc[audit["ALREADY_PRESENT"] | audit["HOLDOUT_COMPOUND_MATCH"], "row_id"])
        clean = usable[~usable["row_id"].isin(flagged)].copy()
    else:
        audit["ALREADY_IN_TABLE"] = []
        clean = usable.copy()
    return audit, clean


def status_from_relation(relation: str) -> str:
    return {"=": "EXACT", ">": "GT", "<": "LT"}.get(relation, "SKIP")


def choose_side(rows: pd.DataFrame, activity_col: str) -> dict | None:
    exact = rows[rows["relation"].eq("=")]
    if len(exact):
        return {"status": "EXACT", activity_col: float(exact[activity_col].median()), "n_side_rows": len(exact), "measurement_keys": "|".join(sorted(exact["row_id"].astype(str)))}
    rels = set(rows["relation"].astype(str))
    if rels == {">"}:
        idx = pd.to_numeric(rows["value_nM"], errors="coerce").idxmax()
        return {"status": "GT", activity_col: float(rows.loc[idx, activity_col]), "n_side_rows": len(rows), "measurement_keys": "|".join(sorted(rows["row_id"].astype(str)))}
    if rels == {"<"}:
        idx = pd.to_numeric(rows["value_nM"], errors="coerce").idxmin()
        return {"status": "LT", activity_col: float(rows.loc[idx, activity_col]), "n_side_rows": len(rows), "measurement_keys": "|".join(sorted(rows["row_id"].astype(str)))}
    return {"status": "CONFLICT", activity_col: np.nan, "n_side_rows": len(rows), "measurement_keys": "|".join(sorted(rows["row_id"].astype(str)))}


def delta_kind(mut_status: str, wt_status: str) -> str:
    if mut_status == "EXACT" and wt_status == "EXACT":
        return "EXACT"
    if (wt_status == "GT" and mut_status == "EXACT") or (mut_status == "LT" and wt_status == "EXACT"):
        return "LOWER_BOUND_ON_SELECTIVITY"
    if (wt_status == "LT" and mut_status == "EXACT") or (mut_status == "GT" and wt_status == "EXACT"):
        return "UPPER_BOUND_ON_SELECTIVITY"
    return "SKIP"


def build_delta_pairs(clean: pd.DataFrame) -> pd.DataFrame:
    if clean.empty:
        return pd.DataFrame()
    class_map = read_csv_str(GENOTYPE_MAP)
    rows = []
    group_cols = ["inchikey14", "canonical_smiles", "pair_group", "endpoint", "assay_format", "genotype_label"]
    activity_col = "pActivity"
    sides = []
    for key, grp in clean.groupby(group_cols, dropna=False):
        side = choose_side(grp, activity_col)
        if not side:
            continue
        rec = dict(zip(group_cols, key))
        rec.update(side)
        rec["doi"] = grp["doi"].iloc[0]
        rec["condition_tag"] = grp["condition_tag"].iloc[0]
        rec["atp_uM"] = "|".join(sorted(set(grp["atp_uM"].astype(str))))
        rec["verification_status"] = "UNVERIFIED"
        sides.append(rec)
    side_df = pd.DataFrame(sides)
    if side_df.empty:
        return pd.DataFrame()
    wt = side_df[side_df["genotype_label"].eq("WT")]
    mut = side_df[~side_df["genotype_label"].eq("WT")]
    mut = mut.merge(class_map[["genotype_label", "class", "evidence"]], on="genotype_label", how="left")
    joined = mut.merge(wt, on=["inchikey14", "canonical_smiles", "pair_group", "endpoint", "assay_format"], suffixes=("_mut", "_wt"))
    for _, row in joined.iterrows():
        kind = delta_kind(row["status_mut"], row["status_wt"])
        delta = float(row[f"{activity_col}_mut"] - row[f"{activity_col}_wt"]) if kind != "SKIP" else np.nan
        rows.append({
            "resolved_compound_id": row["inchikey14"],
            "document_key": row["pair_group"],
            "mutant_genotype": row["genotype_label_mut"],
            "class": row["class"],
            "evidence": row["evidence"],
            "delta": delta,
            "delta_kind": kind,
            "pIC50_mut": row[f"{activity_col}_mut"],
            "pIC50_wt": row[f"{activity_col}_wt"],
            "status_mut": row["status_mut"],
            "status_wt": row["status_wt"],
            "usable_exact": kind == "EXACT",
            "usable_bound": kind in {"LOWER_BOUND_ON_SELECTIVITY", "UPPER_BOUND_ON_SELECTIVITY"},
            "assay_format_mut": row["assay_format"],
            "assay_format_wt": row["assay_format"],
            "assay_format_match": True,
            "n_assay_ids_mut": 0,
            "n_assay_ids_wt": 0,
            "multi_assay": False,
            "assay_chembl_ids_mut": "",
            "assay_chembl_ids_wt": "",
            "n_side_rows_mut": row["n_side_rows_mut"],
            "n_side_rows_wt": row["n_side_rows_wt"],
            "measurement_keys_mut": row["measurement_keys_mut"],
            "measurement_keys_wt": row["measurement_keys_wt"],
            "doi": row["doi_mut"],
            "condition_tag": row["condition_tag_mut"],
            "endpoint": row["endpoint"],
            "atp_uM_mut": row["atp_uM_mut"],
            "atp_uM_wt": row["atp_uM_wt"],
            "atp_uM_match": row["atp_uM_mut"] == row["atp_uM_wt"],
            "verification_status": "UNVERIFIED",
        })
    return pd.DataFrame(rows).sort_values(["doi", "endpoint", "class", "resolved_compound_id", "mutant_genotype"]).reset_index(drop=True) if rows else pd.DataFrame()


def registry(extracted: pd.DataFrame, resolved: pd.DataFrame, usable: pd.DataFrame, audit: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for doi, grp in extracted.groupby("doi", dropna=False):
        res = resolved[resolved["doi"].eq(doi)]
        use = usable[usable["doi"].eq(doi)]
        aud = audit[audit["doi"].eq(doi)] if not audit.empty else pd.DataFrame()
        cln = clean[clean["doi"].eq(doi)]
        pair_counts = 0
        for _, pg in cln.groupby("pair_group"):
            for _, cg in pg.groupby("inchikey14"):
                if cg["genotype_label"].eq("WT").any() and (~cg["genotype_label"].eq("WT")).any():
                    pair_counts += 1
        rows.append({
            "doi": doi,
            "rows_extracted": len(grp),
            "rows_smiles_resolved": int(res["canonical_smiles"].astype(str).str.strip().ne("").sum()),
            "rows_passing": len(use),
            "rows_already_present": int(aud.get("ALREADY_PRESENT", pd.Series(dtype=bool)).sum()) if not aud.empty else 0,
            "net_new_usable_rows": len(cln),
            "endpoints_present": "|".join(sorted(set(cln["endpoint"].astype(str)))) if len(cln) else "",
            "genotypes": "|".join(sorted(set(cln["genotype_label"].astype(str)))) if len(cln) else "",
            "classes": "|".join(sorted(set(cln["class"].astype(str)))) if len(cln) else "",
            "formats": "|".join(sorted(set(cln["assay_format"].astype(str)))) if len(cln) else "",
            "compounds_with_wt_and_mutant_in_pair_group": pair_counts,
            "verification_status": "UNVERIFIED",
        })
    return pd.DataFrame(rows).sort_values("doi")


def split_configs(clean: pd.DataFrame, pairs: pd.DataFrame, all_new_dois: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split = read_csv_str(SPLIT_ASSIGNMENTS)
    snapshot = read_csv_str(TEST_SNAPSHOT)
    dois = sorted(set(norm_text(d) for d in all_new_dois if norm_text(d)))
    collisions = set(dois) & set(split["document_key"].map(norm_text))
    snap_collisions = set(dois) & set(snapshot["document_key"].map(norm_text))
    if collisions or snap_collisions:
        raise RuntimeError(f"new DOI collision with existing splits/test snapshot: {sorted(collisions | snap_collisions)}")
    def config(role_map: dict[str, str], name: str) -> pd.DataFrame:
        rows = []
        for doi in dois:
            role = role_map[doi]
            sub = clean[clean["doi"].eq(doi)] if len(clean) else clean
            pair_sub = pairs[pairs["doi"].eq(doi)] if not pairs.empty else pd.DataFrame()
            rows.append({
                "doi": doi,
                "role": role,
                "config": name,
                "n_rows": len(sub),
                "n_pairs": len(pair_sub),
                "endpoints": "|".join(sorted(set(sub["endpoint"].astype(str)))),
                "classes": "|".join(sorted(set(sub["class"].astype(str)))),
                "class_endpoint_summary": ";".join(
                    f"{cls}/{ep}:{n}"
                    for (cls, ep), n in sub.groupby(["class", "endpoint"], dropna=False).size().sort_index().items()
                ) if len(sub) else "",
            })
        return pd.DataFrame(rows)
    a = config({d: "EXTERNAL_TEST" for d in dois}, "A")
    b = config({d: "TRAIN_EXTRA" for d in dois}, "B")
    scores = []
    for doi in dois:
        sub = clean[clean["doi"].eq(doi)]
        key = (-len(sub), -sub["class"].nunique() if len(sub) else 0, doi)
        scores.append((key, doi))
    ordered = [doi for _, doi in sorted(scores)]
    n_test = max(1, round(len(ordered) * 0.2)) if ordered else 0
    test_dois = set(ordered[::max(1, len(ordered) // n_test)][:n_test])
    c = config({d: ("TEST" if d in test_dois else "TRAIN") for d in dois}, "C_80_20")
    summary_rows = []
    for cfg_name, cfg in [("A", a), ("B", b), ("C_80_20", c)]:
        for role, role_df in cfg.groupby("role"):
            role_dois = set(role_df["doi"])
            sub = clean[clean["doi"].isin(role_dois)]
            psub = pairs[pairs["doi"].isin(role_dois)] if not pairs.empty else pd.DataFrame()
            if len(sub):
                keys = sub[["endpoint", "class"]].drop_duplicates().sort_values(["endpoint", "class"])
            else:
                keys = pd.DataFrame([{"endpoint": "", "class": ""}])
            for _, key in keys.iterrows():
                endpoint = str(key["endpoint"])
                cls = str(key["class"])
                class_sub = sub[sub["class"].astype(str).eq(cls) & sub["endpoint"].astype(str).eq(endpoint)]
                pair_count = int(psub[psub["class"].astype(str).eq(cls) & psub["endpoint"].astype(str).eq(endpoint)].shape[0]) if not psub.empty else 0
                docs = len(role_dois) if not len(class_sub) and not endpoint and not cls else class_sub["doi"].nunique()
                summary_rows.append({"config": cfg_name, "role": role, "endpoint": endpoint, "class": cls, "rows": len(class_sub), "pairs": pair_count, "documents": docs})
    return a, b, c, pd.DataFrame(summary_rows)


def verification_sample(clean: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, grp in clean.groupby("doi", sort=True):
        sample = grp.sort_values(["genotype_label", "compound_label_in_paper", "endpoint"]).groupby("genotype_label", group_keys=False).head(3)
        if len(sample) < min(12, len(grp)):
            extra = grp.drop(sample.index).sort_values(["compound_label_in_paper", "genotype_label"]).head(12 - len(sample))
            sample = pd.concat([sample, extra])
        parts.append(sample.head(12))
    return pd.concat(parts, ignore_index=True) if parts else clean.head(0)


def make_condition_metadata(row: pd.Series) -> str:
    return json.dumps({
        "condition_tag": norm_text(row.get("condition_tag", "")),
        "assay_detail": norm_text(row.get("assay_detail", "")),
        "atp_uM": norm_text(row.get("atp_uM", "")),
        "enzyme_nM": norm_text(row.get("enzyme_nM", "")),
        "source_location": norm_text(row.get("source_location", "")),
        "verification_status": norm_text(row.get("verification_status", "UNVERIFIED")),
    }, sort_keys=True)


def primary_status_from_relation(relation: str) -> str:
    return "eligible" if relation == "=" else "censored"


def build_combined_master(clean: pd.DataFrame) -> pd.DataFrame:
    existing = read_csv_str(EXISTING_MEASUREMENTS)
    split = read_csv_str(SPLIT_ASSIGNMENTS)[["document_key", "split"]]
    existing = existing.merge(split, on="document_key", how="left", validate="m:1")
    existing["data_origin"] = "existing_chembl37"
    existing_cols = [c for c in existing.columns if c not in {"split", "data_origin"}]
    new_rows = []
    for _, row in clean.iterrows():
        chembl_id = norm_text(row.get("chembl_compound_id", ""))
        inchikey = norm_text(row.get("inchikey", ""))
        smiles = norm_text(row.get("canonical_smiles", ""))
        genotype_label = norm_text(row.get("genotype_label", ""))
        genotype_status = "WT" if genotype_label == "WT" else "MUTANT"
        source_record_id = norm_text(row.get("row_id", ""))
        measurement_key = f"newlit:{source_record_id}:{norm_text(row.get('endpoint', ''))}:{norm_text(row.get('relation', ''))}"
        identity_parts = []
        if chembl_id:
            identity_parts.append(f"CHEMBL:{chembl_id}")
        if inchikey:
            identity_parts.append(f"IK:{inchikey}")
        if smiles:
            identity_parts.append(f"SMILES:{smiles}")
        rec = {col: "" for col in existing_cols}
        rec.update({
            "source_db": "manual_literature",
            "source_name": "new_literature_2026",
            "source_file": norm_text(row.get("source_file", "")),
            "source_record_id": source_record_id,
            "measurement_key": measurement_key,
            "document_key": norm_text(row.get("doi", "")),
            "chembl_document_id": "",
            "doi": norm_text(row.get("doi", "")),
            "pmid": norm_text(row.get("pmid", "")),
            "patent_id": "",
            "compound_chembl_id": chembl_id,
            "inchikey": inchikey,
            "smiles_raw": norm_text(row.get("smiles", "")) or smiles,
            "smiles_canonical": smiles,
            "endpoint": norm_text(row.get("endpoint", "")),
            "relation": norm_text(row.get("relation", "")),
            "value_nM": row.get("value_nM", ""),
            "units_raw": norm_text(row.get("unit_reported", "")),
            "unit_evidence": "literature_candidate_recomputed",
            "standard_type_raw": norm_text(row.get("endpoint", "")),
            "target_name_raw": "EGFR",
            "organism": "human_or_unspecified",
            "genotype_raw": norm_text(row.get("genotype_as_printed", "")),
            "genotype_label": genotype_label,
            "genotype_status": genotype_status,
            "genotype_conflict": "",
            "assay_format": norm_text(row.get("assay_format", "")),
            "condition_metadata": make_condition_metadata(row),
            "target_gate_pass": True,
            "target_gate_reason": "new_literature_candidate",
            "smiles_issue": "",
            "lineage": "new_literature_2026",
            "collapsed_into": "",
            "secondary_flags": norm_text(row.get("verification_status", "UNVERIFIED")),
            "primary_status": primary_status_from_relation(norm_text(row.get("relation", ""))),
            "identity_keys": ";".join(identity_parts),
            "resolved_compound_id": chembl_id or inchikey[:14],
            "identity_unresolved": False,
            "quarantine_reason": "",
            "quarantine_hit": False,
            "holdout_doc_overlap": False,
            "holdout_compound_overlap": False,
            "duplicate_key_seen": False,
            "pActivity": row.get("pActivity", ""),
            "task_key": f"{genotype_status}|{genotype_label}|{norm_text(row.get('endpoint', ''))}|{norm_text(row.get('assay_format', ''))}",
            "possible_overlap": False,
            "candidate_pair_member": False,
        })
        new_rows.append(rec)
    new_df = pd.DataFrame(new_rows, columns=existing_cols) if new_rows else pd.DataFrame(columns=existing_cols)
    new_df["split"] = np.nan
    new_df["data_origin"] = "new_literature_2026"
    combined = pd.concat([existing[existing_cols + ["split", "data_origin"]], new_df[existing_cols + ["split", "data_origin"]]], ignore_index=True)
    combined.to_csv(OUT_DIR / "combined_master_measurements.csv", index=False)
    class_map = read_csv_str(GENOTYPE_MAP)[["genotype_label", "class"]]
    breakdown = combined.merge(class_map, on="genotype_label", how="left")
    breakdown["class"] = breakdown["class"].replace("", "UNMAPPED_OR_BLANK").fillna("UNMAPPED_OR_BLANK")
    breakdown["split_status"] = breakdown["split"].replace("", "UNASSIGNED")
    breakdown = breakdown.groupby(["data_origin", "endpoint", "class", "split_status"], dropna=False).size().reset_index(name="rows")
    breakdown.to_csv(OUT_DIR / "combined_master_breakdown.csv", index=False)
    return combined


def write_report(path: Path, clean: pd.DataFrame, usable: pd.DataFrame, gate_rejected: pd.DataFrame, audit: pd.DataFrame, pairs: pd.DataFrame, registry_df: pd.DataFrame, split_summary: pd.DataFrame, unresolved: pd.DataFrame, combined: pd.DataFrame) -> None:
    lines = []
    lines.append("New literature data report")
    lines.append(f"SMILES resolved rows: {int(usable['canonical_smiles'].astype(str).str.strip().ne('').sum()) if len(usable) else 0}")
    lines.append(f"Unresolved structure groups: {len(unresolved)}")
    lines.append(f"Usable rows before overlap/holdout exclusion: {len(usable)}")
    lines.append(f"Clean net-new usable rows: {len(clean)}")
    lines.append(f"Gate rejected rows: {len(gate_rejected)}")
    if not audit.empty:
        lines.append(f"Already-present rows excluded: {int(audit['ALREADY_PRESENT'].sum())}")
        lines.append(f"Holdout compound rows excluded: {int(audit['HOLDOUT_COMPOUND_MATCH'].sum())}")
    lines.append("")
    lines.append("Rows by endpoint/class")
    if len(clean):
        lines.extend(clean.groupby(["endpoint", "class"], dropna=False).size().reset_index(name="rows").to_string(index=False).splitlines())
    lines.append("")
    lines.append("Rows by endpoint/genotype")
    if len(clean):
        lines.extend(clean.groupby(["endpoint", "genotype_label"], dropna=False).size().reset_index(name="rows").to_string(index=False).splitlines()[:30])
    lines.append("")
    lines.append(f"Delta pairs total: {len(pairs)}")
    if len(pairs):
        lines.extend(pairs.groupby(["endpoint", "class", "delta_kind"], dropna=False).size().reset_index(name="pairs").to_string(index=False).splitlines())
    lines.append("")
    lines.append("Registry")
    lines.extend(registry_df.to_string(index=False).splitlines()[:30])
    lines.append("")
    lines.append("Split summary")
    lines.extend(split_summary.to_string(index=False).splitlines()[:40])
    lines.append("")
    lines.append("Combined master by origin/split")
    if len(combined):
        combined_summary = combined.groupby(["data_origin", "split"], dropna=False).size().reset_index(name="rows")
        lines.extend(combined_summary.to_string(index=False).splitlines()[:20])
    path.write_text("\n".join(lines[:149]) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    before_hash = sha256_file(SPLIT_ASSIGNMENTS)
    candidates = assert_inputs()
    raw = load_candidates(candidates)
    skipped = raw[is_not_extractable(raw)].copy()
    extracted = raw[~is_not_extractable(raw)].copy()
    skipped.to_csv(OUT_DIR / "skipped_not_extractable.csv", index=False)
    valid, rejects = validate_rows(extracted)
    rejects.to_csv(OUT_DIR / "rejects.csv", index=False)
    resolved = resolve_structures(valid)
    unresolved = resolved[resolved["canonical_smiles"].astype(str).str.strip().eq("")].copy()
    unresolved_grouped = unresolved.groupby(["doi", "compound_label_in_paper", "compound_name", "structure_resolution_status"], dropna=False).size().reset_index(name="rows") if len(unresolved) else pd.DataFrame(columns=["doi", "compound_label_in_paper", "compound_name", "structure_resolution_status", "rows"])
    unresolved_grouped.to_csv(OUT_DIR / "unresolved.csv", index=False)
    class_map = read_csv_str(GENOTYPE_MAP)
    normalized = normalize_measurements(resolved, class_map)
    usable, gate_rejected = gate_rows(normalized)
    gate_rejected.to_csv(OUT_DIR / "gate_rejected.csv", index=False)
    audit, clean = overlap_audit(usable)
    audit.to_csv(OUT_DIR / "overlap_audit.csv", index=False)
    measurement_cols = ["row_id", "canonical_smiles", "inchikey14", "genotype_label", "class", "endpoint", "relation", "value_nM", "pActivity", "assay_format", "doi", "condition_tag", "atp_uM", "verification_status", "compound_label_in_paper", "compound_name", "chembl_compound_id", "smiles_source", "pair_group"]
    clean[measurement_cols].to_csv(OUT_DIR / "all_usable_measurements.csv", index=False)
    clean.loc[clean["endpoint"].eq("IC50"), measurement_cols].to_csv(OUT_DIR / "usable_ic50_measurements.csv", index=False)
    clean.loc[clean["endpoint"].isin(["Ki", "Kd"]), measurement_cols].to_csv(OUT_DIR / "usable_ki_kd_measurements.csv", index=False)
    combined = build_combined_master(clean)
    pairs = build_delta_pairs(clean)
    pairs.to_csv(OUT_DIR / "delta_pairs_new_all_endpoints.csv", index=False)
    (pairs[pairs["endpoint"].eq("IC50")] if not pairs.empty else pairs).to_csv(OUT_DIR / "delta_pairs_new_ic50.csv", index=False)
    reg = registry(extracted, resolved, usable, audit, clean)
    reg.to_csv(OUT_DIR / "new_docs_registry.csv", index=False)
    a, b, c, split_summary = split_configs(clean, pairs, sorted(set(extracted["doi"].map(norm_text))))
    a.to_csv(OUT_DIR / "split_extension_config_A.csv", index=False)
    b.to_csv(OUT_DIR / "split_extension_config_B.csv", index=False)
    c.to_csv(OUT_DIR / "split_extension_config_C_80_20.csv", index=False)
    verification_sample(clean).to_csv(OUT_DIR / "verification_sample.csv", index=False)
    write_report(OUT_DIR / "new_data_report.txt", clean, usable, gate_rejected, audit, pairs, reg, split_summary, unresolved_grouped, combined)
    after_hash = sha256_file(SPLIT_ASSIGNMENTS)
    print(f"split_assignments_sha256_before={before_hash}")
    print(f"split_assignments_sha256_after={after_hash}")
    if before_hash != after_hash:
        raise RuntimeError("split_assignments.csv changed during run")
    print(f"wrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
