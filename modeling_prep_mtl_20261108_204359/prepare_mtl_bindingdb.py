#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    RDKIT_AVAILABLE = True
except Exception:
    Chem = None
    rdFingerprintGenerator = None
    RDKIT_AVAILABLE = False


ENDPOINTS = {"IC50", "KI", "KD", "EC50"}
PX_ENDPOINTS = {"PIC50": "IC50", "PKI": "KI", "PKD": "KD", "PEC50": "EC50"}
ENDPOINT_COLS = {"IC50": "IC50 (nM)", "KI": "Ki (nM)", "KD": "Kd (nM)", "EC50": "EC50 (nM)"}
STATUS_ORDER = [
    "non_target", "unsupported_endpoint", "invalid_value_or_units", "censored",
    "ambiguous_genotype", "quarantined", "holdout_excluded", "duplicate_collapsed",
    "smiles_parse_failed", "eligible",
]
WT_LABELS = {"wt", "wild type", "wild-type", "wildtype", "egfr wt", "egfr wild type"}
MUT_RE = re.compile(r"\b[A-Z]\d{2,4}[A-Z]\b")
RANGE_RE = re.compile(r"\d+\s*[-,]\s*\d+")
GENO_ORDER = {"C797S": 0, "L858R": 1, "T790M": 2, "S768I": 3, "G719C": 4, "G719S": 5, "L861Q": 6}


def clean(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def norm(x) -> str:
    return re.sub(r"\s+", " ", clean(x).lower())


def read_csv_any(path: Path, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_zip_table(zip_path: Path, member: str, sep=",", nrows=None) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as fh:
        return pd.read_csv(fh, sep=sep, dtype=str, low_memory=False, nrows=nrows)


def zip_members(zip_path: Path) -> list[str]:
    if not zip_path.exists():
        return []
    with zipfile.ZipFile(zip_path) as zf:
        return zf.namelist()


def sha_key(*parts) -> str:
    return hashlib.sha1("|".join(clean(p) for p in parts).encode()).hexdigest()[:16]


def parse_value_relation(value, default_relation="="):
    s = clean(value)
    if not s or s.lower() in {"nan", "none", "null"}:
        return "", math.nan, "missing_value"
    s = s.replace(",", "")
    m = re.match(r"^(<=|>=|<|>|~|=)?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", s)
    if not m:
        return "", math.nan, "unparseable_value"
    rel = m.group(1) or default_relation
    try:
        val = float(m.group(2))
    except Exception:
        return rel, math.nan, "unparseable_value"
    if rel in {"<=", ">="}:
        # keep exact relation string, still censored later
        pass
    return rel, val, "ok"


def units_to_nm(value, units, header=""):
    rel, val, reason = parse_value_relation(value)
    if reason != "ok":
        return rel, math.nan, reason
    if not math.isfinite(val) or val <= 0:
        return rel, math.nan, "nonpositive_or_nonfinite"
    unit_text = norm(units)
    header_text = norm(header)
    if "(nm)" in header_text or unit_text in {"nm", "nanomolar", "nanomol/l", "6"}:
        return rel, val, "header_or_column_nm"
    if "(um)" in header_text or unit_text in {"um", "µm", "μm", "micromolar", "micromol/l", "5"}:
        return rel, val * 1000.0, "converted_um_to_nm"
    return rel, math.nan, "units_unresolved"


def px_to_nm(value):
    rel, val, reason = parse_value_relation(value)
    if reason != "ok":
        return rel, math.nan, reason
    if rel != "=":
        return rel, math.nan, "px_non_exact_not_converted"
    if not math.isfinite(val):
        return rel, math.nan, "px_nonfinite"
    return rel, 10 ** (9 - val), "converted_negative_log10_molar_to_nm"


def canonical_smiles(smiles):
    s = clean(smiles)
    if not s:
        return "", "", "missing_smiles"
    if not RDKIT_AVAILABLE:
        return s, "", "rdkit_unavailable"
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return "", "", "rdkit_parse_failed"
    return Chem.MolToSmiles(mol, isomericSmiles=True), Chem.MolToInchiKey(mol), ""


def pactivity(value_nm):
    try:
        v = float(value_nm)
        if math.isfinite(v) and v > 0:
            return -math.log10(v * 1e-9)
    except Exception:
        pass
    return math.nan


def normalize_organism(x):
    t = norm(x)
    if not t:
        return "human_or_unspecified"
    if t in {"human", "homo sapiens"} or "homo sapiens" in t:
        return "human"
    return t


def target_gate(target_name, organism="", chain_count=""):
    target = norm(target_name)
    org = normalize_organism(organism)
    if clean(chain_count):
        try:
            if float(clean(chain_count)) > 1:
                return False, "multichain_target"
        except Exception:
            pass
    if any(k in target for k in ["erbb2", "her2", "erbb3", "erbb4", "vegfr", "braf", "alk", "panel"]):
        return False, "non_egfr_or_panel_target"
    if not any(k in target for k in ["epidermal growth factor receptor", "egfr", "egf-r", "erbb1"]):
        return False, "egfr_not_evident"
    if org not in {"human", "human_or_unspecified"}:
        return False, "nonhuman_organism"
    return True, "egfr_single_human_or_unspecified"


def bracket_text(target):
    m = re.search(r"\[([^\]]+)\]", clean(target))
    return m.group(1).strip() if m else ""


def sorted_tokens(tokens):
    uniq = list(dict.fromkeys([t.upper() for t in tokens]))
    return "+".join(sorted(uniq, key=lambda t: (GENO_ORDER.get(t, 999), t)))


def parse_bindingdb_genotype(target):
    br = bracket_text(target)
    if not br:
        return "UNANNOTATED", "UNANNOTATED", ""
    tokens = MUT_RE.findall(br)
    has_construct = bool(RANGE_RE.search(br) or re.search(r"del|ins|'|trunc|domain|residue", br, re.I))
    if tokens and not has_construct:
        return "MUTANT", sorted_tokens(tokens), br
    if tokens and has_construct:
        return "MUTANT_CONSTRUCT", br, br
    if not tokens and br:
        if re.search(r"[A-Z]\d{2,4}|\d{2,4}[A-Z]", br, re.I) and not RANGE_RE.search(br):
            return "AMBIGUOUS", br, br
        return "CONSTRUCT_ONLY", br, br
    return "AMBIGUOUS", br, br


def parse_existing_genotype(genotype, assay_text=""):
    g = clean(genotype)
    assay_tokens = set(MUT_RE.findall(clean(assay_text)))
    if not g or g.upper() in {"UNLABELED", "UNANNOTATED", "NONE", "NAN"}:
        return "UNANNOTATED", "UNANNOTATED", ""
    if norm(g) in WT_LABELS:
        if assay_tokens:
            return "AMBIGUOUS", g, "wt_label_conflicts_with_mutation_text"
        return "WT", "WT", ""
    if g.upper() == "WT":
        if assay_tokens:
            return "AMBIGUOUS", g, "wt_label_conflicts_with_mutation_text"
        return "WT", "WT", ""
    return "MUTANT", g, ""


def assay_format_from_text(*texts):
    blob = " ".join(norm(t) for t in texts if clean(t))
    if any(k in blob for k in ["cell", "cellular", "a431", "h1975", "pc9", "hcc", "ba/f3", "hek", "proliferation"]):
        return "cellular"
    if any(k in blob for k in ["biochemical", "enzyme", "enzymatic", "kinase", "protein format", "single protein", "purified"]):
        return "biochemical"
    return "unknown"


def add_manifest(rows, source, path, loaded, raw_rows, measurement_rows, role, members="", note=""):
    rows.append({
        "source": source, "path": str(path), "loaded": loaded, "raw_rows": raw_rows,
        "measurement_rows_after_expansion": measurement_rows, "role": role,
        "zip_members_read": members, "note": note,
    })


def original_measurements(project):
    path = project / "Data" / "00-egfr_capstone_data_package_v2" / "egfr_chembl37_labeled.csv"
    df = read_csv_any(path, dtype=str, low_memory=False)
    rows = []
    for i, r in df.iterrows():
        standard_type_raw = clean(r.get("standard_type"))
        stype = standard_type_raw.upper()
        standard_relation = relation_clean(clean(r.get("standard_relation")))
        if stype in PX_ENDPOINTS and standard_relation == "=":
            endpoint = PX_ENDPOINTS[stype]
            rel, value_nm, unit_status = px_to_nm(r.get("standard_value"))
        else:
            endpoint = stype
            rel, value_nm, unit_status = units_to_nm(r.get("standard_value"), r.get("standard_units"), "")
        can, ik, smiles_issue = canonical_smiles(r.get("canonical_smiles"))
        gs, gl, gflag = parse_existing_genotype(r.get("genotype"), r.get("assay_description"))
        organism = "human_or_unspecified"
        # The source package identifies this file as ChEMBL_37 CHEMBL203 human EGFR activity rows.
        # Do not re-apply BindingDB-style assay-text keyword vetoes to this curated pool.
        target_ok, target_reason = True, "package_provenance_CHEMBL203_EGFR_confirmed"
        measurement_key = f"chembl37:{clean(r.get('activity_id')) or i}:{endpoint or 'UNKNOWN'}:1"
        rows.append({
            "source_db": "chembl37", "source_name": "original_labeled_pool", "source_file": str(path),
            "source_record_id": clean(r.get("activity_id")) or f"row{i}", "measurement_key": measurement_key,
            "document_key": clean(r.get("document_chembl_id")), "chembl_document_id": clean(r.get("document_chembl_id")),
            "doi": "", "pmid": "", "patent_id": "", "compound_chembl_id": clean(r.get("molecule_chembl_id")),
            "inchikey": ik, "smiles_raw": clean(r.get("canonical_smiles")), "smiles_canonical": can,
            "endpoint": endpoint, "relation": relation_clean(standard_relation or rel), "value_nM": value_nm,
            "units_raw": clean(r.get("standard_units")), "unit_evidence": unit_status, "standard_type_raw": standard_type_raw,
            "target_name_raw": clean(r.get("assay_description")), "organism": organism,
            "genotype_raw": clean(r.get("genotype")), "genotype_label": gl, "genotype_status": gs, "genotype_conflict": gflag,
            "assay_format": assay_format_from_text(r.get("assay_description"), r.get("bao_label"), r.get("assay_type")),
            "condition_metadata": json.dumps({"assay_description": clean(r.get("assay_description")), "bao_label": clean(r.get("bao_label")), "assay_chembl_id": clean(r.get("assay_chembl_id")), "atp_conc_nM": clean(r.get("atp_conc_nM")), "atp_raw": clean(r.get("atp_raw"))}, sort_keys=True),
            "target_gate_pass": target_ok, "target_gate_reason": target_reason,
            "smiles_issue": smiles_issue, "lineage": "original_activity_id", "collapsed_into": "",
            "secondary_flags": "", "primary_status": "",
        })
    return pd.DataFrame(rows), path, len(df)


def relation_clean(rel):
    rel = clean(rel)
    if rel in {"=", "<", ">", "<=", ">=", "~"}:
        return rel
    if not rel:
        return "~"
    return rel


def bindingdb_measurements(zip_path, member, source_db, source_name, docs_bridge=None, training_source=True):
    df = read_zip_table(zip_path, member, sep="\t")
    rows = []
    for i, r in df.iterrows():
        rid = clean(r.get("BindingDB Reactant_set_id")) or f"row{i}"
        target = clean(r.get("Target Name"))
        org = normalize_organism(r.get("Target Source Organism According to Curator or DataSource"))
        chain_count = clean(r.get("Number of Protein Chains in Target (>1 implies a multichain complex)"))
        target_ok, target_reason = target_gate(target, org, chain_count)
        gs, gl, bracket = parse_bindingdb_genotype(target)
        can, ik_from_smiles, smiles_issue = canonical_smiles(r.get("Ligand SMILES"))
        ik = clean(r.get("Ligand InChI Key")) or ik_from_smiles
        chembl_ligand = clean(r.get("ChEMBL ID of Ligand"))
        doi = clean(r.get("Article DOI")) or clean(r.get("BindingDB Entry DOI"))
        pmid = clean(r.get("PMID"))
        patent = clean(r.get("Patent Number"))
        chembl_doc = ""
        if docs_bridge is not None:
            chembl_doc = docs_bridge.get(("doi", doi.lower()), "") or docs_bridge.get(("pubmed_id", pmid), "") or docs_bridge.get(("patent_id", patent), "")
        doc_key = chembl_doc or doi or (f"PMID:{pmid}" if pmid else "") or patent
        for ep_index, (endpoint, col) in enumerate(ENDPOINT_COLS.items(), start=1):
            raw_value = clean(r.get(col))
            if not raw_value:
                continue
            rel, value_nm, unit_status = units_to_nm(raw_value, "", col)
            measurement_key = f"{source_db}:{rid}:{endpoint}:{ep_index}"
            rows.append({
                "source_db": source_db, "source_name": source_name, "source_file": f"{zip_path}:{member}",
                "source_record_id": rid, "measurement_key": measurement_key,
                "document_key": doc_key, "chembl_document_id": chembl_doc, "doi": doi, "pmid": pmid, "patent_id": patent,
                "compound_chembl_id": chembl_ligand, "inchikey": ik, "smiles_raw": clean(r.get("Ligand SMILES")), "smiles_canonical": can,
                "endpoint": endpoint, "relation": relation_clean(rel), "value_nM": value_nm, "units_raw": "nM_from_header", "unit_evidence": unit_status,
                "target_name_raw": target, "organism": org, "genotype_raw": bracket, "genotype_label": gl, "genotype_status": gs, "genotype_conflict": "",
                "assay_format": "unknown", "condition_metadata": json.dumps({"target_name": target, "pH": clean(r.get("pH")), "Temp (C)": clean(r.get("Temp (C)")), "institution": clean(r.get("Institution")), "curation_source": clean(r.get("Curation/DataSource"))}, sort_keys=True),
                "target_gate_pass": target_ok, "target_gate_reason": target_reason,
                "smiles_issue": smiles_issue, "lineage": "bindingdb_raw_measurement" if training_source else "bindingdb_chembl_imported_comparison_only", "collapsed_into": "",
                "secondary_flags": "comparison_only" if not training_source else "", "primary_status": "",
            })
    return pd.DataFrame(rows), len(df)


def docs_bridge_from_zip(zip_path):
    df = read_zip_table(zip_path, "chembl_docs.csv", sep=",")
    bridge = {}
    for _, r in df.iterrows():
        doc = clean(r.get("document_chembl_id"))
        if not doc:
            continue
        for col in ["doi", "pubmed_id", "patent_id"]:
            val = clean(r.get(col))
            if val:
                key = val.lower() if col == "doi" else val
                bridge.setdefault((col, key), doc)
    return bridge, len(df)


def load_reference_files(project):
    primary = read_csv_any(project / "modeling_prep_v3" / "modeling_pairs_primary.csv", dtype=str, low_memory=False)
    q = read_csv_any(project / "modeling_prep_v3" / "quarantine.csv", dtype=str, low_memory=False)
    split = read_csv_any(project / "modeling_prep_v3" / "split_assignment.csv", dtype=str)
    pairs = read_csv_any(project / "Data" / "00-egfr_capstone_data_package_v2" / "egfr_chembl37_wt_mutant_pairs_v3c.csv", dtype=str, low_memory=False)
    return primary, q, split, pairs


def identity_keys(row):
    keys = []
    for prefix, col in [("CHEMBL", "compound_chembl_id"), ("IK", "inchikey"), ("SMILES", "smiles_canonical")]:
        val = clean(row.get(col))
        if val:
            keys.append(f"{prefix}:{val}")
    return keys


def build_identity_bridges(ledger):
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra if ra < rb else rb
            parent[ra] = parent[rb]
    for _, row in ledger.iterrows():
        keys = identity_keys(row)
        for k in keys:
            find(k)
        for k in keys[1:]:
            union(keys[0], k)
    resolved = []
    unresolved = []
    allkeys = []
    for _, row in ledger.iterrows():
        keys = identity_keys(row)
        allkeys.append(";".join(keys))
        if keys:
            resolved.append(find(keys[0]))
            unresolved.append(False)
        else:
            resolved.append("")
            unresolved.append(True)
    ledger["identity_keys"] = allkeys
    ledger["resolved_compound_id"] = resolved
    ledger["identity_unresolved"] = unresolved
    return ledger


def holdout_sets(primary):
    held = primary[primary["split"].isin(["val", "test"])]
    train = primary[primary["split"].eq("train")]
    docs = set()
    for col in ["document_chembl_id", "mut_lab_document_chembl_id", "ref_lab_document_chembl_id"]:
        if col in primary.columns:
            docs |= {clean(x) for x in held[col].dropna().unique() if clean(x)}
    held_chembl = {f"CHEMBL:{clean(x)}" for x in held.get("molecule_chembl_id", pd.Series(dtype=str)).dropna() if clean(x)}
    train_chembl = {f"CHEMBL:{clean(x)}" for x in train.get("molecule_chembl_id", pd.Series(dtype=str)).dropna() if clean(x)}
    return docs, held_chembl, train_chembl


def assign_statuses(ledger, quarantine, held_docs, held_compound_resolved):
    q_ids = set()
    q_reason = {}
    for _, r in quarantine.iterrows():
        for col in ["mut_activity_id", "ref_activity_id"]:
            aid = clean(r.get(col))
            if aid:
                q_ids.add(aid)
                q_reason[aid] = clean(r.get("quarantine_reason")) or "quarantined"
    ledger["quarantine_reason"] = ledger["source_record_id"].map(lambda x: q_reason.get(clean(x), ""))
    ledger["quarantine_hit"] = ledger["source_record_id"].isin(q_ids)
    ledger["holdout_doc_overlap"] = ledger["chembl_document_id"].isin(held_docs) | ledger["document_key"].isin(held_docs)
    ledger["holdout_compound_overlap"] = ledger["resolved_compound_id"].isin(held_compound_resolved)
    ledger["duplicate_key_seen"] = ledger.duplicated("measurement_key", keep="first")
    ledger.loc[ledger["duplicate_key_seen"], "collapsed_into"] = ledger.loc[ledger["duplicate_key_seen"], "measurement_key"]
    statuses = []
    for _, r in ledger.iterrows():
        if not bool(r["target_gate_pass"]):
            st = "non_target"
        elif clean(r["endpoint"]) not in ENDPOINTS:
            st = "unsupported_endpoint"
        elif not isinstance(r["value_nM"], (int, float)) or not math.isfinite(float(r["value_nM"])) or float(r["value_nM"]) <= 0:
            st = "invalid_value_or_units"
        elif clean(r["relation"]) != "=":
            st = "censored"
        elif clean(r["genotype_status"]) == "AMBIGUOUS":
            st = "ambiguous_genotype"
        elif bool(r["quarantine_hit"]):
            st = "quarantined"
        elif bool(r["holdout_doc_overlap"]) or bool(r["holdout_compound_overlap"]):
            st = "holdout_excluded"
        elif bool(r["duplicate_key_seen"]):
            st = "duplicate_collapsed"
        elif clean(r["smiles_issue"]):
            st = "smiles_parse_failed"
        else:
            st = "eligible"
        statuses.append(st)
    ledger["primary_status"] = statuses
    ledger["pActivity"] = ledger["value_nM"].map(pactivity)
    ledger["task_key"] = ledger.apply(lambda r: f"{r['genotype_status']}|{r['genotype_label']}|{r['endpoint']}|{r['assay_format']}", axis=1)
    return ledger


def task_filename(task_key):
    safe = re.sub(r"[^A-Za-z0-9_.+-]+", "_", task_key).strip("_")
    if len(safe) > 160:
        safe = safe[:130] + "_" + sha_key(safe)
    return f"potency_{safe}.csv"


def md_table(df, max_rows=40):
    if df is None or df.empty:
        return "No rows."
    v = df.head(max_rows)
    cols = list(v.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in v.iterrows():
        lines.append("| " + " | ".join(str(r.get(c, "")).replace("|", "\\|") for c in cols) + " |")
    if len(df) > max_rows:
        lines.append(f"\nShowing first {max_rows} of {len(df)} rows.")
    return "\n".join(lines)


def write_arrays(out, train, task_manifest):
    if not RDKIT_AVAILABLE:
        pd.DataFrame().to_csv(out / "row_manifest.csv", index=False)
        return False, 0, "RDKit unavailable; arrays not produced"
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    task_to_idx = {t: i for i, t in enumerate(task_manifest["task_key"].tolist())}
    X, Y, M, manifest = [], [], [], []
    for row_idx, (_, r) in enumerate(train.iterrows()):
        mol = Chem.MolFromSmiles(clean(r["smiles_canonical"]) or clean(r["smiles_raw"]))
        if mol is None:
            continue
        fp = np.asarray(fpgen.GetFingerprintAsNumPy(mol), dtype=np.int8)
        yrow = np.zeros(len(task_manifest), dtype=np.float32)
        mrow = np.zeros(len(task_manifest), dtype=np.int8)
        ti = task_to_idx[r["task_key"]]
        yrow[ti] = float(r["pActivity"])
        mrow[ti] = 1
        array_idx = len(X)
        X.append(fp); Y.append(yrow); M.append(mrow)
        manifest.append({
            "row_index": len(manifest), "array_row_index": array_idx, "source_name": r["source_name"],
            "measurement_key": r["measurement_key"], "document_key": r["document_key"],
            "resolved_compound_id": r["resolved_compound_id"], "genotype_status": r["genotype_status"],
            "genotype_label": r["genotype_label"], "task_key": r["task_key"], "value_nM": r["value_nM"],
            "pActivity": r["pActivity"],
        })
    if X:
        np.savez_compressed(out / "mtl_training_matrices.npz", X=np.vstack(X), Y=np.vstack(Y), M=np.vstack(M), task_keys=np.array(task_manifest["task_key"].tolist(), dtype=object))
    pd.DataFrame(manifest).to_csv(out / "row_manifest.csv", index=False)
    return True, len(manifest), "RDKit available; arrays produced"


def previous_counts(prev_summary):
    text = prev_summary.read_text(errors="replace") if prev_summary.exists() else ""
    def grab(pattern):
        m = re.search(pattern, text)
        return int(m.group(1).replace(",", "")) if m else None
    return {
        "ledger": grab(r"Ledger rows: ([\d,]+)"),
        "training_eligible": grab(r"Training-eligible[^:]*: ([\d,]+)"),
        "tasks": grab(r"Task files written: ([\d,]+)"),
        "duplicate_collapsed": grab(r"Duplicate collapsed rows: ([\d,]+)"),
        "holdout_exclusions": grab(r"Holdout exclusions: ([\d,]+)"),
        "still_quarantined": grab(r"Still-quarantined rows excluded: ([\d,]+)"),
        "candidate_pairs": grab(r"Candidate mutant x unannotated-reference[^:]*: ([\d,]+)"),
    }


def ledger_metric_counts(path: Path):
    if not path.exists():
        return {}
    df = read_csv_any(path, dtype=str, low_memory=False)
    if "primary_status" in df.columns:
        training_count = int(df["primary_status"].eq("eligible").sum())
    elif "training_eligible" in df.columns:
        training_count = int(df["training_eligible"].astype(str).str.lower().isin(["true", "1", "yes"]).sum())
    else:
        training_count = "NA"
    out = {"ledger": len(df), "training_eligible": training_count}
    for status in STATUS_ORDER:
        out[f"status:{status}"] = int(df["primary_status"].eq(status).sum()) if "primary_status" in df.columns else "NA"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    project = Path(args.project_root).resolve()
    out = Path(args.out_dir).resolve()
    (out / "tasks").mkdir(parents=True, exist_ok=True)

    manifest = []
    step0_notes = []
    prev_script = project / "modeling_prep_mtl_20261108_200418" / "prepare_mtl_inputs.py"
    prev_summary = project / "modeling_prep_mtl_20261108_200418" / "summary.md"
    prev_manifest = project / "modeling_prep_mtl_20261108_200418" / "input_manifest.csv"
    step0_notes.append("Previous timestamped script is a wrapper over `modeling_prep_mtl/prepare_mtl_inputs.py`; it loaded ChEMBL labeled rows, Claude inventory pools, PubChem local rows, and attempted generic ZIP normalization. It deduplicated by projected document/compound/genotype/endpoint/relation/value/assay/condition keys, excluded val/test document or compound overlaps, defined tasks as genotype_status|genotype_label|endpoint|assay_format, and built radius-2 2048-bit Morgan arrays when RDKit was available.")
    step0_notes.append("Previous discovery searched ZIPs by broad content/name heuristics. Now that `EGFR_patents_pack.zip`, `EGFR_articles_docs_pack.zip`, and `EGFR_chembl_imported_pack.zip` are in the project root, exact-path loading finds them. Why the previous run missed them is unknown from code alone; its manifest recorded them as not found at that time.")
    claude_zip = project / "claude_zip.zip"
    claude_members = zip_members(claude_zip)
    step0_notes.append("`claude_zip.zip` members: " + ", ".join(claude_members) + ". These are processing scripts plus comparison/provenance/exclusion logs. They do not contain full raw BindingDB endpoint-wide measurement TSVs, so this run treats them as reference/provenance and loads raw measurements from the three BindingDB packs instead.")
    with zipfile.ZipFile(project / "EGFR_patents_pack.zip") as zf:
        readme = zf.read("README_EGFR_acquisition_pack.txt").decode("utf-8", "replace")
    step0_notes.append("Patent-pack README states the files are coarse EGFR candidate pools from BindingDB; target-name matches need strict EGFR gating, BindingDB endpoint columns are nM, and unbracketed target rows are not confirmed WT.")

    # Repair-specific diagnostics from the previous combined run and local package evidence.
    old_ledger_path = project / "modeling_prep_mtl_20261108_202106" / "measurements_ledger.csv"
    old_ledger = read_csv_any(old_ledger_path, dtype=str, low_memory=False) if old_ledger_path.exists() else pd.DataFrame()
    old_pool_non_target = old_ledger[(old_ledger.get("source_db", "") == "chembl37") & (old_ledger.get("primary_status", "") == "non_target")].copy() if not old_ledger.empty else pd.DataFrame()
    old_pool_unsupported = old_ledger[(old_ledger.get("source_db", "") == "chembl37") & (old_ledger.get("primary_status", "") == "unsupported_endpoint")].copy() if not old_ledger.empty else pd.DataFrame()
    pool_provenance_status = "EGFR-CONFIRMED"
    pool_provenance_evidence = "Data/00-egfr_capstone_data_package_v2/LATEST_MANIFEST.md line 5: egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows); FEASIBILITY_REPORT_v5 line 2: full ChEMBL_37 EGFR pull."
    rescue_class_counts = pd.DataFrame([
        {"rescue_class": "STAY_EXCLUDED_different_single_target", "rows": 0, "evidence": "none under confirmed CHEMBL203 package provenance"},
        {"rescue_class": "STAY_EXCLUDED_genuine_panel_measurement", "rows": 0, "evidence": "none; panel/counter-screen mentions are not treated as row-level panel measurements"},
        {"rescue_class": "RESCUE_package_EGFR_confirmed", "rows": len(old_pool_non_target), "evidence": pool_provenance_evidence},
    ])
    unsupported_before = old_pool_unsupported.assign(standard_type_norm=old_pool_unsupported["endpoint"].map(lambda x: clean(x).upper())).groupby("standard_type_norm", dropna=False).size().reset_index(name="before_rows").rename(columns={"standard_type_norm": "standard_type"}) if not old_pool_unsupported.empty else pd.DataFrame(columns=["standard_type", "before_rows"])
    print(f"POOL_PROVENANCE: {pool_provenance_status}")
    print("Original-pool non_target rescue classes BEFORE outputs:")
    print(rescue_class_counts.to_string(index=False))
    print("Original-pool unsupported standard_type breakdown BEFORE outputs:")
    print(unsupported_before.to_string(index=False) if not unsupported_before.empty else "No unsupported original-pool rows found in previous ledger")

    add_manifest(manifest, "previous_prepare_script", prev_script, prev_script.exists(), 0, 0, "read_reference", note="read before writing fresh pipeline")
    add_manifest(manifest, "previous_summary", prev_summary, prev_summary.exists(), 0, 0, "read_reference")
    add_manifest(manifest, "previous_manifest", prev_manifest, prev_manifest.exists(), 0, 0, "read_reference")
    add_manifest(manifest, "claude_zip", claude_zip, claude_zip.exists(), "", 0, "provenance_only", members=";".join(claude_members))

    primary, quarantine, split_assignment, pairs_v3c = load_reference_files(project)
    held_docs, held_chembl_keys, train_chembl_keys = holdout_sets(primary)

    ledger_parts = []
    orig, orig_path, orig_raw = original_measurements(project)
    raw_orig_df = read_csv_any(orig_path, dtype=str, low_memory=False)
    variant_nonnull_count = int(raw_orig_df["assay_variant_mutation"].map(clean).ne("").sum()) if "assay_variant_mutation" in raw_orig_df.columns else 0
    confidence_distribution = raw_orig_df["assay_confidence_score"].fillna("MISSING").astype(str).value_counts(dropna=False).reset_index()
    confidence_distribution.columns = ["assay_confidence_score", "rows"]
    ledger_parts.append(orig)
    add_manifest(manifest, "original_labeled_pool", orig_path, True, orig_raw, len(orig), "measurement_source")

    docs_bridge, docs_rows = docs_bridge_from_zip(project / "EGFR_articles_docs_pack.zip")
    add_manifest(manifest, "chembl_docs", project / "EGFR_articles_docs_pack.zip", True, docs_rows, 0, "document_bridge", members="chembl_docs.csv")

    patents, patents_raw = bindingdb_measurements(project / "EGFR_patents_pack.zip", "EGFR_BindingDB_patents.tsv", "bindingdb_patents", "BindingDB patents", docs_bridge, True)
    articles, articles_raw = bindingdb_measurements(project / "EGFR_articles_docs_pack.zip", "EGFR_BindingDB_articles.tsv", "bindingdb_articles", "BindingDB articles", docs_bridge, True)
    imported, imported_raw = bindingdb_measurements(project / "EGFR_chembl_imported_pack.zip", "EGFR_BindingDB_chembl_imported.tsv", "bindingdb_chembl_imported", "BindingDB ChEMBL imported", docs_bridge, False)
    ledger_parts.extend([patents, articles])
    add_manifest(manifest, "bindingdb_patents", project / "EGFR_patents_pack.zip", True, patents_raw, len(patents), "measurement_source", members="EGFR_BindingDB_patents.tsv;README_EGFR_acquisition_pack.txt")
    add_manifest(manifest, "bindingdb_articles", project / "EGFR_articles_docs_pack.zip", True, articles_raw, len(articles), "measurement_source", members="EGFR_BindingDB_articles.tsv;chembl_docs.csv")
    add_manifest(manifest, "bindingdb_chembl_imported", project / "EGFR_chembl_imported_pack.zip", True, imported_raw, 0, "comparison_only", members="EGFR_BindingDB_chembl_imported.tsv", note=f"expanded comparison measurements={len(imported)} not added to training ledger")

    ledger = pd.concat(ledger_parts, ignore_index=True, sort=False)
    ledger = build_identity_bridges(ledger)
    # Resolve heldout ChEMBL keys through bridge.
    held_resolved = set(ledger.loc[ledger["identity_keys"].map(lambda s: any(k in held_chembl_keys for k in clean(s).split(";") if k)), "resolved_compound_id"])
    train_resolved = set(ledger.loc[ledger["identity_keys"].map(lambda s: any(k in train_chembl_keys for k in clean(s).split(";") if k)), "resolved_compound_id"])
    benchmark_overlap = len(held_resolved & train_resolved)
    ledger = assign_statuses(ledger, quarantine, held_docs, held_resolved)

    unsupported_after_src = ledger[(ledger["source_db"].eq("chembl37")) & (ledger["primary_status"].eq("unsupported_endpoint"))].copy()
    unsupported_after = unsupported_after_src.assign(standard_type=unsupported_after_src["standard_type_raw"].map(lambda x: clean(x).upper())).groupby("standard_type", dropna=False).size().reset_index(name="after_rows")
    unsupported_type_breakdown = unsupported_before.merge(unsupported_after, on="standard_type", how="outer").fillna(0)
    for col in ["before_rows", "after_rows"]:
        if col in unsupported_type_breakdown.columns:
            unsupported_type_breakdown[col] = unsupported_type_breakdown[col].astype(int)
    unsupported_type_breakdown.to_csv(out / "unsupported_endpoint_breakdown.csv", index=False)
    rescue_class_counts.to_csv(out / "pool_target_rescue_class_counts.csv", index=False)

    old_rescue_ids = set(old_pool_non_target.get("source_record_id", pd.Series(dtype=str)).astype(str)) if not old_pool_non_target.empty else set()
    rescued_now = ledger[(ledger["source_db"].eq("chembl37")) & (ledger["source_record_id"].astype(str).isin(old_rescue_ids))].copy()
    rescued_now["rescue_class"] = "RESCUE_package_EGFR_confirmed"
    rescued_now["rescue_evidence"] = pool_provenance_evidence
    rescued_now.to_csv(out / "pool_target_rescued_rows.csv", index=False)
    rescued_sample = rescued_now.sample(min(10, len(rescued_now)), random_state=23) if len(rescued_now) else pd.DataFrame()
    rescued_sample.to_csv(out / "pool_target_rescue_sample.csv", index=False)

    pchembl_by_activity = raw_orig_df.set_index(raw_orig_df["activity_id"].astype(str))["pchembl_value"].map(clean).to_dict() if {"activity_id", "pchembl_value"}.issubset(raw_orig_df.columns) else {}
    excluded_chembl = ledger[(ledger["source_db"].eq("chembl37")) & (~ledger["primary_status"].eq("eligible"))].copy()
    excluded_with_pchembl = int(excluded_chembl["source_record_id"].astype(str).map(lambda x: bool(pchembl_by_activity.get(x, ""))).sum()) if len(excluded_chembl) else 0

    # Possible overlap: same document and identity across sources, but no collapse.
    poss = []
    eval_rows = ledger[ledger["resolved_compound_id"].ne("") & ledger["document_key"].ne("")]
    for (doc, comp), grp in eval_rows.groupby(["document_key", "resolved_compound_id"], dropna=False):
        if grp["source_db"].nunique() > 1:
            poss.append({"document_key": doc, "resolved_compound_id": comp, "source_dbs": ";".join(sorted(grp["source_db"].unique())), "measurement_keys": ";".join(grp["measurement_key"].head(50)), "rows": len(grp), "possible_overlap_reason": "same_document_and_compound_without_measurement_level_import_lineage"})
    possible_overlap = pd.DataFrame(poss)
    if not possible_overlap.empty:
        overlap_keys = set(possible_overlap["document_key"].astype(str) + "|" + possible_overlap["resolved_compound_id"].astype(str))
        ledger["possible_overlap"] = (ledger["document_key"].astype(str) + "|" + ledger["resolved_compound_id"].astype(str)).isin(overlap_keys)
    else:
        ledger["possible_overlap"] = False

    # Same-fields-distinct-ids across all BindingDB raw/comparison expansions.
    all_bdb = pd.concat([patents, articles, imported], ignore_index=True, sort=False)
    all_bdb = build_identity_bridges(all_bdb)
    same_rows = []
    if not all_bdb.empty:
        all_bdb["same_field_key"] = all_bdb.apply(lambda r: "|".join([clean(r.get("document_key")), clean(r.get("resolved_compound_id")), clean(r.get("target_name_raw")), clean(r.get("endpoint")), clean(r.get("relation")), str(r.get("value_nM")), clean(json.loads(r.get("condition_metadata", "{}") or "{}").get("pH", "")) if clean(r.get("condition_metadata")) else "", clean(json.loads(r.get("condition_metadata", "{}") or "{}").get("Temp (C)", "")) if clean(r.get("condition_metadata")) else ""]), axis=1)
        for key, grp in all_bdb.groupby("same_field_key"):
            ids = sorted(set(grp["source_record_id"].astype(str)))
            if len(ids) > 1:
                same_rows.append({"shared_field_key": key, "distinct_reactant_set_ids": ";".join(ids[:100]), "n_distinct_ids": len(ids), "source_dbs": ";".join(sorted(set(grp["source_db"].astype(str)))), "status": "unresolved_possibly_distinct_experiments_or_duplicate_curation"})
    same_fields = pd.DataFrame(same_rows)

    # Candidate pairs from component measurements; do not affect eligibility.
    cand_rows = []
    exact_ic50 = ledger[(ledger["endpoint"].eq("IC50")) & (ledger["relation"].eq("=")) & ledger["value_nM"].map(lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x > 0)]
    for (doc, comp), grp in exact_ic50.groupby(["document_key", "resolved_compound_id"], dropna=False):
        if not clean(doc) or not clean(comp):
            continue
        muts = grp[grp["genotype_status"].isin(["MUTANT", "MUTANT_CONSTRUCT"])]
        refs = grp[grp["genotype_status"].eq("UNANNOTATED")]
        for _, m in muts.iterrows():
            for _, ref in refs.iterrows():
                cand_rows.append({"document_key": doc, "resolved_compound_id": comp, "mutant_measurement_key": m["measurement_key"], "reference_measurement_key": ref["measurement_key"], "mutant_genotype_status": m["genotype_status"], "mutant_genotype_label": m["genotype_label"], "mutant_value_nM": m["value_nM"], "reference_value_nM": ref["value_nM"], "ratio_mut_over_ref": float(m["value_nM"]) / float(ref["value_nM"]) if float(ref["value_nM"]) > 0 else math.nan, "wt_unverified": True, "assay_format": m["assay_format"], "candidate_only_not_benchmark": True})
    candidate_pairs = pd.DataFrame(cand_rows)
    ledger["candidate_pair_member"] = ledger["measurement_key"].isin(set(candidate_pairs.get("mutant_measurement_key", [])) | set(candidate_pairs.get("reference_measurement_key", []))) if not candidate_pairs.empty else False
    ledger["secondary_flags"] = ledger.apply(lambda r: ";".join([flag for flag, cond in [("identity_unresolved", r["identity_unresolved"]), ("possible_overlap", r["possible_overlap"]), ("candidate_pair_member", r["candidate_pair_member"])] if cond]), axis=1)

    # Write ledgers and exclusions.
    ledger.to_csv(out / "measurements_ledger.csv", index=False)
    ledger[ledger["primary_status"].eq("non_target")].to_csv(out / "excluded_non_target.csv", index=False)
    ledger[ledger["primary_status"].isin(["unsupported_endpoint", "invalid_value_or_units"])].to_csv(out / "excluded_invalid_values.csv", index=False)
    ledger[ledger["primary_status"].eq("censored")].to_csv(out / "excluded_censored.csv", index=False)
    ledger[ledger["primary_status"].eq("ambiguous_genotype")].to_csv(out / "excluded_ambiguous_genotype.csv", index=False)
    ledger[ledger["primary_status"].eq("holdout_excluded")].to_csv(out / "excluded_holdout_overlap.csv", index=False)
    ledger[ledger["primary_status"].eq("quarantined")].to_csv(out / "still_quarantined.csv", index=False)
    same_fields.to_csv(out / "same_fields_distinct_ids.csv", index=False)
    possible_overlap.to_csv(out / "possible_overlap.csv", index=False)
    candidate_pairs.to_csv(out / "candidate_pairs_new.csv", index=False)
    pd.DataFrame(manifest).to_csv(out / "input_manifest.csv", index=False)

    # Tasks.
    train = ledger[ledger["primary_status"].eq("eligible")].copy()
    task_rows = []
    for task, grp in train.groupby("task_key", dropna=False):
        status, label, endpoint, fmt = task.split("|", 3)
        fname = task_filename(task)
        grp.to_csv(out / "tasks" / fname, index=False)
        task_rows.append({"task_key": task, "task_file": fname, "genotype_status": status, "genotype_label": label, "endpoint": endpoint, "assay_format": fmt, "row_count": len(grp)})
    task_manifest = pd.DataFrame(task_rows).sort_values("row_count", ascending=False) if task_rows else pd.DataFrame(columns=["task_key", "task_file", "genotype_status", "genotype_label", "endpoint", "assay_format", "row_count"])
    task_manifest.to_csv(out / "task_manifest.csv", index=False)
    arrays_ok, array_rows, array_note = write_arrays(out, train, task_manifest)

    # Verification.
    status_counts = ledger["primary_status"].value_counts().reindex(STATUS_ORDER, fill_value=0).reset_index()
    status_counts.columns = ["primary_status", "rows"]
    verifications = []
    def v(name, ok, detail):
        verifications.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    v("primary_status_accounting", int(status_counts["rows"].sum()) == len(ledger), f"status_sum={int(status_counts['rows'].sum())}; measurement_rows={len(ledger)}")
    row_manifest = read_csv_any(out / "row_manifest.csv") if (out / "row_manifest.csv").exists() else pd.DataFrame()
    if (out / "mtl_training_matrices.npz").exists():
        npz = np.load(out / "mtl_training_matrices.npz", allow_pickle=True)
        y_shape = npz["Y"].shape; m_shape = npz["M"].shape; x_rows = npz["X"].shape[0]
    else:
        y_shape = m_shape = (0, 0); x_rows = 0
    v("array_row_alignment", len(train) == len(row_manifest) == x_rows, f"eligible={len(train)}; row_manifest={len(row_manifest)}; X_rows={x_rows}")
    v("task_column_alignment", y_shape[1] == m_shape[1] == len(task_manifest), f"Y={y_shape}; M={m_shape}; tasks={len(task_manifest)}")
    train_holdout = int((train["holdout_doc_overlap"] | train["holdout_compound_overlap"]).sum())
    v("no_training_holdout_overlap", train_holdout == 0, f"training_holdout_overlap_rows={train_holdout}")
    dup_train_keys = int(train["measurement_key"].duplicated().sum())
    v("unique_training_measurement_keys", dup_train_keys == 0, f"duplicated_training_keys={dup_train_keys}")
    np.random.seed(17)
    spot_ok = True; spot_details = []
    if len(row_manifest) and (out / "mtl_training_matrices.npz").exists():
        sample = row_manifest.sample(min(5, len(row_manifest)), random_state=17)
        ledger_by_key = ledger.set_index("measurement_key")
        for _, r in sample.iterrows():
            lr = ledger_by_key.loc[r["measurement_key"]]
            ok = clean(lr["resolved_compound_id"]) == clean(r["resolved_compound_id"]) and abs(float(lr["value_nM"]) - float(r["value_nM"])) < 1e-9 and clean(lr["task_key"]) == clean(r["task_key"])
            spot_ok = spot_ok and bool(ok)
            spot_details.append(f"{r['measurement_key']}:{'ok' if ok else 'mismatch'}")
    v("spot_check_5_training_rows", spot_ok, ";".join(spot_details) if spot_details else "no rows")
    ver_df = pd.DataFrame(verifications)
    ver_df.to_csv(out / "verification_results.csv", index=False)

    # Previous comparison.
    prev = previous_counts(prev_summary)
    current = {
        "ledger": len(ledger), "training_eligible": len(train), "tasks": len(task_manifest),
        "duplicate_collapsed": int(status_counts.loc[status_counts["primary_status"].eq("duplicate_collapsed"), "rows"].sum()),
        "holdout_exclusions": int(status_counts.loc[status_counts["primary_status"].eq("holdout_excluded"), "rows"].sum()),
        "still_quarantined": int(status_counts.loc[status_counts["primary_status"].eq("quarantined"), "rows"].sum()),
        "candidate_pairs": len(candidate_pairs),
    }
    comp_rows = []
    for k, cur in current.items():
        old = prev.get(k)
        comp_rows.append({"metric": k, "previous": old, "current": cur, "delta": "NA" if old is None else cur - old, "reason": "BindingDB patents/articles now loaded; primary status precedence differs from previous projected duplicate/exclusion counting."})
    comp_df = pd.DataFrame(comp_rows)

    run_200418 = ledger_metric_counts(project / "modeling_prep_mtl_20261108_200418" / "measurements_ledger.csv")
    run_202106 = ledger_metric_counts(project / "modeling_prep_mtl_20261108_202106" / "measurements_ledger.csv")
    run_current = {"ledger": len(ledger), "training_eligible": len(train), "tasks": len(task_manifest)}
    for status in STATUS_ORDER:
        run_current[f"status:{status}"] = int(status_counts.loc[status_counts["primary_status"].eq(status), "rows"].sum())
    threeway_metrics = ["ledger", "training_eligible", "tasks"] + [f"status:{s}" for s in STATUS_ORDER]
    threeway_rows = []
    for metric in threeway_metrics:
        threeway_rows.append({
            "metric": metric,
            "run_200418": run_200418.get(metric, "NA"),
            "run_202106": run_202106.get(metric, "NA"),
            "current_repair": run_current.get(metric, "NA"),
            "reason": "Original-pool CHEMBL203 target provenance repair plus exact pX endpoint conversion; BindingDB logic unchanged from 202106.",
        })
    threeway_df = pd.DataFrame(threeway_rows)

    all_sources_present = all([(project / "EGFR_patents_pack.zip").exists(), (project / "EGFR_articles_docs_pack.zip").exists(), (project / "EGFR_chembl_imported_pack.zip").exists(), claude_zip.exists()])
    all_checks_pass = bool(ver_df["result"].eq("PASS").all())
    status_line = "COMBINED-COMPLETE" if all_sources_present and all_checks_pass else "PARTIAL"
    raw_counts = pd.DataFrame(manifest)
    source_meas = ledger.groupby("source_db", dropna=False).size().reset_index(name="measurement_rows_after_expansion")
    top_tasks = task_manifest.head(25)
    tail_under_50 = int((task_manifest["row_count"] < 50).sum()) if not task_manifest.empty else 0

    summary = []
    summary.append("# Combined EGFR MTL Preparation Summary")
    summary.append("")
    summary.append(f"STATUS: {status_line}")
    summary.append("No model training, downloads, network access, external APIs, paid compute, or remote compute were used.")
    summary.append(f"RDKit/array status: {array_note}.")
    summary.append("")
    summary.append("## Step 0 Diagnosis")
    for note in step0_notes:
        summary.append(f"- {note}")
    summary.append("- Fresh pipeline path chosen: the previous substantive loader was useful for fingerprint conventions and broad policy, but it conflicted with this prompt by treating BindingDB ZIPs generically, rejecting header-based nM evidence, using projected-field duplicate collapse, and lacking one-primary-status accounting. This run writes fresh pipeline code in the new output folder.")
    summary.append(f"- GATE-REPAIR: {pool_provenance_status}; evidence used: {pool_provenance_evidence}")
    summary.append("")
    summary.append("## Pool Target Provenance And Rescue")
    summary.append(f"POOL_PROVENANCE: {pool_provenance_status}")
    summary.append(f"Row-level corroboration: non-null assay_variant_mutation rows = {variant_nonnull_count}.")
    summary.append("Assay confidence score distribution:")
    summary.append(md_table(confidence_distribution, 20))
    summary.append("Original-pool non_target rescue classes from the previous 202106 ledger:")
    summary.append(md_table(rescue_class_counts, 20))
    summary.append("Sample rescued rows:")
    sample_cols = ["source_record_id", "measurement_key", "standard_type_raw", "endpoint", "primary_status", "target_gate_reason", "rescue_class", "rescue_evidence"]
    summary.append(md_table(rescued_sample[[c for c in sample_cols if c in rescued_sample.columns]], 10) if len(rescued_sample) else "No rescued rows sampled.")
    summary.append("")
    summary.append("## Unsupported Endpoint Repair")
    summary.append("Original-pool unsupported standard_type breakdown before and after exact pX rescue:")
    summary.append(md_table(unsupported_type_breakdown.sort_values(["before_rows", "after_rows"], ascending=False), 80))
    summary.append(f"Excluded original-pool rows carrying non-null pchembl_value after this repair: {excluded_with_pchembl}. pChEMBL was not used for rescue in this run.")
    summary.append("")
    summary.append("## Input Manifest")
    summary.append(md_table(raw_counts, 60))
    summary.append("")
    summary.append("## Measurement Accounting")
    summary.append(f"Total measurement rows after endpoint expansion: {len(ledger)}.")
    summary.append("Per-source measurement rows:")
    summary.append(md_table(source_meas, 20))
    summary.append("Primary status counts:")
    summary.append(md_table(status_counts, 20))
    summary.append(f"Training-eligible rows: {len(train)}.")
    summary.append(f"same_fields_distinct_ids groups: {len(same_fields)}. These were not collapsed.")
    summary.append(f"possible_overlap groups: {len(possible_overlap)}. These were flagged, not collapsed.")
    summary.append("")
    summary.append("## Holdout Protection")
    summary.append(f"Val/test benchmark documents: {len(held_docs)}. Val/test compound identity groups resolved in ledger: {len(held_resolved)}.")
    summary.append(f"Existing benchmark train vs val/test compound overlap under current identity bridge: {benchmark_overlap}; benchmark split was not modified.")
    summary.append("")
    summary.append("## Tasks And Arrays")
    summary.append(f"Task count: {len(task_manifest)}. Tasks with under 50 rows: {tail_under_50}.")
    summary.append("Top tasks:")
    summary.append(md_table(top_tasks, 25))
    summary.append(f"Array rows: {array_rows}. Y/M task columns: {len(task_manifest)}.")
    summary.append("")
    summary.append("## Candidate Pairs")
    summary.append(f"Candidate mutant x unannotated-reference exact IC50 pairs: {len(candidate_pairs)}. Pair relationships are not training labels; component potency measurements remain individually eligible unless excluded by primary status.")
    summary.append("")
    summary.append("## Verification Results")
    summary.append(md_table(ver_df, 20))
    summary.append("")
    summary.append("## Previous Run Comparison")
    summary.append(md_table(comp_df, 20))
    summary.append("")
    summary.append("## Three-Way Repair Comparison")
    summary.append(md_table(threeway_df, 40))
    summary.append("")
    summary.append("## Output Policy Notes")
    summary.append("Task = genotype_status, genotype_label, endpoint, assay_format. Unknown assay format remains separate. BindingDB unbracketed rows are UNANNOTATED, not WT. BindingDB bracket signatures are preserved for construct/mixed annotations. Censored rows remain in the ledger and `excluded_censored.csv`, not exact training tables. No averaging, medianing, or projected-field duplicate collapse was performed.")
    (out / "summary.md").write_text("\n".join(summary) + "\n")

    print("Verification results")
    print(ver_df.to_string(index=False))
    print("Rescue audit sample")
    if len(rescued_sample):
        printable_cols = [c for c in ["source_record_id", "measurement_key", "standard_type_raw", "endpoint", "primary_status", "target_gate_reason", "rescue_class"] if c in rescued_sample.columns]
        print(rescued_sample[printable_cols].to_string(index=False))
    else:
        print("No rescued rows sampled")
    print(f"Output directory: {out}")
    print(f"STATUS: {status_line}")
    print(f"measurement_rows={len(ledger)} eligible={len(train)} tasks={len(task_manifest)} candidate_pairs={len(candidate_pairs)}")
    return 0 if (ver_df["result"].eq("PASS").all()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
