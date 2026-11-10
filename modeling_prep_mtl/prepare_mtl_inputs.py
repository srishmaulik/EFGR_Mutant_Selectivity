#!/usr/bin/env python3
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDKIT_AVAILABLE = True
except Exception:
    Chem = None
    rdFingerprintGenerator = None
    MurckoScaffold = None
    RDKIT_AVAILABLE = False


ENDPOINTS = {"IC50", "KI", "KD", "EC50"}
WT_LABELS = {"wt", "wild type", "wild-type", "wildtype", "egfr wt", "egfr wild type"}
SUBSTITUTION_RE = re.compile(r"\b([A-Z])(\d{2,4})([A-Z])\b", re.I)
HOTSPOTS = {"L858R", "T790M", "C797S", "S768I", "G719C", "G719S", "L861Q"}


def read_csv_any(path: Path, **kwargs) -> pd.DataFrame:
    try:
        if path.suffix == ".gz":
            return pd.read_csv(path, compression="gzip", **kwargs)
        return pd.read_csv(path, **kwargs)
    except UnicodeDecodeError:
        if path.suffix == ".gz":
            return pd.read_csv(path, compression="gzip", encoding="latin1", **kwargs)
        return pd.read_csv(path, encoding="latin1", **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def clean(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def lower(value) -> str:
    return clean(value).lower()


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def numeric(value):
    text = clean(value)
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def canonical_smiles(smiles: str) -> tuple[str, str, str]:
    s = clean(smiles)
    if not s:
        return "", "", "missing_smiles"
    if RDKIT_AVAILABLE:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return "", "", "rdkit_parse_failed"
        return Chem.MolToSmiles(mol, isomericSmiles=True), Chem.MolToInchiKey(mol), ""
    return s, "", "rdkit_unavailable_no_inchikey"


def scaffold_id(smiles: str) -> str:
    if not RDKIT_AVAILABLE or not clean(smiles):
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return "NO_RING_SCAFFOLD"
        return Chem.MolToSmiles(scaf, isomericSmiles=True)
    except Exception:
        return ""


def relation_norm(value) -> str:
    v = clean(value)
    if not v:
        return "~"
    if v in {"=", "<", ">", "<=", ">="}:
        return v
    if v.upper() in {"NONE", "NA", "NAN"}:
        return "~"
    return v


def units_to_nm(value, units) -> tuple[float, str]:
    val = numeric(value)
    if not math.isfinite(val):
        return math.nan, "value_not_numeric"
    u = lower(units).replace("µ", "u")
    if u in {"nm", "nanomolar", "nanomol/l", "6"}:
        return val, "converted_nm"
    if u in {"um", "μm", "micromolar", "micromol/l", "5"}:
        return val * 1000.0, "converted_um_to_nm"
    return math.nan, "units_unresolved"


def assay_format(*texts) -> str:
    blob = " ".join(lower(t) for t in texts if clean(t))
    if any(k in blob for k in ["cell", "cellular", "a431", "h1975", "pc9", "ba/f3", "hek", "proliferation"]):
        return "cellular"
    if any(k in blob for k in ["biochemical", "enzyme", "enzymatic", "kinase", "protein format", "single protein", "purified"]):
        return "biochemical"
    return "unknown"


def egfr_gate(target_name, assay_desc, organism="") -> tuple[bool, str]:
    blob = " ".join(lower(x) for x in [target_name, assay_desc, organism] if clean(x))
    if any(k in blob for k in ["erbb2", "her2", "erbb3", "her3", "erbb4", "vegfr", "alk", "braf", "kit "]):
        return False, "non_egfr_target"
    if any(k in blob for k in ["complex", "heterodimer", "panel", "multiple"]):
        return False, "multichain_or_panel_target"
    if any(k in blob for k in ["egfr", "epidermal growth factor receptor", "egf-r", "erbb1"]):
        if clean(organism) and "human" not in lower(organism) and "homo" not in lower(organism):
            return False, "nonhuman_organism"
        return True, "egfr_human_or_unspecified"
    return False, "egfr_not_evident"


def canonical_substitutions(tokens: list[str]) -> str:
    def key(tok):
        m = re.match(r"([A-Z])(\d+)([A-Z])", tok)
        return (int(m.group(2)) if m else 99999, tok)
    return "+".join(sorted(dict.fromkeys(tokens), key=key))


def parse_genotype(raw, existing_source=False) -> tuple[str, str]:
    text = clean(raw)
    if existing_source:
        if not text or text.upper() in {"UNLABELED", "UNANNOTATED", "NONE", "NAN"}:
            return "UNANNOTATED", "UNANNOTATED"
        if lower(text) in WT_LABELS:
            return "WT", "WT"
        if "+" in text or SUBSTITUTION_RE.search(text) or text.startswith("Ex"):
            return text, "DEFINED"
        return text, "AMBIGUOUS"
    if not text:
        return "UNANNOTATED", "UNANNOTATED"
    if lower(text) in WT_LABELS or re.fullmatch(r"epidermal growth factor receptor", lower(text)):
        return "UNANNOTATED", "UNANNOTATED"
    tokens = [f"{a.upper()}{n}{b.upper()}" for a, n, b in SUBSTITUTION_RE.findall(text)]
    if tokens:
        return canonical_substitutions(tokens), "DEFINED"
    # Keep construct signatures instead of collapsing to clinical labels.
    if re.search(r"746\s*[-,]\s*750|1\s*[-,]\s*745.*751\s*[-,]\s*1210", text):
        return f"Ex19del[{text}]", "DERIVED"
    if re.search(r"(ins|insert|npg|761|762|763|764|765|766|767|768|769|770|771|772|773|774|775)", text, re.I):
        return f"Ex20ins[{text}]", "DERIVED"
    if re.search(r"\d+\s*[-,]\s*\d+", text):
        return f"CONSTRUCT_ONLY[{text}]", "CONSTRUCT_ONLY"
    if re.search(r"[A-Z]\d{2,4}|858|790|797|719|768|861", text, re.I):
        return text, "AMBIGUOUS"
    return "UNANNOTATED", "UNANNOTATED"


def pactivity(value_nm) -> float:
    try:
        v = float(value_nm)
        if v > 0 and math.isfinite(v):
            return -math.log10(v * 1e-9)
    except Exception:
        pass
    return math.nan


def task_name(status, label, endpoint, fmt) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.+-]+", "_", f"{status}_{label}_{endpoint}_{fmt}").strip("_")
    if len(safe) > 180:
        safe = safe[:140] + "_" + hashlib.sha1(safe.encode()).hexdigest()[:12]
    return f"potency_{safe}.csv"


def discover(project_root: Path, downloads: Path) -> dict:
    candidates = {"csv": [], "zip": []}
    for root in [project_root, downloads]:
        if not root.exists():
            continue
        for p in root.rglob("*.csv"):
            if ".git" in p.parts or "modeling_prep_mtl" in p.parts:
                continue
            candidates["csv"].append(p)
        for p in root.rglob("*.zip"):
            if ".git" in p.parts or "modeling_prep_mtl" in p.parts:
                continue
            candidates["zip"].append(p)
    return candidates


def add_manifest(manifest, file, path, rows, how_used, note=""):
    manifest.append({"file": file, "path": str(path), "row_count": rows, "how_used": how_used, "note": note})


def normalize_chembl_labeled(path: Path, curation_source: str) -> tuple[list[dict], list[dict]]:
    df = read_csv_any(path)
    ledger, exclusions = [], []
    for i, row in df.iterrows():
        endpoint = clean(row.get("standard_type")).upper()
        if endpoint not in ENDPOINTS:
            continue
        ok, egfr_reason = egfr_gate(row.get("assay_description"), row.get("assay_description"), "human")
        if not ok:
            exclusions.append({"source_file": str(path), "source_record_id": clean(row.get("activity_id")) or str(i), "reason": egfr_reason})
            continue
        value_nm, unit_status = units_to_nm(row.get("standard_value"), row.get("standard_units"))
        can, ik, smiles_issue = canonical_smiles(row.get("canonical_smiles"))
        label, status = parse_genotype(row.get("genotype"), existing_source=True)
        relation = relation_norm(row.get("standard_relation"))
        ledger.append({
            "source_file": str(path), "source_record_id": clean(row.get("activity_id")) or str(i),
            "document_key": clean(row.get("document_chembl_id")), "chembl_document_id": clean(row.get("document_chembl_id")),
            "compound_chembl_id": clean(row.get("molecule_chembl_id")), "inchikey": ik,
            "smiles_raw": clean(row.get("canonical_smiles")), "smiles_canonical": can,
            "endpoint": endpoint, "relation": relation, "value_nM": value_nm, "units_raw": clean(row.get("standard_units")),
            "target_name_raw": clean(row.get("assay_description")), "organism": "human_or_unspecified",
            "genotype_raw": clean(row.get("genotype")), "genotype_label": label, "genotype_status": status,
            "assay_format": assay_format(row.get("assay_description"), row.get("bao_label"), row.get("assay_type")),
            "condition_metadata": json.dumps({"assay_description": clean(row.get("assay_description")), "atp_conc_nM": clean(row.get("atp_conc_nM")), "atp_raw": clean(row.get("atp_raw")), "bao_label": clean(row.get("bao_label")), "assay_chembl_id": clean(row.get("assay_chembl_id"))}, sort_keys=True),
            "curation_source": curation_source, "unit_status": unit_status, "smiles_issue": smiles_issue,
            "activity_id": clean(row.get("activity_id")), "assay_chembl_id": clean(row.get("assay_chembl_id")),
        })
    return ledger, exclusions


def normalize_claude_pool(path: Path) -> tuple[list[dict], list[dict]]:
    return normalize_chembl_labeled(path, "claude_inventory_pool")


def normalize_pubchem_rows(path: Path, structure_path: Path) -> tuple[list[dict], list[dict]]:
    if not path.exists():
        return [], []
    structures = {}
    if structure_path.exists():
        sdf = read_csv_any(structure_path)
        for _, r in sdf.iterrows():
            for col in ["sid", "cid"]:
                if col in sdf.columns:
                    structures[(col, clean(r.get(col)))] = clean(r.get("smiles"))
    df = read_csv_any(path)
    ledger, exclusions = [], []
    for i, row in df.iterrows():
        endpoint = clean(row.get("endpoint")).upper()
        if endpoint not in ENDPOINTS:
            continue
        target = clean(row.get("target_string"))
        ok, egfr_reason = egfr_gate(target, target, "")
        if not ok:
            exclusions.append({"source_file": str(path), "source_record_id": clean(row.get("aid")) + ":" + str(i), "reason": egfr_reason})
            continue
        smiles = structures.get(("sid", clean(row.get("sid")))) or structures.get(("cid", clean(row.get("cid")))) or ""
        can, ik, smiles_issue = canonical_smiles(smiles)
        label, status = parse_genotype(target, existing_source=False)
        relation_raw = clean(row.get("bound_qualifier"))
        relation = "~" if relation_raw.upper() in {"NONE", ""} else relation_norm(relation_raw)
        value_nm = numeric(row.get("value_nM"))
        ledger.append({
            "source_file": str(path), "source_record_id": f"AID{clean(row.get('aid'))}_SID{clean(row.get('sid'))}_{i}",
            "document_key": clean(row.get("patent_group")), "chembl_document_id": "",
            "compound_chembl_id": "", "inchikey": ik, "smiles_raw": smiles, "smiles_canonical": can,
            "endpoint": endpoint, "relation": relation, "value_nM": value_nm, "units_raw": "nM",
            "target_name_raw": target, "organism": "unspecified", "genotype_raw": target,
            "genotype_label": label, "genotype_status": status,
            "assay_format": "unknown", "condition_metadata": json.dumps({"target_string": target, "aid": clean(row.get("aid")), "arm": clean(row.get("arm")), "construct_note": clean(row.get("construct_note")), "bin_legend_assay": clean(row.get("bin_legend_assay"))}, sort_keys=True),
            "curation_source": "pubchem_local_package", "unit_status": "value_nM_column", "smiles_issue": smiles_issue,
            "activity_id": "", "assay_chembl_id": clean(row.get("aid")),
        })
    return ledger, exclusions


def normalize_bindingdb_like_zip(path: Path) -> tuple[list[dict], list[dict], int]:
    ledger, exclusions, raw_rows = [], [], 0
    try:
        zf = zipfile.ZipFile(path)
    except Exception:
        return ledger, exclusions, raw_rows
    with zf:
        for info in zf.infolist():
            if not info.filename.lower().endswith(".csv"):
                continue
            with zf.open(info) as fh:
                try:
                    df = pd.read_csv(fh)
                except Exception:
                    continue
            raw_rows += len(df)
            cols = {c.lower(): c for c in df.columns}
            # Claude comparison logs are provenance-only unless they carry one clear row-level potency schema.
            endpoint_cols = [c for c in df.columns if re.search(r"endpoint|standard_type|ki \(nm\)|ic50 \(nm\)|kd \(nm\)|ec50 \(nm\)", c, re.I)]
            value_cols = [c for c in df.columns if re.search(r"standard_value|value_nm|ic50|ki|kd|ec50", c, re.I)]
            smiles_col = next((c for c in df.columns if "smiles" in c.lower()), None)
            target_col = next((c for c in df.columns if re.search(r"target|construct|protein", c, re.I)), None)
            if not endpoint_cols or not value_cols or not smiles_col:
                continue
            # Generic one-endpoint adapter; wide multi-endpoint columns produce one row each.
            wide = []
            for ep in ENDPOINTS:
                for c in df.columns:
                    if ep.lower() in c.lower() and re.search(r"nm|value|standard", c, re.I):
                        wide.append((ep, c))
            if not wide:
                ep_col = endpoint_cols[0]
                val_col = value_cols[0]
                wide = [(None, val_col)]
            for i, row in df.iterrows():
                for ep_fixed, val_col in wide:
                    endpoint = ep_fixed or clean(row.get(endpoint_cols[0])).upper()
                    if endpoint not in ENDPOINTS:
                        continue
                    value_nm = numeric(row.get(val_col))
                    if not math.isfinite(value_nm):
                        continue
                    target = clean(row.get(target_col)) if target_col else ""
                    ok, egfr_reason = egfr_gate(target, clean(row.get("assay_description")), clean(row.get("organism")))
                    if not ok:
                        exclusions.append({"source_file": f"{path}:{info.filename}", "source_record_id": str(i), "reason": egfr_reason})
                        continue
                    can, ik, smiles_issue = canonical_smiles(row.get(smiles_col))
                    label, status = parse_genotype(target, existing_source=False)
                    ledger.append({
                        "source_file": f"{path}:{info.filename}", "source_record_id": str(i),
                        "document_key": clean(row.get("doi")) or clean(row.get("pmid")) or clean(row.get("patent")) or clean(row.get("document_key")),
                        "chembl_document_id": clean(row.get("document_chembl_id")), "compound_chembl_id": clean(row.get("molecule_chembl_id")),
                        "inchikey": clean(row.get("inchikey")), "smiles_raw": clean(row.get(smiles_col)), "smiles_canonical": can,
                        "endpoint": endpoint, "relation": "=", "value_nM": value_nm, "units_raw": "nM",
                        "target_name_raw": target, "organism": clean(row.get("organism")), "genotype_raw": target,
                        "genotype_label": label, "genotype_status": status, "assay_format": assay_format(target, clean(row.get("assay_description"))),
                        "condition_metadata": json.dumps({"zip_member": info.filename}, sort_keys=True),
                        "curation_source": "bindingdb_zip_candidate", "unit_status": "assumed_bindingdb_nm", "smiles_issue": smiles_issue,
                        "activity_id": "", "assay_chembl_id": "",
                    })
    return ledger, exclusions, raw_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    project = Path(args.project_root).resolve()
    out = Path(args.out_dir).resolve()
    tasks_dir = out / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    downloads = Path.home() / "Downloads"

    manifest = []
    discovered = discover(project, downloads)
    ledger_rows, exclusion_rows = [], []

    chembl_labeled = project / "Data" / "00-egfr_capstone_data_package_v2" / "egfr_chembl37_labeled.csv"
    pairs_v3c = project / "Data" / "00-egfr_capstone_data_package_v2" / "egfr_chembl37_wt_mutant_pairs_v3c.csv"
    primary = project / "modeling_prep_v3" / "modeling_pairs_primary.csv"
    quarantine = project / "modeling_prep_v3" / "quarantine.csv"
    split_assignment = project / "modeling_prep_v3" / "split_assignment.csv"
    core_files = [chembl_labeled, pairs_v3c, primary, quarantine, split_assignment]
    for path in core_files:
        if path.exists():
            try:
                rows = len(read_csv_any(path, usecols=lambda c: True))
            except Exception:
                rows = "UNKNOWN"
            how = "source_measurements" if path == chembl_labeled else "split_or_benchmark_provenance"
            add_manifest(manifest, path.name, path, rows, how)
        else:
            add_manifest(manifest, path.name, path, 0, "missing_expected_input")

    if chembl_labeled.exists():
        rows, ex = normalize_chembl_labeled(chembl_labeled, "original_chembl_labeled_pool")
        ledger_rows.extend(rows); exclusion_rows.extend(ex)

    # Claude inventory pools as candidate rows; duplicate logic later determines already-covered rows.
    claude_dir = project / "Data" / "egfr_downloadable_claude"
    if claude_dir.exists():
        for path in sorted(claude_dir.glob("*.csv")):
            cols = set(read_csv_any(path, nrows=0).columns)
            if {"activity_id", "canonical_smiles", "standard_type", "standard_value", "genotype"}.issubset(cols):
                rows, ex = normalize_claude_pool(path)
                ledger_rows.extend(rows); exclusion_rows.extend(ex)
                add_manifest(manifest, path.name, path, len(read_csv_any(path)), "candidate_measurements_inventory_pool")

    pubchem_rows = project / "inventory_run_20261108_1415" / "pubchem_extract" / "egfr_pubchem_acquisition" / "outputs" / "rows_v2.csv"
    pubchem_struct = project / "inventory_run_20261108_1415" / "pubchem_extract" / "egfr_pubchem_acquisition" / "pubchem_sid_structures_v2.csv"
    if pubchem_rows.exists():
        rows, ex = normalize_pubchem_rows(pubchem_rows, pubchem_struct)
        ledger_rows.extend(rows); exclusion_rows.extend(ex)
        add_manifest(manifest, pubchem_rows.name, pubchem_rows, len(read_csv_any(pubchem_rows)), "candidate_pubchem_local_package")

    # BindingDB packs: search by content; ChEMBL-imported pack is provenance only if found.
    required_packs = {"EGFR_patents_pack.zip": False, "EGFR_articles_docs_pack.zip": False, "EGFR_chembl_imported_pack.zip": False}
    for zpath in discovered["zip"]:
        used = False
        try:
            with zipfile.ZipFile(zpath) as zf:
                names = zf.namelist()
                blob = "\n".join(names).lower()
        except Exception:
            continue
        for req in list(required_packs):
            req_key = req.lower().replace(".zip", "").replace("egfr_", "")
            if req.lower() in zpath.name.lower() or ("binding" in blob and any(k in blob for k in ["ic50", "ki", "kd", "chembl_docs", "patent"])):
                if "chembl_imported" in req.lower() or "chembl_imported" in zpath.name.lower():
                    add_manifest(manifest, zpath.name, zpath, "ZIP", "comparison_provenance_only", "ChEMBL-imported copies are not used as training rows")
                    required_packs[req] = True
                    used = True
                elif not used:
                    rows, ex, raw_rows = normalize_bindingdb_like_zip(zpath)
                    ledger_rows.extend(rows); exclusion_rows.extend(ex)
                    add_manifest(manifest, zpath.name, zpath, raw_rows, "candidate_bindingdb_zip_rows" if rows else "zip_provenance_only_no_training_schema", f"normalized_rows={len(rows)}")
                    required_packs[req] = True
                    used = True
        if not used and zpath.name in {"Claude_zip.zip", "files (1).zip", "files (2).zip"}:
            rows, ex, raw_rows = normalize_bindingdb_like_zip(zpath)
            ledger_rows.extend(rows); exclusion_rows.extend(ex)
            add_manifest(manifest, zpath.name, zpath, raw_rows, "prior_claude_bindingdb_provenance_or_candidates", f"normalized_rows={len(rows)}")
    for req, found in required_packs.items():
        if not found:
            add_manifest(manifest, req, "SEARCHED project and ~/Downloads", 0, "missing_expected_bindingdb_pack", "not found by content/name search")

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(out / "input_manifest.csv", index=False)

    ledger = pd.DataFrame(ledger_rows)
    if ledger.empty:
        ledger = pd.DataFrame(columns=["source_file", "source_record_id", "document_key", "chembl_document_id", "compound_chembl_id", "inchikey", "smiles_raw", "smiles_canonical", "endpoint", "relation", "value_nM", "units_raw", "target_name_raw", "organism", "genotype_raw", "genotype_label", "genotype_status", "assay_format", "condition_metadata", "curation_source"])

    # Identity resolution bridge.
    chembl_to_ik = {}
    for _, r in ledger.iterrows():
        cid, ik = clean(r.get("compound_chembl_id")), clean(r.get("inchikey"))
        if cid and ik:
            chembl_to_ik[cid] = ik
    resolved_ids, identity_flags = [], []
    for _, r in ledger.iterrows():
        cid, ik, smi = clean(r.get("compound_chembl_id")), clean(r.get("inchikey")), clean(r.get("smiles_canonical"))
        if cid:
            resolved_ids.append("CHEMBL:" + cid)
            identity_flags.append("chembl_id")
        elif ik:
            resolved_ids.append("INCHIKEY:" + ik)
            identity_flags.append("inchikey")
        elif smi:
            resolved_ids.append("SMILES:" + smi)
            identity_flags.append("canonical_smiles_no_inchikey")
        else:
            resolved_ids.append("")
            identity_flags.append("identity_unresolved")
    ledger["resolved_compound_id"] = resolved_ids
    ledger["identity_resolution"] = identity_flags
    ledger["identity_unresolved"] = ledger["identity_resolution"].eq("identity_unresolved")

    # Duplicate collapse; no averaging.
    condition_key = ledger["condition_metadata"].fillna("").map(lambda s: hashlib.sha1(clean(s).encode()).hexdigest()[:16])
    ledger["duplicate_key"] = (
        ledger["document_key"].fillna("").astype(str) + "|" + ledger["chembl_document_id"].fillna("").astype(str) + "|" +
        ledger["resolved_compound_id"].fillna("").astype(str) + "|" + ledger["genotype_label"].fillna("").astype(str) + "|" +
        ledger["endpoint"].fillna("").astype(str) + "|" + ledger["relation"].fillna("").astype(str) + "|" +
        ledger["value_nM"].round(12).astype(str) + "|" + ledger["assay_format"].fillna("").astype(str) + "|" + condition_key
    )
    ledger.loc[ledger["identity_unresolved"], "duplicate_key"] = "UNRESOLVED:" + ledger.index.astype(str)
    dup_groups = ledger.groupby("duplicate_key", dropna=False).ngroup()
    ledger["duplicate_group_id"] = [f"DG{g:08d}" for g in dup_groups]
    ledger["duplicate_group_size"] = ledger.groupby("duplicate_key")["duplicate_key"].transform("size")
    ledger["duplicate_keep"] = ~ledger.duplicated("duplicate_key", keep="first")
    ledger["duplicate_collapse_reason"] = np.where(ledger["duplicate_group_size"] > 1, "same_underlying_measurement_key_no_aggregation", "unique")
    already_covered = int(((ledger["curation_source"].astype(str).str.contains("claude_inventory", na=False)) & (~ledger["duplicate_keep"])).sum())

    # Benchmark holdout protection.
    held_docs = set()
    held_compounds = set()
    train_compounds = set()
    benchmark_overlap_warn = 0
    if primary.exists():
        p = read_csv_any(primary)
        held = p[p["split"].isin(["val", "test"])]
        train = p[p["split"].eq("train")]
        for col in ["document_chembl_id", "mut_lab_document_chembl_id", "ref_lab_document_chembl_id"]:
            if col in p.columns:
                held_docs |= {clean(x) for x in held[col].dropna().unique() if clean(x)}
        for frame, target in [(held, held_compounds), (train, train_compounds)]:
            for _, r in frame.iterrows():
                cid = clean(r.get("molecule_chembl_id")) or clean(r.get("mut_lab_molecule_chembl_id")) or clean(r.get("ref_lab_molecule_chembl_id"))
                if cid:
                    target.add("CHEMBL:" + cid)
                ik = canonical_smiles(r.get("canonical_smiles"))[1]
                if ik:
                    target.add("INCHIKEY:" + ik)
        benchmark_overlap_warn = len(held_compounds & train_compounds)
    held_scaffolds = set()
    if RDKIT_AVAILABLE and primary.exists():
        p = read_csv_any(primary)
        for _, r in p[p["split"].isin(["val", "test"])].iterrows():
            scaf = scaffold_id(clean(r.get("canonical_smiles")))
            if scaf:
                held_scaffolds.add(scaf)

    ledger["pool_overlap_status"] = np.where(ledger["identity_unresolved"], "overlap_unknown", "overlap_evaluable")
    ledger["holdout_doc_overlap"] = ledger["chembl_document_id"].isin(held_docs) | ledger["document_key"].isin(held_docs)
    ledger["holdout_compound_overlap"] = ledger["resolved_compound_id"].isin(held_compounds)
    ledger["scaffold_id"] = ledger["smiles_canonical"].map(scaffold_id) if RDKIT_AVAILABLE else ""
    ledger["scaffold_overlap_flag"] = ledger["scaffold_id"].isin(held_scaffolds) if RDKIT_AVAILABLE else False

    # Quarantine protection.
    q_activities = set()
    q_reasons = {}
    if quarantine.exists():
        qdf = read_csv_any(quarantine)
        for _, r in qdf.iterrows():
            for col in ["mut_activity_id", "ref_activity_id"]:
                aid = clean(r.get(col))
                if aid:
                    q_activities.add(aid)
                    q_reasons[aid] = clean(r.get("quarantine_reason")) or "quarantined_in_modeling_prep_v3"
    ledger["quarantine_hit"] = ledger["activity_id"].astype(str).isin(q_activities) if "activity_id" in ledger.columns else False
    ledger["quarantine_reason"] = ledger.get("activity_id", pd.Series([""] * len(ledger))).map(lambda x: q_reasons.get(clean(x), ""))

    ledger["exclusion_reason"] = ""
    ledger.loc[~ledger["duplicate_keep"], "exclusion_reason"] = "duplicate_collapsed"
    ledger.loc[ledger["identity_unresolved"], "exclusion_reason"] = ledger["exclusion_reason"].mask(ledger["exclusion_reason"].eq(""), "identity_unresolved")
    ledger.loc[ledger["quarantine_hit"], "exclusion_reason"] = "still_quarantined:" + ledger.loc[ledger["quarantine_hit"], "quarantine_reason"].astype(str)
    ledger.loc[ledger["holdout_doc_overlap"] | ledger["holdout_compound_overlap"], "exclusion_reason"] = "holdout_overlap"
    ledger.loc[ledger["relation"].ne("="), "exclusion_reason"] = ledger["exclusion_reason"].mask(ledger["exclusion_reason"].eq(""), "non_exact_relation")
    ledger.loc[ledger["genotype_status"].eq("AMBIGUOUS"), "exclusion_reason"] = ledger["exclusion_reason"].mask(ledger["exclusion_reason"].eq(""), "ambiguous_genotype")
    ledger["training_eligible"] = ledger["exclusion_reason"].eq("") & ledger["value_nM"].map(lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x > 0)
    ledger["pActivity"] = ledger["value_nM"].map(pactivity)
    ledger["task_id"] = ledger.apply(lambda r: f"{r['genotype_status']}|{r['genotype_label']}|{r['endpoint']}|{r['assay_format']}", axis=1)

    ledger.to_csv(out / "measurements_ledger.csv", index=False)
    pd.DataFrame(exclusion_rows).to_csv(out / "excluded_egfr_gate.csv", index=False)
    ledger[ledger["relation"].ne("=")].to_csv(out / "excluded_censored.csv", index=False)
    ledger[ledger["genotype_status"].eq("AMBIGUOUS")].to_csv(out / "excluded_ambiguous_genotype.csv", index=False)
    ledger[ledger["exclusion_reason"].astype(str).str.contains("holdout_overlap", na=False)].to_csv(out / "excluded_holdout_overlap.csv", index=False)
    ledger[ledger["quarantine_hit"]].to_csv(out / "still_quarantined.csv", index=False)

    # Task CSVs.
    task_counts = []
    train_rows = ledger[ledger["training_eligible"]].copy()
    for task, grp in train_rows.groupby("task_id", dropna=False):
        status, label, endpoint, fmt = task.split("|", 3)
        fname = task_name(status, label, endpoint, fmt)
        grp.to_csv(tasks_dir / fname, index=False)
        task_counts.append({"task_id": task, "task_file": fname, "rows": len(grp), "genotype_status": status, "genotype_label": label, "endpoint": endpoint, "assay_format": fmt})
    task_manifest = pd.DataFrame(task_counts).sort_values("rows", ascending=False) if task_counts else pd.DataFrame(columns=["task_id", "task_file", "rows", "genotype_status", "genotype_label", "endpoint", "assay_format"])
    task_manifest.to_csv(out / "task_manifest.csv", index=False)

    # Candidate pairs: same doc+compound, mutant exact IC50 x UNANNOTATED reference exact IC50.
    pair_rows = []
    exact_ic50 = ledger[(ledger["endpoint"].eq("IC50")) & (ledger["relation"].eq("=")) & ledger["value_nM"].map(lambda x: math.isfinite(x) if isinstance(x, (float, int)) else False)]
    for (doc, comp), grp in exact_ic50.groupby(["document_key", "resolved_compound_id"], dropna=False):
        if not clean(doc) or not clean(comp):
            continue
        muts = grp[grp["genotype_status"].isin(["DEFINED", "DERIVED"])]
        refs = grp[grp["genotype_status"].eq("UNANNOTATED")]
        for _, m in muts.iterrows():
            for _, w in refs.iterrows():
                pair_rows.append({
                    "document_key": doc, "resolved_compound_id": comp, "mutant_source_record_id": m["source_record_id"], "reference_source_record_id": w["source_record_id"],
                    "mutant_genotype_label": m["genotype_label"], "mutant_genotype_status": m["genotype_status"],
                    "mutant_value_nM": m["value_nM"], "reference_value_nM": w["value_nM"],
                    "ratio_mut_over_ref": float(m["value_nM"]) / float(w["value_nM"]) if float(w["value_nM"]) > 0 else math.nan,
                    "wt_unverified": True, "assay_format": m["assay_format"], "mutant_assay_format": m["assay_format"], "reference_assay_format": w["assay_format"],
                    "candidate_only_not_benchmark": True,
                })
    pd.DataFrame(pair_rows).to_csv(out / "candidate_pairs_new.csv", index=False)

    # Arrays if RDKit available.
    array_note = "RDKit available; arrays produced."
    arrays_rows = pd.DataFrame()
    unparseable_array = 0
    if RDKIT_AVAILABLE and not train_rows.empty and not task_manifest.empty:
        array_candidates = train_rows[train_rows["pActivity"].map(lambda x: math.isfinite(x) if isinstance(x, (int, float)) else False)].copy()
        fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fps, y, task_index, keep_indices = [], [], [], []
        task_to_idx = {t: i for i, t in enumerate(task_manifest["task_id"].tolist())}
        for idx, r in array_candidates.iterrows():
            mol = Chem.MolFromSmiles(clean(r["smiles_canonical"]) or clean(r["smiles_raw"]))
            if mol is None:
                unparseable_array += 1
                continue
            fps.append(np.asarray(fpgen.GetFingerprintAsNumPy(mol), dtype=np.int8))
            y.append(float(r["pActivity"]))
            task_index.append(task_to_idx[r["task_id"]])
            keep_indices.append(idx)
        if fps:
            X = np.vstack(fps).astype(np.int8)
            yarr = np.asarray(y, dtype=np.float32)
            mask = np.zeros((len(fps), len(task_manifest)), dtype=np.int8)
            for i, t in enumerate(task_index):
                mask[i, t] = 1
            np.savez_compressed(out / "mtl_training_matrices.npz", X=X, y=yarr, mask=mask, task_index=np.asarray(task_index, dtype=np.int32))
            arrays_rows = array_candidates.loc[keep_indices].copy()
            arrays_rows["array_row_index"] = range(len(arrays_rows))
            arrays_rows.to_csv(out / "row_manifest.csv", index=False)
        else:
            array_note = "RDKit available, but no parseable exact training rows were available; arrays not produced."
    else:
        array_note = "RDKit unavailable; arrays were not produced." if not RDKIT_AVAILABLE else "No eligible training rows/tasks; arrays not produced."
        pd.DataFrame().to_csv(out / "row_manifest.csv", index=False)

    # Summary counts.
    endpoint_counts = ledger.groupby(["endpoint", "relation"], dropna=False).size().reset_index(name="rows")
    genotype_counts = ledger.groupby(["genotype_status", "genotype_label", "endpoint", "assay_format"], dropna=False).size().reset_index(name="rows").sort_values("rows", ascending=False)
    holdout_counts = ledger[ledger["exclusion_reason"].eq("holdout_overlap")].groupby("curation_source", dropna=False).size().reset_index(name="rows")
    duplicate_count = int((~ledger["duplicate_keep"]).sum())
    exact_ic50_bindingdb = int(((ledger["endpoint"].eq("IC50")) & (ledger["relation"].eq("=")) & (ledger["curation_source"].astype(str).str.contains("bindingdb|pubchem", case=False, na=False))).sum())
    defined_labels = sorted(ledger.loc[ledger["genotype_status"].eq("DEFINED"), "genotype_label"].dropna().unique().tolist())
    candidate_inside_benchmark_docs = int(pd.DataFrame(pair_rows).get("document_key", pd.Series(dtype=str)).isin(held_docs | set(train.get("document_chembl_id", []) if 'train' in locals() else [])).sum()) if pair_rows else 0

    def md_table(df, max_rows=40):
        if df is None or df.empty:
            return "No rows."
        view = df.head(max_rows)
        cols = list(view.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
        for _, r in view.iterrows():
            lines.append("| " + " | ".join(str(r.get(c, "")).replace("|", "\\|") for c in cols) + " |")
        if len(df) > max_rows:
            lines.append(f"\nShowing first {max_rows} of {len(df)} rows.")
        return "\n".join(lines)

    summary = []
    summary.append("# EGFR MTL Data Preparation Summary")
    summary.append("")
    summary.append("No model was trained. No external APIs or downloads were used. Existing root scripts were not imported or executed; fingerprint conventions were read as text and reused as radius-2 Morgan fingerprints with 2048 bits when RDKit was available.")
    summary.append(f"RDKit status: {array_note}")
    summary.append("")
    summary.append("## Inputs")
    summary.append(md_table(manifest_df))
    summary.append("")
    summary.append("## Ledger Counts")
    summary.append(f"Ledger rows: {len(ledger)}. Training-eligible exact rows after duplicate, quarantine, holdout, ambiguous-genotype, identity and exactness gates: {int(ledger['training_eligible'].sum())}.")
    summary.append(f"Duplicate collapsed rows: {duplicate_count}. Claude inventory rows dropped as already covered by an earlier duplicate keeper: {already_covered}.")
    summary.append(f"Rows with unresolved identity: {int(ledger['identity_unresolved'].sum())}.")
    summary.append(f"Still-quarantined rows excluded: {int(ledger['quarantine_hit'].sum())}.")
    summary.append("")
    summary.append("Endpoint/relation counts:")
    summary.append(md_table(endpoint_counts))
    summary.append("")
    summary.append("Genotype/task-tier counts:")
    summary.append(md_table(genotype_counts))
    summary.append("")
    summary.append("## Split Protection")
    summary.append(f"Existing benchmark assignments preserved: expected train/val/test from `modeling_pairs_primary.csv`; no new split was created. Heldout benchmark docs: {len(held_docs)}. Heldout compounds: {len(held_compounds)}.")
    summary.append(f"Benchmark train vs val/test compound overlap count: {benchmark_overlap_warn}. This is reported only; the benchmark was not modified.")
    summary.append("Holdout exclusions by source:")
    summary.append(md_table(holdout_counts))
    summary.append(f"Scaffold overlap flags kept in training when RDKit available: {int(ledger['scaffold_overlap_flag'].sum()) if 'scaffold_overlap_flag' in ledger.columns else 0}.")
    summary.append("")
    summary.append("## Tasks And Arrays")
    summary.append(f"Task files written: {len(task_manifest)}.")
    summary.append(md_table(task_manifest))
    summary.append(f"Array rows written: {len(arrays_rows)}. Array SMILES parse exclusions: {unparseable_array}. Matrix file: `mtl_training_matrices.npz` if present.")
    summary.append("")
    summary.append("## Candidate Pairs")
    summary.append(f"Candidate mutant x unannotated-reference same-document/same-compound exact IC50 pairs: {len(pair_rows)}. These are candidates only and were not added to the benchmark.")
    summary.append("")
    summary.append("## Soft Cross-Checks")
    summary.append(f"Exact IC50 rows from BindingDB-like/PubChem candidate sources found here: {exact_ic50_bindingdb}; earlier processing mentioned about 12,438 across two BindingDB candidate packs. Difference is expected if the named BindingDB packs are absent; see input manifest.")
    summary.append(f"DEFINED genotype labels observed: {len(defined_labels)}: {defined_labels}. Earlier processing mentioned about 11 defined labels; this run emits all observed labels, not a cap.")
    summary.append(f"Candidate rows inside benchmark documents by simple document-key check: {candidate_inside_benchmark_docs}; earlier processing mentioned 0. Differences reflect source availability and key resolution; no count was forced.")
    summary.append("")
    summary.append("## Policy Choices And Limits")
    summary.append("Exact-value task tables exclude non-exact relations, holdout overlaps, quarantined rows, ambiguous genotypes, unresolved identities, and duplicate non-keepers. Censored rows remain in `excluded_censored.csv`. Ki, Kd, EC50 and IC50 are separate tasks. Unknown assay format remains `unknown`; it is not merged with biochemical or cellular. Derived construct labels retain their raw construct signature and are not collapsed to clinical labels. No averaging or median collapsing was performed.")
    (out / "summary.md").write_text("\n".join(summary) + "\n")

    print("MTL preparation complete")
    print(f"Output directory: {out}")
    print(f"Ledger rows: {len(ledger)}")
    print(f"Training eligible rows: {int(ledger['training_eligible'].sum())}")
    print(f"Task files: {len(task_manifest)}")
    print(f"Candidate pairs: {len(pair_rows)}")
    print(f"Duplicate collapsed rows: {duplicate_count}")
    print(f"Holdout exclusions: {int(ledger['exclusion_reason'].eq('holdout_overlap').sum())}")
    print(f"{array_note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
