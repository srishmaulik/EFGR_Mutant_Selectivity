#!/usr/bin/env python3
import argparse
import json
import os
import re
import zipfile
from pathlib import Path

import pandas as pd
from rdkit import Chem


def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def is_missing(x) -> bool:
    return pd.isna(x) or str(x).strip() == ""


def find_col(cols, patterns):
    for pat in patterns:
        for c in cols:
            if re.search(pat, c, re.I):
                return c
    return None


def find_genotype_col(cols):
    for wanted in ["target_string", "target", "arm", "genotype", "mutation"]:
        for c in cols:
            if c.lower() == wanted:
                return c
    for c in cols:
        if re.search(r"genotype|mutation|construct|target", c, re.I) and c.lower() != "construct_class":
            return c
    return None


def smiles_info(value):
    if is_missing(value):
        return "", "", "missing_structure"
    mol = Chem.MolFromSmiles(str(value))
    if mol is None:
        return "", "", "unparseable_structure"
    return Chem.MolToSmiles(mol, isomericSmiles=True), Chem.MolToInchiKey(mol), ""


def parse_relation(value):
    if is_missing(value):
        return "", "approximate/unknown"
    text = str(value).strip()
    if text.upper() in {"NONE", ""}:
        return "", "approximate/unknown"
    if text in {"=", "=="}:
        return "=", "exact"
    if text in {"<", ">", "<=", ">="}:
        return text, "censored"
    return text, "approximate/unknown"


def unit_to_nm(value, units):
    try:
        val = float(value)
    except Exception:
        return None
    u = str(units).strip().lower()
    if u in {"nm", "nanomolar", "nanomol/l", "nanomole", "6"}:
        return val
    if u in {"um", "µm", "micromolar", "micromol/l", "5"}:
        return val * 1000.0
    if u in {"m", "mol/l", "molar"}:
        return val * 1e9
    if u in {"pm", "picomolar"}:
        return val / 1000.0
    return None


def genotype_status(text):
    if is_missing(text):
        return "", "pending", "genotype_unresolved"
    s = str(text).strip()
    if re.search(r"del\s*\d", s, re.I) or re.search(r"\d+\s*-\s*\d+", s):
        return "UNLABELED", "pending", "deletion_or_range_not_mapped_to_clinical_genotype"
    muts = re.findall(r"[A-Z]\d{3,4}[A-Z]", s.upper())
    if muts:
        return "+".join(dict.fromkeys(muts)), "candidate", "single_point_mutation_construct"
    if re.search(r"\b(wt|wild\s*type|wild-type)\b", s, re.I):
        return "UNLABELED", "pending", "depositor_wt_putative_not_confirmed_wt"
    return "", "pending", "genotype_unresolved"


def biochemical_context(text):
    s = str(text).lower() if not is_missing(text) else ""
    if any(k in s for k in ["cell", "cellular", "ba/f3", "pc9", "h1975", "hek", "a431"]):
        return False, "cellular_or_mixed_context"
    if any(k in s for k in ["enzyme", "enzymatic", "biochemical", "kinase", "purified", "protein"]):
        return True, "biochemical_context_supported_by_local_text"
    return False, "biochemical_context_unresolved"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    root = Path(args.project_root).resolve()
    run = Path(args.run_dir).resolve()
    audit = run / "audit"
    catalogue = run / "catalogue"
    extract_dir = run / "pubchem_extract"
    summary = json.loads((audit / "phase0_summary.json").read_text())
    zip_paths = [root / p for p in summary.get("pubchem_zip_paths", []) if "pubchem" in p.lower()]

    funnel = []
    admitted = []
    pending = []
    inventory = []
    if not zip_paths:
        pd.DataFrame([{"stage": "zip_discovery", "rows": 0, "reason": "pubchem_zip_missing"}]).to_csv(audit / "stage1b_pubchem_funnel.csv", index=False)
        pd.DataFrame().to_csv(catalogue / "pubchem_measurements_admitted.csv", index=False)
        pd.DataFrame().to_csv(catalogue / "pubchem_measurements_pending.csv", index=False)
        print("PubChem ZIP missing; no PubChem rows admitted")
        return 0

    zpath = zip_paths[0]
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(extract_dir)
        names = zf.namelist()
    for name in names:
        p = extract_dir / name
        inventory.append({"archive_member": name, "extracted_path": str(p.relative_to(run)), "is_file": p.is_file(), "suffix": p.suffix.lower()})
    pd.DataFrame(inventory).to_csv(audit / "pubchem_archive_inventory.csv", index=False)

    candidate_tables = []
    structure_map = {}
    raw_assay_text = {}
    for dirpath, _, filenames in os.walk(extract_dir):
        for fn in filenames:
            path = Path(dirpath) / fn
            if path.suffix.lower() == ".json" and path.name.startswith("aid_"):
                aid = path.stem.replace("aid_", "")
                raw_assay_text[aid] = path.read_text(errors="replace")[:200000]
            if path.suffix.lower() != ".csv":
                continue
            try:
                df = read_csv(path)
            except Exception as exc:
                pending.append({"source_file": str(path.relative_to(run)), "pending_reason": f"csv_read_error:{exc}"})
                continue
            cols = list(df.columns)
            endpoint_col = find_col(cols, [r"standard_type", r"endpoint", r"activity.*type", r"measure"])
            value_col = find_col(cols, [r"standard_value", r"ic50.*value", r"value", r"activity"])
            unit_col = find_col(cols, [r"standard_units", r"unit"])
            smiles_col = find_col(cols, [r"canonical_smiles", r"smiles"])
            cid_col = find_col(cols, [r"\bcid\b", r"pubchem_cid"])
            sid_col = find_col(cols, [r"\bsid\b", r"pubchem_sid"])
            rel_col = find_col(cols, [r"relation", r"qualifier", r"operator"])
            genotype_col = find_genotype_col(cols)
            desc_col = find_col(cols, [r"description", r"assay", r"title", r"protocol"])
            if {"sid", "cid", "smiles"}.issubset({c.lower() for c in cols}):
                lower = {c.lower(): c for c in cols}
                for _, srow in df.iterrows():
                    smiles = srow.get(lower["smiles"])
                    for key_col in ["sid", "cid"]:
                        key = str(srow.get(lower[key_col], "")).strip()
                        if key and not is_missing(smiles):
                            structure_map[(key_col, key)] = smiles
            if endpoint_col and value_col and (unit_col or value_col.lower().endswith("_nm")) and (smiles_col or cid_col or sid_col):
                candidate_tables.append((path, df, {
                    "endpoint_col": endpoint_col, "value_col": value_col, "unit_col": unit_col, "smiles_col": smiles_col,
                    "cid_col": cid_col, "sid_col": sid_col, "rel_col": rel_col, "genotype_col": genotype_col, "desc_col": desc_col,
                }))
            else:
                funnel.append({"source": str(path.relative_to(run)), "stage": "table_screen", "rows": len(df), "reason": "not_activity_table_or_missing_required_columns"})

    for path, df, cols in candidate_tables:
        funnel.append({"source": str(path.relative_to(run)), "stage": "rows_in", "rows": len(df), "reason": "candidate_pubchem_activity_rows"})
        for i, row in df.iterrows():
            endpoint = str(row.get(cols["endpoint_col"], ""))
            value = row.get(cols["value_col"])
            units = "nM" if str(cols["value_col"]).lower().endswith("_nm") else row.get(cols["unit_col"])
            nm_value = unit_to_nm(value, units)
            reasons = []
            if "ic50" not in endpoint.lower() or nm_value is None:
                reasons.append("endpoint_or_structure_unresolved:nonnumeric_or_non_ic50_or_units_not_convertible")
            smiles = row.get(cols["smiles_col"]) if cols.get("smiles_col") else None
            if is_missing(smiles) and cols.get("sid_col"):
                smiles = structure_map.get(("sid", str(row.get(cols["sid_col"], "")).strip()))
            if is_missing(smiles) and cols.get("cid_col"):
                smiles = structure_map.get(("cid", str(row.get(cols["cid_col"], "")).strip()))
            can_smiles, inchikey, smiles_reason = smiles_info(smiles)
            if smiles_reason:
                reasons.append("endpoint_or_structure_unresolved:" + smiles_reason)
            relation, exactness = parse_relation(row.get(cols["rel_col"])) if cols.get("rel_col") else ("", "approximate/unknown")
            genotype_text = row.get(cols["genotype_col"]) if cols.get("genotype_col") else ""
            genotype, genotype_kind, genotype_reason = genotype_status(genotype_text)
            aid_text = str(row.get("aid", "")).strip() if "aid" in df.columns else ""
            desc = " ".join(str(row.get(c, "")) for c in [cols.get("desc_col"), cols.get("endpoint_col")] if c)
            context_text = desc + " " + raw_assay_text.get(aid_text, "")
            is_biochem, context_reason = biochemical_context(context_text)
            if genotype_kind != "candidate":
                reasons.append(genotype_reason)
            if not is_biochem:
                reasons.append(context_reason)
            # The package-level prompt requires local paper-provenance resolution and bin-language resolution.
            # This generic qualifier records unresolved status unless explicit local columns prove otherwise.
            bin_col = find_col(list(df.columns), [r"bin"])
            prov_col = find_col(list(df.columns), [r"document_chembl", r"patent", r"publication", r"xref"])
            if bin_col is None or str(row.get(bin_col, "")).lower() not in {"resolved", "not_binned", "no_bin_language"}:
                reasons.append("binning_status_unresolved")
            if prov_col is None or is_missing(row.get(prov_col)):
                reasons.append("paper_provenance_unresolved_from_local_evidence")
            else:
                reasons.append("paper_provenance_unresolved_from_local_evidence")
            rec = {
                "row_uid": f"pubchem_{len(admitted) + len(pending):08d}",
                "source_file": str(path.relative_to(run)), "source_pool": "PUBCHEM", "activity_id": "",
                "molecule_chembl_id": "", "canonical_smiles": can_smiles, "rdkit_canonical_smiles": can_smiles,
                "inchikey": inchikey, "endpoint_class": "pubchem_biochem_ic50_candidate", "relation": relation,
                "standard_value": nm_value, "standard_units": "nM", "pchembl_value": "", "genotype": genotype,
                "genotype_confidence": "depositor_construct_unconfirmed" if genotype_kind == "candidate" else "unknown_unlabeled_not_wt",
                "context": "biochemical" if is_biochem else "unresolved", "assay_chembl_id": "", "assay_type": "",
                "bao_label": "", "assay_description": desc, "document_chembl_id": row.get(prov_col, "") if prov_col else "",
                "tier": "pubchem_local_package", "mol_in_vt": "", "exactness_status": exactness,
                "quarantine_status": "not_applicable_pubchem", "eligibility_status": "", "eligibility_reason": "",
            }
            if reasons:
                rec["eligibility_status"] = "pending"
                rec["pending_reason"] = ";".join(dict.fromkeys(reasons))
                pending.append(rec)
            else:
                rec["eligibility_status"] = "eligible"
                rec["eligibility_reason"] = "pubchem_local_endpoint_structure_genotype_context_binning_provenance_resolved"
                admitted.append(rec)

    admitted_df = pd.DataFrame(admitted)
    pending_df = pd.DataFrame(pending)
    admitted_df.to_csv(catalogue / "pubchem_measurements_admitted.csv", index=False)
    pending_df.to_csv(catalogue / "pubchem_measurements_pending.csv", index=False)
    if len(admitted_df):
        for reason, count in admitted_df["eligibility_reason"].value_counts().items():
            funnel.append({"source": "PUBCHEM", "stage": "eligible", "rows": int(count), "reason": reason})
    if len(pending_df):
        reason_counts = pending_df.get("pending_reason", pd.Series(["pending_unresolved"] * len(pending_df))).value_counts()
        for reason, count in reason_counts.items():
            funnel.append({"source": "PUBCHEM", "stage": "pending", "rows": int(count), "reason": reason})
    pd.DataFrame(funnel).to_csv(audit / "stage1b_pubchem_funnel.csv", index=False)
    print("Stage 1b PubChem funnel")
    if funnel:
        print(pd.DataFrame(funnel).groupby(["source", "stage", "reason"], dropna=False)["rows"].sum().reset_index().to_string(index=False))
    else:
        print("No candidate PubChem activity rows found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
