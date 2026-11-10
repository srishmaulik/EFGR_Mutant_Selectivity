#!/usr/bin/env python3
import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def safe_cols_no_targets(path: Path) -> list[str]:
    cols = list(pd.read_csv(path, nrows=0).columns)
    return [c for c in cols if "delta" not in c.lower() and "target" not in c.lower()]


def is_missing(x) -> bool:
    return pd.isna(x) or str(x).strip() == ""


def mol_ids(smiles):
    if is_missing(smiles):
        return "", "", "", "missing_smiles"
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return "", "", "", "smiles_parse_failed"
    can = Chem.MolToSmiles(mol, isomericSmiles=True)
    ik = Chem.MolToInchiKey(mol)
    try:
        scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold = Chem.MolToSmiles(scaf_mol, isomericSmiles=True) if scaf_mol is not None and scaf_mol.GetNumAtoms() else "NO_RING_SCAFFOLD"
        issue = ""
    except Exception as exc:
        scaffold = ""
        issue = f"scaffold_failed:{exc}"
    return can, ik, scaffold, issue


def find_cols(cols, pattern):
    return [c for c in cols if re.search(pattern, c, re.I)]


def document_id_cols(cols):
    out = []
    for c in cols:
        low = c.lower()
        if "year" in low or "journal" in low or "title" in low:
            continue
        if "document_chembl_id" in low or re.search(r"(^|_)doc(ument)?_?id$", low) or re.search(r"paper_?id$", low) or re.search(r"publication_?id$", low):
            out.append(c)
    return out


def genotype_col(cols):
    for c in cols:
        if c.lower() == "genotype" or "genotype" in c.lower() or "mutant" in c.lower():
            return c
    return None


def smiles_col(cols):
    for c in cols:
        if c.lower() == "canonical_smiles" or "smiles" in c.lower():
            return c
    return None


def collect_split_docs(root: Path, original: pd.DataFrame) -> tuple[set[str], str, list[str]]:
    docs = set()
    evidence = []
    doc_cols = document_id_cols(original.columns)
    if doc_cols and "split" in original.columns:
        held = original[original["split"].isin(["val", "test"])]
        for c in doc_cols:
            vals = {str(x).strip() for x in held[c].dropna().unique() if str(x).strip()}
            docs |= vals
            if vals:
                evidence.append(f"original_pairs:{c}:{len(vals)}")
    for dirpath, _, filenames in os.walk(root):
        if ".git" in Path(dirpath).parts:
            continue
        for fn in filenames:
            if fn != "split_assignment.csv":
                continue
            path = Path(dirpath) / fn
            try:
                df = read_csv(path)
            except Exception:
                continue
            if "split" not in df.columns:
                continue
            scols = document_id_cols(df.columns)
            held = df[df["split"].isin(["val", "test"])]
            for c in scols:
                vals = {str(x).strip() for x in held[c].dropna().unique() if str(x).strip()}
                docs |= vals
                if vals:
                    evidence.append(f"{path.relative_to(root)}:{c}:{len(vals)}")
    status = "EVALUATED" if docs else "UNKNOWN"
    return docs, status, evidence


def explicit_wt(genotype, description) -> bool:
    g = str(genotype).strip().lower()
    d = str(description).lower()
    if g in {"wt", "wild type", "wild-type", "egfr wt", "egfr wild type", "wildtype"}:
        return True
    return bool(re.search(r"\b(wt|wild\s*type|wild-type)\b", d) and re.search(r"\bconstruct|enzyme|protein|egfr\b", d))


def is_mutant(genotype) -> bool:
    g = str(genotype).strip().upper()
    return bool(g and g not in {"WT", "WILD TYPE", "WILD-TYPE", "UNLABELED"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    root = Path(args.project_root).resolve()
    run = Path(args.run_dir).resolve()
    audit = run / "audit"
    catalogue = run / "catalogue"
    summary = json.loads((audit / "phase0_summary.json").read_text())

    eligible_parts = []
    for name in ["measurements_eligible_preoverlap.csv", "pubchem_measurements_admitted.csv"]:
        path = catalogue / name
        if path.exists() and path.stat().st_size > 0:
            df = read_csv(path)
            if len(df):
                eligible_parts.append(df)
    eligible = pd.concat(eligible_parts, ignore_index=True) if eligible_parts else pd.DataFrame()
    pending_parts = []
    for name in ["measurements_pending_preoverlap.csv", "pubchem_measurements_pending.csv"]:
        path = catalogue / name
        if path.exists() and path.stat().st_size > 0:
            df = read_csv(path)
            if len(df):
                pending_parts.append(df)
    pending = pd.concat(pending_parts, ignore_index=True) if pending_parts else pd.DataFrame()

    orig_path = root / summary["original_pairs_path"]
    original = read_csv(orig_path, usecols=safe_cols_no_targets(orig_path))
    old_split_counts = original["split"].value_counts(dropna=False).to_dict() if "split" in original.columns else {}
    scol = smiles_col(original.columns)
    gcol = genotype_col(original.columns)
    if scol:
        ids = original[scol].apply(mol_ids)
        original["rdkit_canonical_smiles"] = [x[0] for x in ids]
        original["inchikey"] = [x[1] for x in ids]
        original["scaffold_id"] = [x[2] for x in ids]
        original["scaffold_issue"] = [x[3] for x in ids]
    else:
        original["rdkit_canonical_smiles"] = ""
        original["inchikey"] = ""
        original["scaffold_id"] = ""
        original["scaffold_issue"] = "missing_smiles_column"
    if gcol and gcol != "genotype":
        original["genotype"] = original[gcol]
    elif "genotype" not in original.columns:
        original["genotype"] = ""
    original["pair_key"] = original["inchikey"].astype(str) + "|" + original["genotype"].astype(str)

    held = original[original["split"].isin(["val", "test"])] if "split" in original.columns else original.iloc[0:0]
    train = original[original["split"].eq("train")] if "split" in original.columns else original.iloc[0:0]
    held_mols = set(held["inchikey"].dropna().astype(str)) - {""}
    held_pairs = set(held["pair_key"].dropna().astype(str)) - {"|"}
    held_scaffolds = set(held["scaffold_id"].dropna().astype(str)) - {""}
    held_docs, paper_check_status, paper_evidence = collect_split_docs(root, original)

    orig_overlap = {
        "old_split_counts_no_targets_loaded": old_split_counts,
        "train_vs_heldout_molecule_overlap_count": len((set(train["inchikey"]) - {""}) & held_mols),
        "train_vs_heldout_pair_key_overlap_count": len((set(train["pair_key"]) - {"|"}) & held_pairs),
        "train_vs_heldout_scaffold_overlap_count": len((set(train["scaffold_id"]) - {""}) & held_scaffolds),
        "paper_check_status": paper_check_status,
        "paper_evidence": paper_evidence,
    }
    doc_cols = document_id_cols(original.columns)
    if doc_cols:
        train_docs = set()
        held_docs_orig = set()
        for c in doc_cols:
            train_docs |= {str(x).strip() for x in train[c].dropna().unique() if str(x).strip()}
            held_docs_orig |= {str(x).strip() for x in held[c].dropna().unique() if str(x).strip()}
        orig_overlap["train_vs_heldout_paper_overlap_count"] = len(train_docs & held_docs_orig)
    else:
        orig_overlap["train_vs_heldout_paper_overlap_count"] = "UNKNOWN_no_document_column"
    (audit / "original_split_overlap.json").write_text(json.dumps(orig_overlap, indent=2, sort_keys=True, default=str))

    scaffold_failures = []
    disagreements = []
    if len(eligible):
        if "rdkit_canonical_smiles" not in eligible.columns or "inchikey" not in eligible.columns:
            ids = eligible["canonical_smiles"].apply(mol_ids)
            eligible["rdkit_canonical_smiles"] = [x[0] for x in ids]
            eligible["inchikey"] = [x[1] for x in ids]
            eligible["scaffold_id"] = [x[2] for x in ids]
            eligible["scaffold_issue"] = [x[3] for x in ids]
        else:
            ids = eligible["canonical_smiles"].apply(mol_ids)
            eligible["scaffold_id"] = [x[2] for x in ids]
            eligible["scaffold_issue"] = [x[3] for x in ids]
        eligible["pair_key"] = eligible["inchikey"].astype(str) + "|" + eligible.get("genotype", "").astype(str)
        if paper_check_status == "UNKNOWN":
            eligible["paper_check"] = "UNKNOWN"
            eligible["doc_in_old_heldout"] = "UNKNOWN"
        else:
            eligible["paper_check"] = "EVALUATED"
            eligible["doc_in_old_heldout"] = eligible.get("document_chembl_id", pd.Series([""] * len(eligible))).astype(str).isin(held_docs)
        eligible["mol_in_old_heldout"] = eligible["inchikey"].astype(str).isin(held_mols)
        eligible["pair_in_old_heldout"] = eligible["pair_key"].astype(str).isin(held_pairs)
        eligible["scaffold_in_old_heldout"] = eligible["scaffold_id"].astype(str).isin(held_scaffolds)
        for _, row in eligible[eligible["scaffold_issue"].astype(str).ne("")].iterrows():
            scaffold_failures.append({"row_uid": row.get("row_uid"), "canonical_smiles": row.get("canonical_smiles"), "scaffold_issue": row.get("scaffold_issue")})
        if "mol_in_vt" in eligible.columns:
            for _, row in eligible.iterrows():
                raw = str(row.get("mol_in_vt", "")).strip().lower()
                if raw in {"true", "1", "yes", "y", "t", "val/test", "vt"}:
                    raw_bool = True
                elif raw in {"false", "0", "no", "n", "f"}:
                    raw_bool = False
                else:
                    continue
                comp = bool(row.get("mol_in_old_heldout"))
                if raw_bool != comp:
                    disagreements.append({"row_uid": row.get("row_uid"), "source_file": row.get("source_file"), "mol_in_vt_raw": row.get("mol_in_vt"), "computed_mol_in_old_heldout": comp})

    pd.DataFrame(scaffold_failures).to_csv(audit / "scaffold_failures.csv", index=False)
    pd.DataFrame(disagreements).to_csv(audit / "mol_in_vt_disagreements.csv", index=False)
    eligible.to_csv(catalogue / "measurements_eligible.csv", index=False)
    pending.to_csv(catalogue / "measurements_pending.csv", index=False)

    # Same-document, same-molecule Claude-pool delta pair candidates. PubChem rows are not paired.
    pending_pairs = []
    qualified_pairs = []
    if len(eligible):
        claude = eligible[(eligible.get("source_pool", "") != "PUBCHEM") & (eligible.get("endpoint_class", "") == "biochem_ic50_exact")].copy()
        for (doc, molkey), grp in claude.groupby(["document_chembl_id", "inchikey"], dropna=False):
            mutants = grp[grp["genotype"].map(is_mutant)]
            wts = grp[grp.apply(lambda r: explicit_wt(r.get("genotype"), r.get("assay_description")), axis=1)]
            if len(mutants) == 0 or len(wts) == 0:
                continue
            for _, m in mutants.iterrows():
                for _, w in wts.iterrows():
                    same_assay = str(m.get("assay_chembl_id")) == str(w.get("assay_chembl_id"))
                    evidence = {
                        "mutant_activity_id": m.get("activity_id"), "wt_activity_id": w.get("activity_id"),
                        "document_chembl_id": doc, "inchikey": molkey, "molecule_chembl_id": m.get("molecule_chembl_id"),
                        "canonical_smiles": m.get("canonical_smiles"), "mutant_genotype": m.get("genotype"), "wt_genotype": w.get("genotype"),
                        "same_assay_chembl_id": same_assay, "mutant_assay_chembl_id": m.get("assay_chembl_id"),
                        "wt_assay_chembl_id": w.get("assay_chembl_id"), "endpoint_evidence": "both endpoint_class=biochem_ic50_exact",
                        "context_evidence": f"mut_ctx={m.get('context')}; wt_ctx={w.get('context')}; mut_bao={m.get('bao_label')}; wt_bao={w.get('bao_label')}",
                        "condition_evidence_fields": "ctx;bao_label;assay_description;assay_chembl_id",
                    }
                    # The local files do not provide a universal row-level WT-audit corroboration column for all candidates.
                    evidence["pending_reason"] = "wt_construct_evidence_or_condition_compatibility_not_fully_corroborated_from_local_audit"
                    pending_pairs.append(evidence)
    pd.DataFrame(pending_pairs).to_csv(audit / "delta_pair_candidates_pending.csv", index=False)

    original_pairs = read_csv(catalogue / "original_pairs_provenance_no_targets.csv")
    original_pairs["is_original"] = True
    if "split" in original_pairs.columns:
        original_pairs["old_split"] = original_pairs["split"]
    else:
        original_pairs["old_split"] = "UNKNOWN"
    original_pairs["candidate_status"] = "original_reference_candidate_provisional"
    original_pairs["comparability_evidence"] = "original pair file provenance; target columns not loaded in this inventory run"
    original_pairs["sign_convention_check"] = "UNKNOWN_no_target_columns_loaded_to_protect_test_targets"
    new_pairs = pd.DataFrame(qualified_pairs)
    if len(new_pairs):
        new_pairs["is_original"] = False
        new_pairs["old_split"] = "not_assigned"
        new_pairs["candidate_status"] = "qualified_same_paper_candidate"
    delta_catalogue = pd.concat([original_pairs, new_pairs], ignore_index=True, sort=False)
    delta_catalogue.to_csv(catalogue / "delta_pair_candidates.csv", index=False)

    print("Stage 2 overlap and pair candidates")
    print(json.dumps(orig_overlap, indent=2, sort_keys=True, default=str))
    print(f"Eligible measurements with overlap columns: {len(eligible)}")
    print(f"Qualified new same-paper candidates: {len(new_pairs)}")
    print(f"Pending same-paper candidates: {len(pending_pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
