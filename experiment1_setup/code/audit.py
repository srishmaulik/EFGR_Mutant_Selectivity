#!/usr/bin/env python3
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
PROJECT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parents[1]
DATA = PROJECT / "modeling_prep_mtl_20261108_204359"
AMBIG = "MUTANT|AMBIGUOUS_PANEL|IC50|biochemical"

try:
    from rdkit import Chem
except Exception:
    Chem = None


def clean(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def inchikey(smiles):
    if Chem is None or not clean(smiles):
        return ""
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToInchiKey(mol) if mol is not None else ""


def append_summary(text):
    p = EXP / "reports" / "summary.md"
    with p.open("a") as f:
        f.write(text.rstrip() + "\n")


def md_table(df, max_rows=60):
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


def build_old_holdout_sets():
    pair_table = PROJECT / "Data" / "00-egfr_capstone_data_package_v2" / "egfr_chembl37_wt_mutant_pairs_v3c.csv"
    primary = PROJECT / "modeling_prep_v3" / "modeling_pairs_primary.csv"
    split_files = sorted(PROJECT.glob("**/split_assignment.csv"))
    candidates = []
    for p in split_files:
        try:
            df = pd.read_csv(p, nrows=3)
            if {"document_chembl_id", "split"}.issubset(df.columns):
                candidates.append(str(p.relative_to(PROJECT)))
        except Exception:
            pass
    prim = pd.read_csv(primary, dtype=str)
    split_counts = prim["split"].value_counts().to_dict()
    if split_counts.get("train") != 1176 or split_counts.get("val") != 71 or split_counts.get("test") != 70:
        raise RuntimeError(f"Unexpected original primary split counts: {split_counts}")
    held = prim[prim["split"].isin(["val", "test"])].copy()
    doc_rows = []
    for col in ["document_chembl_id", "mut_lab_document_chembl_id", "ref_lab_document_chembl_id"]:
        if col in held.columns:
            for val in sorted({clean(x) for x in held[col].dropna() if clean(x)}):
                doc_rows.append({"document_id": val, "source_file": str(primary.relative_to(PROJECT)), "source_column": col})
    comp_rows = []
    for col in ["molecule_chembl_id", "mut_lab_molecule_chembl_id", "ref_lab_molecule_chembl_id"]:
        if col in held.columns:
            for val in sorted({clean(x) for x in held[col].dropna() if clean(x)}):
                comp_rows.append({"id_type": "compound_group_key", "id_value": f"CHEMBL:{val}", "raw_value": val, "source_file": str(primary.relative_to(PROJECT)), "source_column": col})
    for col in ["canonical_smiles", "mut_lab_canonical_smiles", "ref_lab_canonical_smiles"]:
        if col in held.columns:
            for smi in sorted({clean(x) for x in held[col].dropna() if clean(x)}):
                ik = inchikey(smi)
                if ik:
                    comp_rows.append({"id_type": "compound_group_key", "id_value": f"IK:{ik}", "raw_value": smi, "source_file": str(primary.relative_to(PROJECT)), "source_column": col})
                comp_rows.append({"id_type": "smiles", "id_value": smi, "raw_value": smi, "source_file": str(primary.relative_to(PROJECT)), "source_column": col})
    docs = pd.DataFrame(doc_rows).drop_duplicates()
    comps = pd.DataFrame(comp_rows).drop_duplicates()
    docs.to_csv(EXP / "reports" / "old_holdout_protection_docs.csv", index=False)
    comps.to_csv(EXP / "reports" / "old_holdout_protection_compounds.csv", index=False)
    return pair_table, primary, candidates, docs, comps


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    (EXP / "reports").mkdir(exist_ok=True)
    (EXP / "reports" / "summary.md").write_text("# Experiment 1 Setup Summary\n\n")

    pair_table, primary, split_candidates, old_docs, old_comps = build_old_holdout_sets()
    append_summary("## Old Benchmark Protection Sets\n")
    append_summary(f"Pair reference file found: `{pair_table.relative_to(PROJECT)}`. Split assignments used: `{primary.relative_to(PROJECT)}` with columns `split`, document columns `document_chembl_id`, `mut_lab_document_chembl_id`, `ref_lab_document_chembl_id`, and compound columns `molecule_chembl_id`, `mut_lab_molecule_chembl_id`, `ref_lab_molecule_chembl_id`, plus canonical SMILES columns when present. Candidate split files found: `{split_candidates}`.\n")
    append_summary(f"Persisted old val/test protection docs: {old_docs['document_id'].nunique() if len(old_docs) else 0}; compound identifiers: {old_comps['id_value'].nunique() if len(old_comps) else 0}.\n")

    arr = np.load(DATA / "mtl_training_matrices.npz", allow_pickle=True)
    X, Y, M = arr["X"], arr["Y"], arr["M"]
    task_keys = [str(x) for x in arr["task_keys"]]
    row_manifest = pd.read_csv(DATA / "row_manifest.csv")
    task_manifest = pd.read_csv(DATA / "task_manifest.csv")
    ledger = pd.read_csv(DATA / "measurements_ledger.csv", dtype=str, low_memory=False)
    assert X.shape == (31801, 2048), X.shape
    assert Y.shape == (31801, 136), Y.shape
    assert M.shape == (31801, 136), M.shape
    assert len(row_manifest) == 31801
    assert np.all(M.sum(axis=1) == 1)
    key_to_idx = {k: i for i, k in enumerate(task_keys)}
    rng = np.random.default_rng(SEED)
    for idx in rng.choice(len(row_manifest), size=20, replace=False):
        col = int(np.flatnonzero(M[idx])[0])
        assert abs(float(row_manifest.iloc[idx]["pActivity"]) - float(Y[idx, col])) < 1e-5
        assert row_manifest.iloc[idx]["task_key"] == task_keys[col]
    amb_idx = key_to_idx[AMBIG]
    keep_rows = M[:, amb_idx] == 0
    keep_cols = np.ones(len(task_keys), dtype=bool)
    keep_cols[amb_idx] = False
    Xr, Yr, Mr = X[keep_rows], Y[keep_rows][:, keep_cols], M[keep_rows][:, keep_cols]
    kept_task_keys = [k for i, k in enumerate(task_keys) if i != amb_idx]
    retained = row_manifest.loc[keep_rows].copy().reset_index(drop=True)
    retained["retained_row_index"] = np.arange(len(retained))
    if Xr.shape != (31298, 2048) or Yr.shape != (31298, 135) or Mr.shape != (31298, 135):
        append_summary(f"AUDIT STOP: after dropping `{AMBIG}`, got X={Xr.shape}, Y={Yr.shape}, M={Mr.shape}; expected rows=31298 and tasks=135.\n")
        raise SystemExit(2)
    retained_tasks = task_manifest[task_manifest["task_key"].isin(kept_task_keys)].copy()
    retained_tasks["new_task_idx"] = retained_tasks["task_key"].map({k: i for i, k in enumerate(kept_task_keys)})
    retained_tasks = retained_tasks.sort_values("new_task_idx")

    led_cols = ["measurement_key", "inchikey", "smiles_canonical", "compound_chembl_id", "resolved_compound_id", "identity_keys", "document_key"]
    joined = retained.merge(ledger[led_cols], on="measurement_key", how="left", suffixes=("", "_ledger"))
    if "document_key_ledger" in joined.columns:
        joined["document_key"] = joined["document_key"].fillna(joined["document_key_ledger"])
    resolved = ledger[ledger["resolved_compound_id"].fillna("").astype(str).str.len() > 0].copy()
    chembl_map = {}
    ik_map = {}
    smi_map = {}
    for _, r in resolved.iterrows():
        group = clean(r["resolved_compound_id"])
        if clean(r.get("compound_chembl_id")):
            chembl_map.setdefault(clean(r["compound_chembl_id"]), set()).add(group)
        if clean(r.get("inchikey")):
            ik_map.setdefault(clean(r["inchikey"]), set()).add(group)
        if clean(r.get("smiles_canonical")):
            smi_map.setdefault(clean(r["smiles_canonical"]), set()).add(group)
    bridged = 0
    conflicts = []
    group_keys = []
    unresolved_rows = []
    for i, r in joined.iterrows():
        group = clean(r.get("resolved_compound_id"))
        if group:
            group_keys.append(group)
            continue
        candidates = set()
        cid = clean(r.get("compound_chembl_id"))
        if cid and cid in chembl_map:
            candidates |= chembl_map[cid]
        if not candidates and clean(r.get("inchikey")) in ik_map:
            candidates |= ik_map[clean(r.get("inchikey"))]
        if not candidates and clean(r.get("smiles_canonical")) in smi_map:
            candidates |= smi_map[clean(r.get("smiles_canonical"))]
        if len(candidates) == 1:
            group_keys.append(next(iter(candidates)))
            bridged += 1
        elif len(candidates) > 1:
            conflicts.append({"array_row_index": r["array_row_index"], "measurement_key": r["measurement_key"], "candidate_groups": ";".join(sorted(candidates)), "inchikey": r.get("inchikey", ""), "smiles_canonical": r.get("smiles_canonical", "")})
            group_keys.append("")
            unresolved_rows.append(i)
        elif clean(r.get("inchikey")):
            group_keys.append("IK:" + clean(r.get("inchikey")))
            bridged += 1
        elif clean(r.get("smiles_canonical")):
            group_keys.append("SMILES:" + clean(r.get("smiles_canonical")))
            bridged += 1
        else:
            group_keys.append("")
            unresolved_rows.append(i)
    joined["compound_group_key"] = group_keys
    unresolved = joined[joined["compound_group_key"].fillna("").eq("")].copy()
    unresolved.to_csv(EXP / "reports" / "quarantined_unresolved_identity.csv", index=False)
    pd.DataFrame(conflicts).to_csv(EXP / "reports" / "identity_bridge_conflicts.csv", index=False)
    retained_ok = joined[joined["compound_group_key"].fillna("").ne("")].copy().reset_index(drop=True)
    retained_ok.to_csv(EXP / "reports" / "audit_retained_rows.csv", index=False)
    retained_tasks.to_csv(EXP / "reports" / "retained_task_manifest.csv", index=False)
    np.savez_compressed(EXP / "splits" / "retained_arrays_metadata.npz", X_shape=np.array(Xr.shape), Y_shape=np.array(Yr.shape), M_shape=np.array(Mr.shape), task_keys=np.array(kept_task_keys, dtype=object), kept_array_row_indices=retained["array_row_index"].to_numpy())

    comp_task = retained_ok.groupby("task_key").agg(retained_rows=("array_row_index", "size"), distinct_compounds=("compound_group_key", "nunique")).reset_index()
    comp_task.to_csv(EXP / "reports" / "audit_compounds_per_task.csv", index=False)
    rows_comp = retained_ok.groupby("compound_group_key").agg(rows=("array_row_index", "size"), distinct_tasks=("task_key", "nunique")).reset_index().sort_values("rows", ascending=False)
    rows_comp.to_csv(EXP / "reports" / "audit_rows_per_compound.csv", index=False)
    status_counts = retained_ok.groupby("genotype_status").agg(rows=("array_row_index", "size"), distinct_compounds=("compound_group_key", "nunique")).reset_index()
    status_counts.to_csv(EXP / "reports" / "audit_genotype_status_counts.csv", index=False)
    append_summary("## Audit After AMBIGUOUS_PANEL Drop\n")
    append_summary(f"Retained rows: {len(retained_ok)}; retained tasks: {len(kept_task_keys)}; unique compounds: {retained_ok['compound_group_key'].nunique()}. Previously unresolved rows bridged or minted from exact identity: {bridged}; quarantined unresolved/conflicting rows: {len(unresolved)}.\n")
    append_summary("Per genotype_status counts:\n" + md_table(status_counts) + "\n")
    append_summary("Top compounds by row count:\n" + md_table(rows_comp.head(20)) + "\n")
    print("audit.py PASS")


if __name__ == "__main__":
    main()
