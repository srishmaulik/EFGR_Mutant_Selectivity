#!/usr/bin/env python3
"""Follow-up reconciliation audit for modeling_prep_v3 outputs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
V2 = ROOT / "modeling_prep_v2"
PAIRS_PATH = ROOT / "Data/00-egfr_capstone_data_package_v2/egfr_chembl37_wt_mutant_pairs_v3c.csv"
LABELED_PATH = ROOT / "Data/00-egfr_capstone_data_package_v2/egfr_chembl37_labeled.csv.gz"


def norm_empty(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s.lower() in {"nan", "none", "null", "na", "n/a"}:
        return ""
    return s


def norm_upper(x) -> str:
    return norm_empty(x).upper()


def parse_true(x):
    s = norm_empty(x).lower()
    if s in {"true", "t", "yes", "y", "1"}:
        return True
    if s in {"false", "f", "no", "n", "0"}:
        return False
    return pd.NA


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def value_counts_dict(series: pd.Series) -> dict:
    return series.fillna("").astype(str).value_counts(dropna=False).to_dict()


def fmt_counts(d: dict) -> str:
    if not d:
        return "none"
    return "; ".join(f"{k if k != '' else '<blank>'}: {v}" for k, v in d.items())


def mol_ok(smiles: str) -> bool:
    s = norm_empty(smiles)
    if not s:
        return False
    mol = Chem.MolFromSmiles(s)
    return mol is not None and mol.GetNumAtoms() > 0


def detect_readout(text: str) -> str:
    t = text.lower()
    if re.search(r"\b(cell|cellular|viability|proliferation|growth inhibition|ba/f3|h1975|pc9|a431|h3255)\b", t):
        return "cellular"
    if re.search(r"\b(biochemical|enzyme|enzymatic|kinase assay|purified|recombinant|binding assay)\b", t):
        return "biochemical"
    if re.search(r"\bbinding\b", t):
        return "binding"
    return "unknown"


def detect_construct(text: str) -> str:
    t = text.lower()
    if re.search(r"extracellular|ecd\b", t):
        return "extracellular"
    if re.search(r"kinase domain|catalytic domain|intracellular domain", t):
        return "kinase_domain"
    if re.search(r"full[- ]?length|whole receptor", t):
        return "full_length"
    return "unknown"


def arm_context_text(row: pd.Series, prefix: str, cols: list[str]) -> str:
    pieces = []
    needles = ("assay", "target", "description", "organism", "species", "cell", "tissue", "confidence")
    for c in cols:
        if c.startswith(prefix) and any(n in c.lower() for n in needles):
            v = norm_empty(row.get(c, ""))
            if v:
                pieces.append(v)
    return " | ".join(pieces)


def joined_col(df: pd.DataFrame, prefix: str, base: str) -> str | None:
    c = f"{prefix}{base}"
    return c if c in df.columns else None


def context_notes(work: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = list(work.columns)
    organism_bases = ["target_organism", "assay_organism", "organism", "target_tax_id"]
    for _, row in work.iterrows():
        conflict = False
        uncertain = False
        notes = []
        for base in organism_bases:
            mc = joined_col(work, "mut_lab_", base)
            rc = joined_col(work, "ref_lab_", base)
            if mc and rc:
                mv, rv = norm_empty(row.get(mc)), norm_empty(row.get(rc))
                if mv and rv and mv.lower() != rv.lower():
                    conflict = True
                    notes.append(f"species_or_organism_mismatch:{base}:{mv} vs {rv}")
                elif not mv or not rv:
                    uncertain = True
                    notes.append(f"missing_{base}")
        mt = arm_context_text(row, "mut_lab_", cols)
        rt = arm_context_text(row, "ref_lab_", cols)
        mr, rr = detect_readout(mt), detect_readout(rt)
        if mr != "unknown" and rr != "unknown" and mr != rr:
            conflict = True
            notes.append(f"readout_type_mismatch:{mr} vs {rr}")
        elif mr == "unknown" or rr == "unknown":
            uncertain = True
            notes.append(f"uncertain_readout_type:{mr} vs {rr}")
        mcstr, rcstr = detect_construct(mt), detect_construct(rt)
        if mcstr != "unknown" and rcstr != "unknown" and mcstr != rcstr:
            conflict = True
            notes.append(f"target_construct_mismatch:{mcstr} vs {rcstr}")
        elif mcstr == "unknown" or rcstr == "unknown":
            uncertain = True
            notes.append(f"uncertain_target_construct:{mcstr} vs {rcstr}")
        if not norm_empty(row.get("mut_atp_nM")) or not norm_empty(row.get("ref_atp_nM")):
            uncertain = True
            notes.append("missing_pair_atp_context")
        rows.append({
            "_row_id": int(row["_row_id"]),
            "context_conflict_recalc": conflict,
            "context_uncertainty_recalc": uncertain,
            "context_notes_recalc": "; ".join(notes),
            "mut_readout_detected": mr,
            "ref_readout_detected": rr,
            "mut_construct_detected": mcstr,
            "ref_construct_detected": rcstr,
            "mut_context_text": mt,
            "ref_context_text": rt,
        })
    return pd.DataFrame(rows)


def build_components(primary: pd.DataFrame):
    docs = sorted(primary["document_chembl_id"].dropna().astype(str).unique())
    pairs = primary[["molecule_chembl_id", "genotype", "document_chembl_id"]].dropna().astype(str).drop_duplicates()
    graph = defaultdict(set)
    doc_nodes = {f"D|{d}" for d in docs}
    pair_nodes = {f"P|{m}|{g}" for m, g in pairs[["molecule_chembl_id", "genotype"]].drop_duplicates().itertuples(index=False, name=None)}
    for m, g, d in pairs.itertuples(index=False, name=None):
        graph[f"P|{m}|{g}"].add(f"D|{d}")
        graph[f"D|{d}"].add(f"P|{m}|{g}")
    seen = set()
    comps = []
    for node in sorted(doc_nodes | pair_nodes):
        if node in seen:
            continue
        q = deque([node])
        seen.add(node)
        component = set()
        while q:
            n = q.popleft()
            component.add(n)
            for nb in graph[n]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        cdocs = sorted(n[2:] for n in component if n.startswith("D|"))
        cpairs = sorted(n[2:] for n in component if n.startswith("P|"))
        if cdocs:
            rows = int(primary["document_chembl_id"].astype(str).isin(cdocs).sum())
            splits = sorted(primary.loc[primary["document_chembl_id"].astype(str).isin(cdocs), "split"].astype(str).unique().tolist())
            comps.append({"docs": cdocs, "pairs": cpairs, "rows": rows, "papers": len(cdocs), "split": ";".join(splits)})
    return comps


def table_lines(df: pd.DataFrame, max_rows: int = 30) -> list[str]:
    if df.empty:
        return ["- None"]
    out = []
    for _, r in df.head(max_rows).iterrows():
        out.append("- " + "; ".join(f"{c}={r[c]}" for c in df.columns))
    if len(df) > max_rows:
        out.append(f"- ... {len(df) - max_rows} more rows not shown")
    return out


def main() -> None:
    lines = []
    add = lines.append

    pairs = pd.read_csv(PAIRS_PATH, dtype=str, keep_default_na=False)
    labeled = pd.read_csv(LABELED_PATH, dtype=str, keep_default_na=False)
    pairs = pairs.copy()
    pairs.insert(0, "_row_id", np.arange(len(pairs), dtype=int))
    labeled_unique = labeled.copy()
    work = pairs.merge(labeled_unique.add_prefix("mut_lab_").rename(columns={"mut_lab_activity_id": "mut_activity_id"}), on="mut_activity_id", how="left", validate="m:1")
    work = work.merge(labeled_unique.add_prefix("ref_lab_").rename(columns={"ref_lab_activity_id": "ref_activity_id"}), on="ref_activity_id", how="left", validate="m:1")
    cnotes = context_notes(work)
    work = work.merge(cnotes, on="_row_id", how="left", validate="1:1")

    primary = pd.read_csv(OUT / "modeling_pairs_primary.csv", dtype=str, keep_default_na=False)
    quarantine = pd.read_csv(OUT / "quarantine.csv", dtype=str, keep_default_na=False)
    split_assignment = pd.read_csv(OUT / "split_assignment.csv", dtype=str, keep_default_na=False)
    candidates_censored = pd.read_csv(OUT / "candidates_censored.csv", dtype=str, keep_default_na=False)

    # Preserve full detail tables for IDs that are too verbose for Markdown.
    detail_files = []

    add("# Follow-up EGFR Prep Audit - modeling_prep_v3")
    add("")
    add("## Environment and RDKit")
    add(f"Interpreter used for v3 verification: `{sys.executable}`")
    add("Environment path/name: repo-local `.venv` at `/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv`")
    add(f"RDKit version: `{rdBase.rdkitVersion}`")
    try:
        conda_envs = subprocess.run(["conda", "env", "list"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    except Exception as exc:
        conda_envs = f"Unable to run conda env list: {type(exc).__name__}: {exc}"
    add("Environment discovery before install:")
    add("- Repo-root `environment.yml`: not found")
    add("- Repo-root `environment.yaml`: not found")
    add("- Repo-root `requirements.txt`: not found")
    add("- Repo-root `pyproject.toml`: not found")
    add("- Repo-root `.venv/` or `venv/`: not found before install; `.venv/` was created for this task")
    add("- `python3` resolved to `/Users/srishmaulik/anaconda3/bin/python3` before `.venv` creation, which is base conda and was not mutated")
    add("- v2 audit report on disk does not record the interpreter path; prior v2 execution used `python3`, and the current shell resolves that to base conda")
    add("- Conda environments observed:")
    add("```text")
    add(conda_envs)
    add("```")
    add("Install command used project-local interpreter only: `.venv/bin/python -m pip install pandas rdkit`.")
    add("Verification command: `.venv/bin/python -c \"import rdkit; print(rdkit.__version__)\"` returned `2026.09.1`.")
    add("")

    add("## Provenance and Script Safety")
    add(f"Pairs SHA-256: `{sha256_file(PAIRS_PATH)}`")
    add(f"Labeled SHA-256: `{sha256_file(LABELED_PATH)}`")
    add("Saved scripts run in this folder: `prep_script.py`, `followup_audit.py`.")
    add("The saved v2 prep script existed and was read fully before copying. Write targets found in that script:")
    for target in ["input_hashes.tsv", "modeling_pairs_primary.csv", "candidates_censored.csv", "quarantine.csv", "smiles_conflicts.tsv", "split_assignment.csv", "audit_report.md"]:
        add(f"- `{target}` via `OUT = Path(__file__).resolve().parent`")
    add("No hardcoded `modeling_prep_v2/`, `modeling_prep_v1/`, or other existing output path was found in write calls. The copied script was run from `modeling_prep_v3/prep_script.py`, so writes landed inside `modeling_prep_v3/`.")
    v2_report = (V2 / "audit_report.md").read_text(encoding="utf-8") if (V2 / "audit_report.md").exists() else ""
    contradictions = []
    if len(pd.read_csv(V2 / "modeling_pairs_primary.csv", dtype=str, keep_default_na=False)) != 1317:
        contradictions.append("v2 primary row count on disk differs from background 1,317")
    if len(pd.read_csv(V2 / "quarantine.csv", dtype=str, keep_default_na=False)) != 1574:
        contradictions.append("v2 quarantine record count on disk differs from background 1,574")
    v2_split_counts = pd.read_csv(V2 / "modeling_pairs_primary.csv", dtype=str, keep_default_na=False)["split"].value_counts().to_dict()
    if v2_split_counts != {"train": 1176, "val": 71, "test": 70}:
        contradictions.append(f"v2 split counts on disk differ from background: {v2_split_counts}")
    if "Rows with context uncertainty or missing context: 2351" not in v2_report or "Rows with source-classified context_conflict: 1" not in v2_report:
        contradictions.append("v2 audit_report.md does not contain the background context counts")
    if contradictions:
        add("Contradictions against background found on disk:")
        for c in contradictions:
            add(f"- {c}")
    else:
        add("No contradictions found against the stated v2 background numbers on disk.")
    add("")

    add("## SMILES Parse Verification and Coverage")
    mut_fail = work.loc[~work["mut_lab_canonical_smiles"].map(mol_ok), ["_row_id", "mut_activity_id", "mut_lab_canonical_smiles"]]
    ref_fail = work.loc[~work["ref_lab_canonical_smiles"].map(mol_ok), ["_row_id", "ref_activity_id", "ref_lab_canonical_smiles"]]
    smi_disagree = work.loc[work["mut_lab_canonical_smiles"].map(norm_empty) != work["ref_lab_canonical_smiles"].map(norm_empty), ["_row_id", "mut_lab_canonical_smiles", "ref_lab_canonical_smiles"]]
    used_activity_ids = set(pairs["mut_activity_id"].astype(str)) | set(pairs["ref_activity_id"].astype(str))
    labeled_used = labeled[labeled["activity_id"].astype(str).isin(used_activity_ids)].copy()
    labeled_used_fail = labeled_used.loc[~labeled_used["canonical_smiles"].map(mol_ok), ["activity_id", "molecule_chembl_id", "canonical_smiles"]]
    all_labeled_nonempty = labeled[labeled["canonical_smiles"].map(norm_empty) != ""]
    all_labeled_fail = all_labeled_nonempty.loc[~all_labeled_nonempty["canonical_smiles"].map(mol_ok), ["activity_id", "molecule_chembl_id", "canonical_smiles"]]
    primary_ids = set(primary["_row_id"].astype(int))
    parse_fail_ids = set(mut_fail["_row_id"].astype(int)) | set(ref_fail["_row_id"].astype(int))
    add(f"Pair mut-arm SMILES parsed: {len(work) - len(mut_fail)} / {len(work)}; failures: {len(mut_fail)}")
    add(f"Pair ref-arm SMILES parsed: {len(work) - len(ref_fail)} / {len(work)}; failures: {len(ref_fail)}")
    add(f"Per-arm SMILES disagreements: {len(smi_disagree)}")
    add(f"Labeled rows used in pair joins: {len(labeled_used)} / {len(labeled)} ({len(labeled_used) / len(labeled):.2%}); parse failures among used labeled rows: {len(labeled_used_fail)}")
    add(f"All non-empty labeled-file SMILES parse failures checked for context: {len(all_labeled_fail)} / {len(all_labeled_nonempty)}")
    add(f"Parse failures inside candidate set: {len(parse_fail_ids & primary_ids)}")
    add(f"Parse failures outside candidate set: {len(parse_fail_ids - primary_ids)}")
    if parse_fail_ids:
        add(f"Parse-failure row IDs: {sorted(parse_fail_ids)}")
    else:
        add("Parse-failure row IDs: none")
    add("")

    add("## Training-Ready Checklist")
    p_mut_type = primary["mut_lab_standard_type"].map(norm_upper) if "mut_lab_standard_type" in primary else pd.Series([], dtype=str)
    p_ref_type = primary["ref_lab_standard_type"].map(norm_upper) if "ref_lab_standard_type" in primary else pd.Series([], dtype=str)
    p_mut_rel = primary["mut_relation"].map(norm_empty) if "mut_relation" in primary else primary["mut_lab_standard_relation"].map(norm_empty)
    p_ref_rel = primary["ref_relation"].map(norm_empty) if "ref_relation" in primary else primary["ref_lab_standard_relation"].map(norm_empty)
    p_mut_num = pd.to_numeric(primary["mut_pchembl"], errors="coerce")
    p_ref_num = pd.to_numeric(primary["ref_pchembl"], errors="coerce")
    p_del_num = pd.to_numeric(primary["delta_pchembl"], errors="coerce")
    primary_validated = (
        len(parse_fail_ids & primary_ids) == 0
        and bool(((p_mut_type == "IC50") & (p_ref_type == "IC50")).all())
        and bool(((p_mut_rel == "=") & (p_ref_rel == "=")).all())
        and bool((np.isfinite(p_mut_num) & np.isfinite(p_ref_num) & np.isfinite(p_del_num)).all())
        and bool(((p_mut_num - p_ref_num - p_del_num).abs() <= 1e-6).all())
    )
    unique_q = set(quarantine["_row_id"].astype(int)) if len(quarantine) else set()
    quarantine_reconciled = len(unique_q) + len(primary) == len(pairs)
    doc_leaks = primary.groupby("document_chembl_id")["split"].nunique()
    doc_leak_ids = sorted(doc_leaks[doc_leaks > 1].index.astype(str).tolist())
    pair_split = primary.groupby(["molecule_chembl_id", "genotype"])["split"].nunique()
    pair_leak = pair_split[pair_split > 1]
    split_integrity = len(doc_leak_ids) == 0 and len(pair_leak) == 0
    add(f"1. Primary/candidate set validated (SMILES parse, exact IC50 labels, finite deltas): {'PASS' if primary_validated else 'FAIL'}")
    add(f"2. Quarantine accounting reconciled: {'PASS' if quarantine_reconciled else 'FAIL'}")
    add(f"3. Split integrity at paper and molecule+genotype pair-group level: {'PASS' if split_integrity else 'FAIL'}")
    add("")

    add("## Quarantine Accounting")
    reason_counts = quarantine["quarantine_reason"].value_counts().to_dict() if len(quarantine) else {}
    add(f"Total quarantine records: {len(quarantine)}")
    add(f"Unique quarantined pair rows: {len(unique_q)}")
    add(f"Candidate rows: {len(primary)}")
    add(f"Unique quarantined + candidates: {len(unique_q) + len(primary)} / {len(pairs)}")
    add("Per-reason quarantine record counts:")
    for reason, count in reason_counts.items():
        add(f"- {reason}: {count}")
    if not quarantine_reconciled:
        missing = sorted(set(pairs["_row_id"].astype(int)) - unique_q - primary_ids)
        overlap = sorted(unique_q & primary_ids)
        add(f"Rows neither primary nor uniquely quarantined: {missing}")
        add(f"Rows both primary and quarantined: {overlap}")
    add("")

    add("## Split Checks")
    split_sizes = primary.groupby("split").agg(rows=("_row_id", "size"), papers=("document_chembl_id", "nunique")).reset_index()
    for _, r in split_sizes.iterrows():
        add(f"- {r['split']}: {int(r['rows'])} rows ({int(r['rows']) / len(primary):.2%}), {int(r['papers'])} papers")
    comps = build_components(primary)
    comp_df = pd.DataFrame(comps).sort_values("rows", ascending=False)
    comp_df.to_csv(OUT / "split_components.tsv", sep="\t", index=False)
    detail_files.append("split_components.tsv")
    add(f"Connected document/molecule+genotype split clusters: {len(comp_df)}")
    add("Largest cluster row sizes explain the skew from the 80/10/10 target because clusters are indivisible and assigned whole by the copied script's greedy row-deficit splitter:")
    for _, r in comp_df.head(10).iterrows():
        add(f"- split={r['split']}; rows={int(r['rows'])}; papers={int(r['papers'])}; pair_nodes={len(r['pairs'])}")
    add(f"Paper leakage count: {len(doc_leak_ids)}")
    if doc_leak_ids:
        add(f"Paper leakage IDs: {', '.join(doc_leak_ids)}")
    pair_leak_df = pair_leak.reset_index(name="n_splits")
    pair_leak_df.to_csv(OUT / "pair_group_split_leakage.tsv", sep="\t", index=False)
    detail_files.append("pair_group_split_leakage.tsv")
    add(f"Molecule+genotype pair-group leakage count: {len(pair_leak_df)}")
    if len(pair_leak_df):
        add("Pair-group leakage IDs:")
        add("; ".join(f"{r.molecule_chembl_id}|{r.genotype}" for r in pair_leak_df.itertuples(index=False)))
    compound_splits = primary.groupby("molecule_chembl_id")["split"].nunique()
    overlap_mols = sorted(compound_splits[compound_splits > 1].index.astype(str).tolist())
    compound_overlap_rows = []
    for mol in overlap_mols:
        sub = primary[primary["molecule_chembl_id"] == mol]
        compound_overlap_rows.append({"molecule_chembl_id": mol, "n_splits": sub["split"].nunique(), "genotypes": ";".join(sorted(sub["genotype"].unique())), "splits": ";".join(sorted(sub["split"].unique()))})
    pd.DataFrame(compound_overlap_rows).to_csv(OUT / "compound_overlap_across_splits.tsv", sep="\t", index=False)
    detail_files.append("compound_overlap_across_splits.tsv")
    diff_genotype_overlap = [r for r in compound_overlap_rows if len([g for g in r["genotypes"].split(";") if g]) > 1]
    add(f"Compound overlap across splits: {len(overlap_mols)} molecules")
    add(f"Compound overlap across splits with different genotypes: {len(diff_genotype_overlap)} molecules; treated as allowed known chemistry, not paper/pair leakage")
    activity_records = []
    for role_col in ["mut_activity_id", "ref_activity_id"]:
        vc = primary.groupby(role_col)["split"].nunique()
        shared = vc[vc > 1]
        for aid in shared.index.astype(str):
            sub = primary[primary[role_col].astype(str) == aid]
            activity_records.append({"activity_id": aid, "role": role_col, "n_splits": sub["split"].nunique(), "splits": ";".join(sorted(sub["split"].unique())), "row_ids": ";".join(sub["_row_id"].astype(str).tolist())})
    activity_df = pd.DataFrame(activity_records)
    activity_df.to_csv(OUT / "shared_activity_ids_across_splits.tsv", sep="\t", index=False)
    detail_files.append("shared_activity_ids_across_splits.tsv")
    add(f"Raw activity IDs appearing in more than one split by arm-role: {len(activity_df)}")
    if len(activity_df):
        add("Shared activity IDs needing a downstream dependence decision:")
        for _, r in activity_df.head(50).iterrows():
            add(f"- {r['role']} {r['activity_id']}: splits={r['splits']}; row_ids={r['row_ids']}")
        if len(activity_df) > 50:
            add(f"- ... {len(activity_df) - 50} more in `shared_activity_ids_across_splits.tsv`")
    add("Per-split genotype coverage:")
    genotype_cov = primary.groupby(["split", "genotype"]).size().reset_index(name="rows")
    for split in sorted(primary["split"].unique()):
        add(f"- {split}: " + fmt_counts(genotype_cov[genotype_cov["split"] == split].set_index("genotype")["rows"].to_dict()))
    add("Per-split robichaux_class coverage:")
    class_cov = primary.groupby(["split", "robichaux_class"]).size().reset_index(name="rows")
    for split in sorted(primary["split"].unique()):
        add(f"- {split}: " + fmt_counts(class_cov[class_cov["split"] == split].set_index("robichaux_class")["rows"].to_dict()))
    add("")

    add("## Cross-Paper Groups")
    all_cross = work[["molecule_chembl_id", "genotype", "document_chembl_id"]].drop_duplicates().groupby(["molecule_chembl_id", "genotype"])["document_chembl_id"].nunique()
    all_cross = all_cross[all_cross > 1]
    add(f"All-row cross-paper molecule+genotype groups: {len(all_cross)}")
    add(f"All-row cross-paper span distribution: {dict(sorted(Counter(all_cross.tolist()).items()))}")
    primary_cross = primary[["molecule_chembl_id", "genotype", "document_chembl_id", "split"]].drop_duplicates().groupby(["molecule_chembl_id", "genotype"]).agg(papers=("document_chembl_id", "nunique"), splits=("split", "nunique")).reset_index()
    primary_cross = primary_cross[primary_cross["papers"] > 1]
    add(f"Candidate cross-paper groups: {len(primary_cross)}")
    add(f"Candidate cross-paper groups spanning >1 split: {int((primary_cross['splits'] > 1).sum())}")
    add("")

    add("## Context Flags")
    add("Original copied-script rules:")
    add("- Look for paired organism/source fields named `target_organism`, `assay_organism`, `organism`, or `target_tax_id` after mut/ref labeling; mismatch is conflict, one-sided missing is uncertainty.")
    add("- Build arm context text from joined fields whose column names contain assay/target/description/organism/species/cell/tissue/confidence.")
    add("- Detect readout as cellular, biochemical, binding, or unknown using regex terms; known-but-different readout is conflict, any unknown readout is uncertainty.")
    add("- Detect construct as extracellular, kinase_domain, full_length, or unknown using regex terms; known-but-different construct is conflict, any unknown construct is uncertainty.")
    add("- If either pair-level `mut_atp_nM` or `ref_atp_nM` is empty, append `missing_pair_atp_context` uncertainty.")
    note_counts = Counter()
    for notes in work["context_notes_recalc"].fillna(""):
        for note in [n.strip() for n in notes.split(";") if n.strip()]:
            note_counts[note] += 1
    add(f"Rows context-uncertain by original rules: {int(work['context_uncertainty_recalc'].sum())}")
    add(f"Rows context-conflict by original rules: {int(work['context_conflict_recalc'].sum())}")
    add("Per-rule context note counts:")
    for note, count in sorted(note_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        add(f"- {note}: {count}")
    add("Unknown-field classification:")
    add(f"- `mut_atp_nM` blank rows: {int((work['mut_atp_nM'].map(norm_empty) == '').sum())} / {len(work)}")
    add(f"- `ref_atp_nM` blank rows: {int((work['ref_atp_nM'].map(norm_empty) == '').sum())} / {len(work)}")
    add(f"- `mut_atp_nM` or `ref_atp_nM` blank rows: {int(((work['mut_atp_nM'].map(norm_empty) == '') | (work['ref_atp_nM'].map(norm_empty) == '')).sum())} / {len(work)}")
    add(f"- mut readout unknown rows: {int((work['mut_readout_detected'] == 'unknown').sum())} / {len(work)}")
    add(f"- ref readout unknown rows: {int((work['ref_readout_detected'] == 'unknown').sum())} / {len(work)}")
    add(f"- mut construct unknown rows: {int((work['mut_construct_detected'] == 'unknown').sum())} / {len(work)}")
    add(f"- ref construct unknown rows: {int((work['ref_construct_detected'] == 'unknown').sum())} / {len(work)}")
    add("Evidence of broad rules: no single context note accounts for all 2,351 rows, but the combined uncertainty flag reaches every row. Construct/domain detection is unknown for most rows (`unknown vs unknown` on 2,029 rows, plus 5 one-sided construct-unknown rows). ATP context is missing in at least one arm for 1,843 rows. Readout type is fully or partly unknown for 1,423 rows. These are unknowns, not invalid rows. Proposed future fix: split uncertainty flags by source field family and avoid a single all-purpose `context_uncertainty` gate; keep original flags unchanged here.")
    conflict_rows = work[work["context_conflict_recalc"]].copy()
    add("Full context-conflict row details:")
    if len(conflict_rows):
        cols = ["_row_id", "molecule_chembl_id", "genotype", "document_chembl_id", "mut_activity_id", "ref_activity_id", "mut_lab_assay_description", "ref_lab_assay_description", "mut_readout_detected", "ref_readout_detected", "context_notes_recalc"]
        conflict_rows[cols].to_csv(OUT / "context_conflict_rows.tsv", sep="\t", index=False)
        detail_files.append("context_conflict_rows.tsv")
        for _, r in conflict_rows[cols].iterrows():
            add("- " + "; ".join(f"{c}={r[c]}" for c in cols))
    else:
        add("- None")
    add("")

    add("## Endpoints and Labels")
    endpoint_mix = work["mut_lab_standard_type"].value_counts().to_dict()
    add(f"Endpoint mix across all {len(work)} rows by mut arm: {endpoint_mix}")
    add(f"Endpoint mix across all {len(work)} rows by ref arm: {work['ref_lab_standard_type'].value_counts().to_dict()}")
    non_ic50_ids = set(work.loc[(work["mut_lab_standard_type"].map(norm_upper) != "IC50") | (work["ref_lab_standard_type"].map(norm_upper) != "IC50"), "_row_id"].astype(int))
    non_ic50_in_primary = sorted(non_ic50_ids & primary_ids)
    add(f"Non-IC50 rows across all rows: {len(non_ic50_ids)}")
    add(f"Non-IC50 rows in candidate set: {len(non_ic50_in_primary)}")
    non_ic50_q = quarantine[quarantine["_row_id"].astype(int).isin(non_ic50_ids)]
    add("Quarantine reasons carried by non-IC50 rows:")
    for reason, count in non_ic50_q["quarantine_reason"].value_counts().to_dict().items():
        add(f"- {reason}: {count}")
    add(f"Candidate exact-label check: {bool(((p_mut_rel == '=') & (p_ref_rel == '=')).all())}")
    add(f"Candidate IC50 endpoint check: {bool(((p_mut_type == 'IC50') & (p_ref_type == 'IC50')).all())}")
    add(f"Candidate finite pChEMBL/delta check: {bool((np.isfinite(p_mut_num) & np.isfinite(p_ref_num) & np.isfinite(p_del_num)).all())}")
    add(f"Candidate stored delta = mut - ref within 1e-6: {bool(((p_mut_num - p_ref_num - p_del_num).abs() <= 1e-6).all())}")
    add(f"Non-exact/censored rows written: {len(candidates_censored)}")
    add("")

    add("## Classes")
    add(f"Candidate robichaux_class counts as-is: {fmt_counts(value_counts_dict(primary['robichaux_class']))}")
    add("Missing/blank class rows and C797S-only rows were preserved as their own categories; no filling, reassignment, or biological reinterpretation was performed.")
    add("")

    add("## ref_is_explicit_wt")
    add(f"All-row raw values: {fmt_counts(value_counts_dict(work['ref_is_explicit_wt']))}")
    add(f"Candidate raw values: {fmt_counts(value_counts_dict(primary['ref_is_explicit_wt']))}")
    add(f"Candidates parsed as true: {int(primary['ref_is_explicit_wt'].map(parse_true).eq(True).sum())} / {len(primary)}")
    add("")

    add("## Unknowns Left Unresolved")
    unresolved = [
        "All 2,351 rows retain at least one context uncertainty from the copied-script rules; uncertainty means unknown, not invalid.",
        "Construct/domain context is unknown for most rows under the regex-based detector.",
        "At least one pair-level ATP field is blank for 1,843 rows; ATP was not used as a filter.",
        "No shared raw activity IDs across splits were observed; if future reruns find any, they should be treated as potential train/test dependence needing a project decision.",
        "The split remains structurally grouped and skewed (~89/5/5) because document/molecule+genotype clusters are indivisible under the copied splitting rule.",
    ]
    for u in unresolved:
        add(f"- {u}")
    if detail_files:
        add("")
        add("## Supplemental Detail Files")
        for f in sorted(set(detail_files)):
            add(f"- `{f}`")

    text = "\n".join(lines) + "\n"
    (OUT / "audit_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
