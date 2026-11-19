#!/usr/bin/env python3
"""Audit and prepare EGFR WT/mutant pairs for graph-model training.

This script is intentionally non-destructive. It writes only into its own output
directory and never modifies input files or prior prep outputs.
"""

from __future__ import annotations

import gzip
import hashlib
import math
import re
import shutil
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
PAIRS_PATH = ROOT / "Data/00-egfr_capstone_data_package_v2/egfr_chembl37_wt_mutant_pairs_v3c.csv"
LABELED_PATH = ROOT / "Data/00-egfr_capstone_data_package_v2/egfr_chembl37_labeled.csv.gz"

EXPECTED_PAIRS_COLUMNS = [
    "molecule_chembl_id",
    "molecule_pref_name",
    "document_chembl_id",
    "document_year",
    "standard_type",
    "genotype",
    "robichaux_class",
    "class_source",
    "mut_pchembl",
    "ref_pchembl",
    "delta_pchembl",
    "ref_is_explicit_wt",
    "mut_assay",
    "ref_assay",
    "mut_atp_nM",
    "ref_atp_nM",
    "mut_activity_id",
    "ref_activity_id",
    "covalent_warhead",
    "covalent_name_flag",
    "doc_verified_atp_nM",
    "doc_atp_source",
    "doc_atp_uniformity",
    "atp_arm_scope",
    "endpoint_origin",
    "atp_annotated_screen_status",
    "screen_status_note",
]

BASE_OUTPUTS = [
    "modeling_pairs_primary.csv",
    "candidates_censored.csv",
    "quarantine.csv",
    "smiles_conflicts.tsv",
    "split_assignment.csv",
]


report: list[str] = []
stop_conditions: list[str] = []
assumptions: list[str] = []
unknowns: list[str] = []
training_ready = True
rdkit_available = False


def add(line: str = "") -> None:
    report.append(line)


def stop(reason: str) -> None:
    stop_conditions.append(reason)
    add(f"STOP: {reason}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    opener = open
    with opener(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_hashes() -> None:
    rows = []
    for p in [PAIRS_PATH, LABELED_PATH]:
        rows.append({"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p)})
    pd.DataFrame(rows).to_csv(OUT / "input_hashes.tsv", sep="\t", index=False)


def write_empty_outputs() -> None:
    for name in BASE_OUTPUTS:
        path = OUT / name
        if name.endswith(".tsv"):
            pd.DataFrame().to_csv(path, sep="\t", index=False)
        else:
            pd.DataFrame().to_csv(path, index=False)


def finalize() -> None:
    global training_ready
    if stop_conditions:
        training_ready = False
    if not rdkit_available:
        training_ready = False

    headline = "# Audit Report"
    if stop_conditions:
        headline = f"# STOP CONDITIONS HIT: {len(stop_conditions)}"
    full = [headline, ""]
    full.append(f"Training-ready verified primary set: {'YES' if training_ready else 'NO'}")
    full.append(f"RDKit available: {'YES' if rdkit_available else 'NO'}")
    full.append("")
    if stop_conditions:
        full.append("## STOP Conditions")
        full.extend([f"- {s}" for s in stop_conditions])
        full.append("")
    full.extend(report)
    full.append("")
    full.append("## Unknowns Left Unresolved")
    if unknowns:
        full.extend([f"- {u}" for u in sorted(set(unknowns))])
    else:
        full.append("- None")
    full.append("")
    full.append("## Assumptions Made")
    if assumptions:
        full.extend([f"- {a}" for a in sorted(set(assumptions))])
    else:
        full.append("- None")
    full.append("")
    text = "\n".join(full)
    (OUT / "audit_report.md").write_text(text, encoding="utf-8")
    print(text)


def norm_empty(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s.lower() in {"nan", "none", "null", "na", "n/a"}:
        return ""
    return s


def norm_upper(x) -> str:
    return norm_empty(x).upper()


def parse_bool_true(x):
    s = norm_empty(x).lower()
    if s in {"true", "t", "yes", "y", "1"}:
        return True
    if s in {"false", "f", "no", "n", "0"}:
        return False
    return pd.NA


def compact_value_counts(s: pd.Series) -> str:
    vc = s.fillna("<MISSING>").astype(str).value_counts(dropna=False)
    return "; ".join([f"{idx}: {cnt}" for idx, cnt in vc.items()])


def add_quarantine(qrows: list[dict], df: pd.DataFrame, row_ids, reason: str, details: dict | None = None) -> None:
    details = details or {}
    if isinstance(row_ids, (set, list, tuple, pd.Series, np.ndarray)):
        ids = list(row_ids)
    else:
        ids = [row_ids]
    base_cols = [
        "_row_id",
        "molecule_chembl_id",
        "genotype",
        "document_chembl_id",
        "mut_activity_id",
        "ref_activity_id",
        "mut_pchembl",
        "ref_pchembl",
        "delta_pchembl",
    ]
    for rid in ids:
        sub = df[df["_row_id"] == rid]
        if sub.empty:
            row = {"_row_id": rid, "quarantine_reason": reason}
        else:
            rec = sub.iloc[0]
            row = {c: rec.get(c, pd.NA) for c in base_cols if c in df.columns}
            row["quarantine_reason"] = reason
        row.update(details)
        qrows.append(row)


def first_existing(cols: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def joined_col(df: pd.DataFrame, prefix: str, base: str) -> str | None:
    c = f"{prefix}{base}"
    return c if c in df.columns else None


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


def context_flags(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = list(df.columns)
    organism_bases = ["target_organism", "assay_organism", "organism", "target_tax_id"]
    for _, row in df.iterrows():
        conflict = False
        uncertain = False
        notes = []

        for base in organism_bases:
            mc = joined_col(df, "mut_lab_", base)
            rc = joined_col(df, "ref_lab_", base)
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
            "_row_id": row["_row_id"],
            "context_conflict": bool(conflict),
            "context_uncertainty": bool(uncertain),
            "context_notes": "; ".join(notes),
        })
    return pd.DataFrame(rows)


def units_compatible(mut_unit, ref_unit) -> tuple[bool, str]:
    mu, ru = norm_upper(mut_unit), norm_upper(ref_unit)
    if not mu or not ru:
        return False, "missing_unit_context"
    synonyms = {
        "NM": "NM",
        "NANOMOLAR": "NM",
        "NANOMOLE/L": "NM",
        "UM": "UM",
        "µM": "UM",
        "ΜM": "UM",
        "MICROMOLAR": "UM",
        "M": "M",
    }
    return synonyms.get(mu, mu) == synonyms.get(ru, ru), "compatible" if synonyms.get(mu, mu) == synonyms.get(ru, ru) else "unit_mismatch"


def choose_splits(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, str]:
    docs = sorted(primary["document_chembl_id"].dropna().astype(str).unique())
    pairs = primary[["molecule_chembl_id", "genotype", "document_chembl_id"]].dropna().astype(str).drop_duplicates()
    cluster_nodes = {f"P|{m}|{g}" for m, g in pairs[["molecule_chembl_id", "genotype"]].drop_duplicates().itertuples(index=False, name=None)}
    doc_nodes = {f"D|{d}" for d in docs}
    graph = defaultdict(set)
    for m, g, d in pairs.itertuples(index=False, name=None):
        pnode, dnode = f"P|{m}|{g}", f"D|{d}"
        graph[pnode].add(dnode)
        graph[dnode].add(pnode)

    seen = set()
    clusters = []
    for node in sorted(doc_nodes | cluster_nodes):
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
        cdocs = sorted([n[2:] for n in component if n.startswith("D|")])
        if cdocs:
            nrows = int(primary["document_chembl_id"].astype(str).isin(cdocs).sum())
            clusters.append({"docs": cdocs, "n_rows": nrows, "n_papers": len(cdocs)})

    n_docs = len(docs)
    n_clusters = len(clusters)
    if n_docs < 3 or n_clusters < 3:
        reason = f"paper/cluster structure insufficient for meaningful holdout: papers={n_docs}, clusters={n_clusters}"
        return pd.DataFrame({"document_chembl_id": docs, "split": ""}), pd.Series([""] * len(primary), index=primary.index), reason

    rng = np.random.default_rng(42)
    order = list(range(len(clusters)))
    rng.shuffle(order)
    total = len(primary)
    targets = {"train": 0.8 * total, "val": 0.1 * total, "test": 0.1 * total}
    split_rows = {"train": 0, "val": 0, "test": 0}
    assignments = {}
    for i in sorted(order, key=lambda idx: clusters[idx]["n_rows"], reverse=True):
        deficits = {k: targets[k] - split_rows[k] for k in split_rows}
        split = max(deficits, key=deficits.get)
        for d in clusters[i]["docs"]:
            assignments[d] = split
        split_rows[split] += clusters[i]["n_rows"]

    split_series = primary["document_chembl_id"].astype(str).map(assignments).fillna("")
    split_df = pd.DataFrame({"document_chembl_id": docs})
    split_df["split"] = split_df["document_chembl_id"].map(assignments).fillna("")
    return split_df, split_series, ""


def main() -> None:
    global rdkit_available, training_ready

    # Preserve the exact script as run even if invoked from a copied location.
    write_hashes()

    add("## STEP 0 - Schema Check")
    pairs = pd.read_csv(PAIRS_PATH, dtype=str, keep_default_na=False)
    labeled = pd.read_csv(LABELED_PATH, dtype=str, keep_default_na=False)
    add(f"Pairs file: {PAIRS_PATH.relative_to(ROOT)}")
    add(f"Pairs rows: {len(pairs)}")
    add(f"Pairs columns ({len(pairs.columns)}): {', '.join(pairs.columns)}")
    add(f"Labeled file: {LABELED_PATH.relative_to(ROOT)}")
    add(f"Labeled rows: {len(labeled)}")
    add(f"Labeled columns ({len(labeled.columns)}): {', '.join(labeled.columns)}")

    if list(pairs.columns) != EXPECTED_PAIRS_COLUMNS:
        missing = [c for c in EXPECTED_PAIRS_COLUMNS if c not in pairs.columns]
        extra = [c for c in pairs.columns if c not in EXPECTED_PAIRS_COLUMNS]
        order_diff = list(pairs.columns) != EXPECTED_PAIRS_COLUMNS and not missing and not extra
        stop(f"Pairs schema differs from expected. Missing={missing}; extra={extra}; order_diff={order_diff}")
        write_empty_outputs()
        finalize()
        return
    if "activity_id" not in labeled.columns:
        stop("Labeled schema lacks required activity_id column")
        write_empty_outputs()
        finalize()
        return

    try:
        from rdkit import Chem  # type: ignore
        rdkit_available = True
    except Exception as exc:  # pragma: no cover - environment-dependent
        Chem = None  # type: ignore
        rdkit_available = False
        training_ready = False
        add(f"RDKit import failed: {type(exc).__name__}: {exc}")
        add("RDKit is needed to verify SMILES parsing. SMILES parse checks were skipped and outputs are NOT training-ready.")

    pairs = pairs.copy()
    pairs.insert(0, "_row_id", np.arange(len(pairs), dtype=int))
    qrows: list[dict] = []
    excluded: set[int] = set()

    add("")
    add("## STEP 1 - Per-Arm Activity Metadata")
    dup_activity_ids = set(labeled.loc[labeled.duplicated("activity_id", keep=False), "activity_id"].astype(str))
    add(f"Labeled activity_id values appearing more than once: {len(dup_activity_ids)}")
    if dup_activity_ids:
        affected = pairs.loc[pairs["mut_activity_id"].isin(dup_activity_ids) | pairs["ref_activity_id"].isin(dup_activity_ids), "_row_id"].tolist()
        add(f"Pair rows affected by duplicate activity_id values: {len(affected)}")
        add_quarantine(qrows, pairs, affected, "duplicate_activity_id_in_labeled", {"conflict_activity_ids": ";".join(sorted(dup_activity_ids)[:50])})
        excluded.update(affected)

    labeled_unique = labeled[~labeled["activity_id"].isin(dup_activity_ids)].copy()
    prefixed_mut = labeled_unique.add_prefix("mut_lab_").rename(columns={"mut_lab_activity_id": "mut_activity_id"})
    prefixed_ref = labeled_unique.add_prefix("ref_lab_").rename(columns={"ref_lab_activity_id": "ref_activity_id"})
    work = pairs.merge(prefixed_mut, on="mut_activity_id", how="left", validate="m:1")
    work = work.merge(prefixed_ref, on="ref_activity_id", how="left", validate="m:1")

    for arm, aid_col in [("mut", "mut_activity_id"), ("ref", "ref_activity_id")]:
        lab_mol = f"{arm}_lab_molecule_chembl_id"
        lab_assay = f"{arm}_lab_assay_chembl_id"
        pair_assay = f"{arm}_assay"
        failed = work.loc[(~work[aid_col].isin(dup_activity_ids)) & (work[aid_col].astype(str).str.len() > 0) & (work[lab_mol].fillna("").astype(str).str.len() == 0), "_row_id"].tolist() if lab_mol in work.columns else work["_row_id"].tolist()
        add(f"{arm} arms failing to match activity_id: {len(failed)}")
        add_quarantine(qrows, work, failed, f"{arm}_activity_id_not_found_in_labeled")
        excluded.update(failed)

        if lab_mol in work.columns:
            mm = work.loc[(work[lab_mol].fillna("").astype(str).str.len() > 0) & (work[lab_mol] != work["molecule_chembl_id"]), "_row_id"].tolist()
            add(f"{arm} molecule_chembl_id content mismatches: {len(mm)}")
            for rid in mm:
                rec = work.loc[work["_row_id"] == rid].iloc[0]
                add_quarantine(qrows, work, rid, f"{arm}_molecule_id_mismatch", {f"{arm}_pair_molecule_chembl_id": rec["molecule_chembl_id"], f"{arm}_lab_molecule_chembl_id": rec[lab_mol]})
            excluded.update(mm)
        if lab_assay in work.columns:
            am = work.loc[(work[lab_assay].fillna("").astype(str).str.len() > 0) & (work[pair_assay].fillna("").astype(str).str.len() > 0) & (work[lab_assay] != work[pair_assay]), "_row_id"].tolist()
            add(f"{arm} assay_chembl_id content mismatches: {len(am)}")
            for rid in am:
                rec = work.loc[work["_row_id"] == rid].iloc[0]
                add_quarantine(qrows, work, rid, f"{arm}_assay_id_mismatch", {f"{arm}_pair_assay": rec[pair_assay], f"{arm}_lab_assay_chembl_id": rec[lab_assay]})
            excluded.update(am)

    add("")
    add("## STEP 2 - Arm Consistency")
    mut_st, ref_st = "mut_lab_standard_type", "ref_lab_standard_type"
    if mut_st not in work.columns or ref_st not in work.columns:
        stop("Joined labeled metadata does not contain per-arm standard_type columns")
        write_empty_outputs()
        finalize()
        return
    add(f"mut arm standard_type counts: {compact_value_counts(work[mut_st])}")
    add(f"ref arm standard_type counts: {compact_value_counts(work[ref_st])}")
    mut_has_ic50 = (work[mut_st].map(norm_upper) == "IC50").any()
    ref_has_ic50 = (work[ref_st].map(norm_upper) == "IC50").any()
    if not mut_has_ic50 or not ref_has_ic50:
        stop(f"No clear IC50 value in per-arm standard_type. mut_has_ic50={mut_has_ic50}; ref_has_ic50={ref_has_ic50}")
        write_empty_outputs()
        finalize()
        return
    endpoint_fail = work.loc[(work[mut_st].map(norm_upper) != "IC50") | (work[ref_st].map(norm_upper) != "IC50"), "_row_id"].tolist()
    add(f"Rows failing per-arm IC50 endpoint check: {len(endpoint_fail)}")
    add_quarantine(qrows, work, endpoint_fail, "per_arm_endpoint_not_ic50")
    excluded.update(endpoint_fail)

    mut_units, ref_units = "mut_lab_standard_units", "ref_lab_standard_units"
    unit_combo = work[[mut_units, ref_units]].fillna("<MISSING>").astype(str).value_counts(dropna=False).reset_index(name="count") if mut_units in work.columns and ref_units in work.columns else pd.DataFrame()
    add("Unit combinations found:")
    if len(unit_combo):
        for _, r in unit_combo.iterrows():
            add(f"- {r[mut_units]} / {r[ref_units]}: {r['count']}")
    else:
        add("- No per-arm standard_units columns found")

    unit_fail = []
    for _, r in work.iterrows():
        ok, reason = units_compatible(r.get(mut_units, ""), r.get(ref_units, ""))
        if not ok:
            unit_fail.append((int(r["_row_id"]), reason, r.get(mut_units, ""), r.get(ref_units, "")))
    add(f"Rows failing unit compatibility: {len(unit_fail)}")
    for rid, reason, mu, ru in unit_fail:
        add_quarantine(qrows, work, rid, reason, {"mut_lab_standard_units": mu, "ref_lab_standard_units": ru})
    excluded.update([rid for rid, _, _, _ in unit_fail])

    cflags = context_flags(work)
    work = work.merge(cflags, on="_row_id", how="left", validate="1:1")
    context_conflict_ids = work.loc[work["context_conflict"].fillna(False), "_row_id"].tolist()
    context_uncertain_count = int(work["context_uncertainty"].fillna(False).sum())
    add(f"Rows with source-classified context_conflict: {len(context_conflict_ids)}")
    add(f"Rows with context uncertainty or missing context: {context_uncertain_count}")
    if context_uncertain_count:
        unknowns.append(f"{context_uncertain_count} rows have missing or uncertain context recorded in context_uncertainty/context_notes")
    for rid in context_conflict_ids:
        note = work.loc[work["_row_id"] == rid, "context_notes"].iloc[0]
        add_quarantine(qrows, work, rid, "context_conflict", {"context_notes": note})
    excluded.update(context_conflict_ids)
    assumptions.append("Context conflicts are excluded only for explicit source-classified species/organism, target construct/domain, or readout-type incompatibility; missing or unclear context is flagged as uncertainty, not auto-excluded.")

    add("")
    add("## STEP 3 - Verify Target")
    for c in ["mut_pchembl", "ref_pchembl", "delta_pchembl"]:
        work[f"{c}_num"] = pd.to_numeric(work[c], errors="coerce")
    finite_mask = np.isfinite(work["mut_pchembl_num"]) & np.isfinite(work["ref_pchembl_num"]) & np.isfinite(work["delta_pchembl_num"])
    numeric_fail = work.loc[~finite_mask, "_row_id"].tolist()
    add(f"Rows with non-numeric or non-finite pChEMBL/delta values: {len(numeric_fail)}")
    add_quarantine(qrows, work, numeric_fail, "non_numeric_or_non_finite_target")
    excluded.update(numeric_fail)

    work["delta_recomputed"] = work["mut_pchembl_num"] - work["ref_pchembl_num"]
    work["delta_diff"] = work["delta_recomputed"] - work["delta_pchembl_num"]
    mismatch_mask = finite_mask & (work["delta_diff"].abs() > 1e-6)
    delta_mismatch = work.loc[mismatch_mask, "_row_id"].tolist()
    add(f"Rows with delta mismatch beyond 1e-6: {len(delta_mismatch)}")
    for rid in delta_mismatch:
        rec = work.loc[work["_row_id"] == rid].iloc[0]
        add_quarantine(qrows, work, rid, "delta_mismatch", {"stored_delta_pchembl": rec["delta_pchembl"], "recomputed_delta": rec["delta_recomputed"], "delta_diff": rec["delta_diff"]})
    excluded.update(delta_mismatch)
    if delta_mismatch:
        diffs = work.loc[mismatch_mask, "delta_diff"].round(8)
        same_offset = diffs.nunique(dropna=True) == 1 and len(diffs) > 1
        flipped = np.allclose(work.loc[mismatch_mask, "delta_pchembl_num"], -work.loc[mismatch_mask, "delta_recomputed"], atol=1e-6, rtol=0)
        if same_offset or flipped:
            stop(f"Systematic delta mismatch suspected. same_offset={same_offset}; flipped_sign={flipped}; mismatches={len(delta_mismatch)}")
            pd.DataFrame(qrows).to_csv(OUT / "quarantine.csv", index=False)
            write_empty_outputs()
            finalize()
            return

    add("")
    add("## STEP 4 - Label Exactness")
    mut_rel, ref_rel = "mut_lab_standard_relation", "ref_lab_standard_relation"
    work["mut_relation"] = work[mut_rel] if mut_rel in work.columns else ""
    work["ref_relation"] = work[ref_rel] if ref_rel in work.columns else ""
    exact_mask = (work["mut_relation"].map(norm_empty) == "=") & (work["ref_relation"].map(norm_empty) == "=")
    candidates_censored = work.loc[~exact_mask].copy()
    add(f"Exact-label rows (= on both arms): {int(exact_mask.sum())}")
    add(f"Non-exact/censored candidate rows: {len(candidates_censored)}")
    add("Relation combinations:")
    rel_combo = work[["mut_relation", "ref_relation"]].fillna("<MISSING>").astype(str).value_counts(dropna=False).reset_index(name="count")
    for _, r in rel_combo.iterrows():
        add(f"- {r['mut_relation']} / {r['ref_relation']}: {r['count']}")

    add("")
    add("## STEP 5 - SMILES")
    mut_smi, ref_smi = "mut_lab_canonical_smiles", "ref_lab_canonical_smiles"
    if mut_smi not in work.columns or ref_smi not in work.columns:
        stop("Joined labeled metadata does not contain canonical_smiles for both arms")
        write_empty_outputs()
        finalize()
        return
    smi_disagree = work.loc[work[mut_smi].map(norm_empty) != work[ref_smi].map(norm_empty), "_row_id"].tolist()
    add(f"Rows where mut/ref joined canonical_smiles disagree: {len(smi_disagree)}")
    for rid in smi_disagree:
        rec = work.loc[work["_row_id"] == rid].iloc[0]
        add_quarantine(qrows, work, rid, "arm_smiles_disagreement", {"mut_lab_canonical_smiles": rec[mut_smi], "ref_lab_canonical_smiles": rec[ref_smi]})
    excluded.update(smi_disagree)

    lab_smi = labeled[["molecule_chembl_id", "canonical_smiles"]].copy() if {"molecule_chembl_id", "canonical_smiles"}.issubset(labeled.columns) else pd.DataFrame(columns=["molecule_chembl_id", "canonical_smiles"])
    lab_smi["canonical_smiles_norm"] = lab_smi["canonical_smiles"].map(norm_empty)
    conflicts = lab_smi[lab_smi["canonical_smiles_norm"] != ""].drop_duplicates().groupby("molecule_chembl_id")["canonical_smiles_norm"].nunique()
    conflict_mols = sorted(conflicts[conflicts > 1].index.astype(str).tolist())
    add(f"Molecules with >1 distinct non-empty canonical_smiles in labeled file: {len(conflict_mols)}")
    smi_conflict_rows = []
    if conflict_mols:
        for mol in conflict_mols:
            vals = sorted(lab_smi.loc[lab_smi["molecule_chembl_id"] == mol, "canonical_smiles_norm"].dropna().unique().tolist())
            smi_conflict_rows.append({"molecule_chembl_id": mol, "n_smiles": len(vals), "canonical_smiles_values": "\t".join(vals)})
        affected = work.loc[work["molecule_chembl_id"].isin(conflict_mols), "_row_id"].tolist()
        add(f"Pair rows affected by molecule-level SMILES conflicts: {len(affected)}")
        add_quarantine(qrows, work, affected, "molecule_smiles_conflict_in_labeled")
        excluded.update(affected)
    pd.DataFrame(smi_conflict_rows).to_csv(OUT / "smiles_conflicts.tsv", sep="\t", index=False)

    work["canonical_smiles"] = work[mut_smi].map(norm_empty)
    empty_smi = work.loc[work["canonical_smiles"] == "", "_row_id"].tolist()
    add(f"Rows with empty canonical_smiles after join: {len(empty_smi)}")
    add_quarantine(qrows, work, empty_smi, "empty_canonical_smiles")
    excluded.update(empty_smi)

    parse_fail = []
    if rdkit_available:
        for _, r in work.loc[work["canonical_smiles"] != ""].iterrows():
            mol = Chem.MolFromSmiles(r["canonical_smiles"])  # type: ignore[name-defined]
            if mol is None or mol.GetNumAtoms() == 0:
                parse_fail.append(int(r["_row_id"]))
        add(f"Rows with RDKit SMILES parse failures: {len(parse_fail)}")
        add_quarantine(qrows, work, parse_fail, "rdkit_smiles_parse_failure")
        excluded.update(parse_fail)
    else:
        add("RDKit unavailable: applied non-empty SMILES check only; parse verification skipped.")

    add("")
    add("## STEP 6 - Duplicates")
    semantic_cols = ["mut_activity_id", "ref_activity_id", "molecule_chembl_id", "genotype", "document_chembl_id", "mut_pchembl", "ref_pchembl", "delta_pchembl"]
    id_cols = ["mut_activity_id", "ref_activity_id"]
    conflict_ids = []
    dropped_identical = []
    work["semantic_dup_keep"] = True
    work["semantic_dup_status"] = "unique"
    for _, g in work.groupby(id_cols, dropna=False, sort=False):
        if len(g) <= 1:
            continue
        distinct_sem = g[semantic_cols].astype(str).drop_duplicates()
        if len(distinct_sem) == 1:
            keep_idx = g.index[0]
            drop_ids = g.iloc[1:]["_row_id"].astype(int).tolist()
            work.loc[g.index, "semantic_dup_status"] = "identical_semantic_duplicate"
            work.loc[g.index.difference([keep_idx]), "semantic_dup_keep"] = False
            dropped_identical.extend(drop_ids)
        else:
            ids = g["_row_id"].astype(int).tolist()
            conflict_ids.extend(ids)
            work.loc[g.index, "semantic_dup_status"] = "same_activity_ids_differing_values_or_metadata"
    add(f"Semantically identical duplicate rows dropped from primary eligibility: {len(dropped_identical)}")
    add(f"Rows with identical activity IDs but differing values/metadata: {len(conflict_ids)}")
    add_quarantine(qrows, work, conflict_ids, "same_activity_ids_differing_values_or_metadata")
    excluded.update(conflict_ids)
    add_quarantine(qrows, work, dropped_identical, "semantically_identical_duplicate_dropped")
    excluded.update(dropped_identical)

    suspected_key = ["molecule_chembl_id", "genotype", "document_chembl_id"]
    group_sizes = work.groupby(suspected_key, dropna=False).size().rename("dup_group_size").reset_index()
    group_sizes["dup_group"] = [f"dup_group_{i+1}" if n > 1 else "" for i, n in enumerate(group_sizes["dup_group_size"])]
    work = work.merge(group_sizes[suspected_key + ["dup_group", "dup_group_size"]], on=suspected_key, how="left", validate="m:1")
    add(f"Suspected duplicate groups on molecule/genotype/document with >1 row (kept and flagged): {int((group_sizes['dup_group_size'] > 1).sum())}")

    cross = work[["molecule_chembl_id", "genotype", "document_chembl_id"]].dropna().astype(str).drop_duplicates().groupby(["molecule_chembl_id", "genotype"])["document_chembl_id"].nunique()
    cross = cross[cross > 1]
    add(f"Cross-paper molecule+genotype pairs: {len(cross)}")
    if len(cross):
        add(f"Cross-paper span distribution: {dict(sorted(Counter(cross.tolist()).items()))}")

    add("")
    add("## STEP 7 - Primary Set and Split")
    add(f"ref_is_explicit_wt raw value counts: {compact_value_counts(work['ref_is_explicit_wt'])}")
    work["ref_is_explicit_wt_parsed"] = work["ref_is_explicit_wt"].map(parse_bool_true)
    unknown_bool = work.loc[work["ref_is_explicit_wt_parsed"].isna(), "_row_id"].tolist()
    if unknown_bool:
        unknowns.append(f"{len(unknown_bool)} rows have unparseable ref_is_explicit_wt values")

    primary_fail_reasons = defaultdict(list)
    for _, r in work.iterrows():
        rid = int(r["_row_id"])
        if rid in excluded:
            primary_fail_reasons[rid].append("failed_prior_audit_step")
        if r["ref_is_explicit_wt_parsed"] is not True:
            primary_fail_reasons[rid].append("ref_is_explicit_wt_not_true")
        if not exact_mask.loc[r.name]:
            primary_fail_reasons[rid].append("non_exact_label")
        if norm_empty(r.get("canonical_smiles")) == "":
            primary_fail_reasons[rid].append("missing_valid_canonical_smiles")
        if not (math.isfinite(r.get("mut_pchembl_num", np.nan)) and math.isfinite(r.get("ref_pchembl_num", np.nan)) and math.isfinite(r.get("delta_pchembl_num", np.nan))):
            primary_fail_reasons[rid].append("missing_or_nonfinite_target")
        for req in ["molecule_chembl_id", "genotype", "document_chembl_id"]:
            if norm_empty(r.get(req)) == "":
                primary_fail_reasons[rid].append(f"missing_{req}")
        if not bool(r.get("semantic_dup_keep", True)):
            primary_fail_reasons[rid].append("semantically_identical_duplicate_not_kept")

    for rid, reasons in primary_fail_reasons.items():
        if reasons and not any(q.get("_row_id") == rid and q.get("quarantine_reason") == "primary_set_requirement_failed" for q in qrows):
            add_quarantine(qrows, work, rid, "primary_set_requirement_failed", {"primary_fail_reasons": ";".join(sorted(set(reasons)))})

    eligible_ids = [int(r["_row_id"]) for _, r in work.iterrows() if not primary_fail_reasons.get(int(r["_row_id"]))]
    primary = work.loc[work["_row_id"].isin(eligible_ids)].copy()
    split_df, split_series, split_reason = choose_splits(primary) if len(primary) else (pd.DataFrame(columns=["document_chembl_id", "split"]), pd.Series(dtype=str), "no primary rows")
    if len(primary):
        primary["split"] = split_series.values
    else:
        primary["split"] = ""
    if split_reason:
        add(f"Split not forced: {split_reason}")
        unknowns.append(split_reason)

    add(f"Primary rows: {len(primary)}")
    add(f"Primary unique compounds: {primary['molecule_chembl_id'].nunique() if len(primary) else 0}")
    add(f"Primary unique genotypes: {primary['genotype'].nunique() if len(primary) else 0}")
    add(f"Primary unique documents: {primary['document_chembl_id'].nunique() if len(primary) else 0}")
    add(f"Primary robichaux_class distribution: {compact_value_counts(primary['robichaux_class']) if len(primary) else 'none'}")
    if len(primary):
        split_counts = primary.groupby("split", dropna=False).agg(rows=("_row_id", "size"), papers=("document_chembl_id", "nunique")).reset_index()
        add("Actual split sizes:")
        for _, r in split_counts.iterrows():
            add(f"- {r['split'] or '<EMPTY>'}: {int(r['rows'])} rows, {int(r['papers'])} papers")
    pd.DataFrame(split_df).to_csv(OUT / "split_assignment.csv", index=False)

    if not rdkit_available:
        add("Primary file is an unverified candidate set because RDKit was missing; do not treat as verified training-ready output.")

    # Output tables.
    censored_cols = [c for c in work.columns if not c.endswith("_num")]
    candidates_censored[[c for c in censored_cols if c in candidates_censored.columns]].to_csv(OUT / "candidates_censored.csv", index=False)
    pd.DataFrame(qrows).drop_duplicates().to_csv(OUT / "quarantine.csv", index=False)
    primary_cols = [c for c in work.columns if not c.endswith("_num")]
    if "split" not in primary.columns:
        primary["split"] = ""
    primary[[c for c in primary_cols if c in primary.columns] + (["split"] if "split" not in primary_cols else [])].to_csv(OUT / "modeling_pairs_primary.csv", index=False)

    add("")
    add("## STEP 8 - Outputs")
    for name in ["modeling_pairs_primary.csv", "candidates_censored.csv", "quarantine.csv", "smiles_conflicts.tsv", "split_assignment.csv", "prep_script.py", "input_hashes.tsv", "audit_report.md"]:
        add(f"- {name}")
    add(f"Quarantine records written: {len(pd.DataFrame(qrows).drop_duplicates()) if qrows else 0}")
    add(f"Censored candidate rows written: {len(candidates_censored)}")
    add(f"SMILES conflict molecules written: {len(smi_conflict_rows)}")

    finalize()


if __name__ == "__main__":
    main()
