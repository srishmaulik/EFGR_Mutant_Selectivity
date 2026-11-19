#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem


WT_LABELS = {"wt", "wild type", "wild-type", "wildtype", "egfr wt", "egfr wild type"}
READOUT_TERMS = [
    "htrf", "tr-fret", "tr fret", "time resolved fluorescence", "time-resolved fluorescence",
    "fluorescence", "fret", "luminescence", "radiometric", "radioactive", "elisa", "alphascreen",
    "lanthascreen", "kinase-glo", "mobility shift", "caliper", "adp-glo",
]


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def clean_str(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def norm_label(value) -> str:
    return re.sub(r"\s+", " ", clean_str(value).lower())


def is_wt_label(value) -> bool:
    return norm_label(value) in WT_LABELS


def is_mutant_label(value) -> bool:
    text = clean_str(value)
    return bool(text) and not is_wt_label(text) and text.upper() != "UNLABELED"


def has_wt_description_only(row: pd.Series) -> bool:
    if is_wt_label(row.get("genotype")) or is_mutant_label(row.get("genotype")):
        return False
    desc = norm_label(row.get("assay_description"))
    return bool(re.search(r"\b(wt|wild\s*type|wild-type|wildtype)\b", desc))


def status_units_nm(row: pd.Series) -> str:
    units = clean_str(row.get("standard_units"))
    if not units:
        return "UNKNOWN"
    return "PASS" if units.lower() == "nm" else "FAIL"


def status_relation_exact(row: pd.Series) -> str:
    rel = clean_str(row.get("relation"))
    if not rel:
        return "UNKNOWN"
    return "PASS" if rel == "=" else "FAIL"


def status_value_positive(row: pd.Series) -> str:
    value = clean_str(row.get("standard_value"))
    if not value:
        return "UNKNOWN"
    try:
        return "PASS" if float(value) > 0 else "FAIL"
    except ValueError:
        return "UNKNOWN"


def bool_value(value) -> bool:
    return norm_label(value) in {"true", "1", "yes", "y", "t"}


def mol_inchikey(smiles: str) -> str:
    if not clean_str(smiles):
        return ""
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToInchiKey(mol) if mol is not None else ""


def output_root(run: Path) -> tuple[Path, bool]:
    requested = [
        run / "catalogue" / "delta_pair_candidates_qualified.csv",
        run / "audit" / "pair_qualification_funnel.csv",
        run / "audit" / "delta_sign_check_trainval.txt",
        run / "audit" / "genotype_spelling_check.csv",
        run / "audit" / "l858m_provenance_trace.csv",
        run / "report" / "pair_qualification_addendum.md",
    ]
    if not any(p.exists() for p in requested):
        return run, False
    idx = 2
    while True:
        candidate = run / f"stage2b_v{idx}"
        candidate_outputs = [
            candidate / "catalogue" / "delta_pair_candidates_qualified.csv",
            candidate / "audit" / "pair_qualification_funnel.csv",
            candidate / "audit" / "delta_sign_check_trainval.txt",
            candidate / "audit" / "genotype_spelling_check.csv",
            candidate / "audit" / "l858m_provenance_trace.csv",
            candidate / "report" / "pair_qualification_addendum.md",
        ]
        if not candidate.exists() and not any(p.exists() for p in candidate_outputs):
            return candidate, True
        idx += 1


def tierb_records(paths: list[Path]) -> tuple[dict, dict, list[pd.DataFrame]]:
    by_activity = defaultdict(list)
    by_compound_genotype = defaultdict(list)
    frames = []
    for path in paths:
        if not path.exists():
            continue
        df = read_csv(path)
        df["_tierb_source_file"] = str(path)
        frames.append(df)
        cols = set(df.columns)
        if {"ref_activity_id", "mut_activity_id"}.issubset(cols):
            for _, row in df.iterrows():
                for prefix in ["ref", "mut"]:
                    aid = clean_str(row.get(f"{prefix}_activity_id"))
                    assay = clean_str(row.get(f"{prefix}_assay"))
                    if not aid:
                        continue
                    rec = row.to_dict()
                    rec["_arm_prefix"] = prefix
                    rec["_activity_id"] = aid
                    rec["_assay_chembl_id"] = assay
                    by_activity[(aid, assay)].append(rec)
                    by_activity[(aid, "")].append(rec)
        if {"molecule_chembl_id", "genotype"}.issubset(cols):
            for _, row in df.iterrows():
                key = (clean_str(row.get("molecule_chembl_id")), clean_str(row.get("genotype")))
                by_compound_genotype[key].append(row.to_dict())
    return by_activity, by_compound_genotype, frames


def status_text(rec: dict) -> str:
    fields = [
        "assay_level_status", "row_level_status", "row_level_detail", "evidence_excerpt",
        "identity_value_status", "evidence_detail",
    ]
    return " | ".join(clean_str(rec.get(f)) for f in fields if clean_str(rec.get(f)))


def value_check_status(activity_id: str, assay_id: str, by_activity: dict) -> tuple[str, str, str]:
    recs = by_activity.get((activity_id, assay_id), []) or by_activity.get((activity_id, ""), [])
    if not recs:
        return "not_covered", "not_covered", ""
    text = " || ".join(status_text(r) for r in recs)
    low = text.lower()
    assay_status = ";".join(sorted({clean_str(r.get("assay_level_status")) for r in recs if clean_str(r.get("assay_level_status"))}))
    if any(k in low for k in ["confirmed_discrepant", "discrep", "exact_ref_diff", "value_diff", "diff("]):
        return "confirmed_discrepant", assay_status or "assay_status_not_reported", text
    if any(k in low for k in ["identity_and_both_arm_values_exact", "confirmed", "exact"]):
        return "confirmed", assay_status or "assay_status_not_reported", text
    return "unverified", assay_status or "assay_status_not_reported", text


def wt_construct_gate(wt: pd.Series, by_activity: dict) -> tuple[str, str, str]:
    if not is_wt_label(wt.get("genotype")):
        return "FAIL", "wt_arm_genotype_not_explicit_wt", ""
    activity_id = clean_str(wt.get("activity_id"))
    assay_id = clean_str(wt.get("assay_chembl_id"))
    recs = by_activity.get((activity_id, assay_id), []) or by_activity.get((activity_id, ""), [])
    text = " || ".join(status_text(r) for r in recs)
    low = text.lower()
    if recs and any(k in low for k in ["confirmed_discrepant", "contradict", "not wt", "not wild"]):
        return "FAIL", "tierb_row_specific_wt_contradiction", text
    if recs and re.search(r"\b(wt|wild\s*type|wild-type|wildtype)\b", low) and any(k in low for k in ["confirm", "verified", "explicit"]):
        return "PASS", "tierb_row_specific_wt_construct_text", text
    desc = clean_str(wt.get("assay_description"))
    desc_low = desc.lower()
    has_wt = bool(re.search(r"\b(wt|wild\s*type|wild-type|wildtype)\b", desc_low))
    has_mut = bool(re.search(r"\b(l858r|l858m|t790m|c797s|g719|l861q|ex19|ex20|mutant)\b", desc_low))
    if has_wt and not has_mut:
        return "PASS", "local_row_assay_description_quotes_wt_construct", desc
    return "UNKNOWN", "no_row_specific_wt_construct_corroboration", text or desc


def extract_readout_terms(text: str) -> set[str]:
    low = norm_label(text)
    return {term for term in READOUT_TERMS if term in low}


def extract_condition_values(row: pd.Series) -> dict:
    out = {}
    for col in row.index:
        low = col.lower()
        if any(k in low for k in ["atp", "readout", "time", "condition"]):
            val = clean_str(row.get(col))
            if val:
                out[col] = val
    out["readout_terms_from_assay_description"] = ";".join(sorted(extract_readout_terms(clean_str(row.get("assay_description")))))
    return out


def protocol_gate(mut: pd.Series, wt: pd.Series) -> tuple[str, str, str, str]:
    mut_cond = extract_condition_values(mut)
    wt_cond = extract_condition_values(wt)
    evidence = []
    conflicts = []
    matched = []
    for col in sorted(set(mut_cond) & set(wt_cond)):
        mv = mut_cond.get(col, "")
        wv = wt_cond.get(col, "")
        if not mv or not wv:
            continue
        if mv == wv:
            matched.append(f"{col}={mv}")
        else:
            # Readout terms are sets serialized to strings; only nonempty disjoint terms are explicit conflict.
            if col == "readout_terms_from_assay_description":
                ms = set(filter(None, mv.split(";")))
                ws = set(filter(None, wv.split(";")))
                if ms and ws and ms.isdisjoint(ws):
                    conflicts.append(f"{col}:mut={mv};wt={wv}")
            else:
                conflicts.append(f"{col}:mut={mv};wt={wv}")
    if conflicts:
        return "FAIL", "explicit_condition_conflict", " | ".join(conflicts), json.dumps({"mutant": mut_cond, "wt": wt_cond}, sort_keys=True)
    if matched:
        evidence.extend(matched)
        return "PASS", "matched_explicit_protocol_or_readout_condition", " | ".join(evidence), json.dumps({"mutant": mut_cond, "wt": wt_cond}, sort_keys=True)
    return "UNKNOWN", "conditions_not_reported", "", json.dumps({"mutant": mut_cond, "wt": wt_cond}, sort_keys=True)


def coarse_context_compatible(mut: pd.Series, wt: pd.Series) -> bool:
    return bool(
        (clean_str(mut.get("context")) and clean_str(mut.get("context")) == clean_str(wt.get("context")))
        or (clean_str(mut.get("bao_label")) and clean_str(mut.get("bao_label")) == clean_str(wt.get("bao_label")))
    )


def candidate_key(row: pd.Series) -> tuple[str, str, str, str]:
    return (
        clean_str(row.get("mutant_activity_id")), clean_str(row.get("wt_activity_id")),
        clean_str(row.get("document_chembl_id")), clean_str(row.get("inchikey")),
    )


def sign_check(original_path: Path, out_path: Path) -> dict:
    with original_path.open(newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        split_col = next((c for c in header if c.lower() == "split"), None)
        delta_col = next((c for c in header if "delta" in c.lower() and "pchembl" in c.lower()), None)
        mut_col = next((c for c in header if c.lower() in {"mut_pchembl", "mutant_pchembl"}), None)
        wt_col = next((c for c in header if c.lower() in {"ref_pchembl", "wt_pchembl", "wildtype_pchembl"}), None)
        if not (split_col and delta_col and mut_col and wt_col):
            msg = "NOT_CHECKABLE: arm pchembl columns not present\nTest-row target values were never converted or retained; only split metadata was read before skipping non-train/val rows.\n"
            out_path.write_text(msg)
            return {"status": "NOT_CHECKABLE", "rows_checked": 0, "fraction_sign_agrees": "", "median_abs_diff": ""}
        diffs = []
        agree = 0
        total = 0
        for row in reader:
            split = clean_str(row.get(split_col))
            if split not in {"train", "val"}:
                continue
            try:
                stored = float(row[delta_col])
                mut = float(row[mut_col])
                wt = float(row[wt_col])
            except Exception:
                continue
            recomputed = mut - wt
            diff = recomputed - stored
            diffs.append(abs(diff))
            total += 1
            if abs(diff) <= 1e-6:
                agree += 1
    med = sorted(diffs)[len(diffs) // 2] if diffs else math.nan
    frac = agree / total if total else math.nan
    out_path.write_text(
        f"CHECKABLE\nrows_checked_train_val={total}\nfraction_sign_agrees={frac}\nmedian_abs_difference={med}\n"
        "Test-row target values were never converted or retained; test-row metadata such as the split label was read only to perform the filter before skipping non-train/val rows.\n"
    )
    return {"status": "CHECKABLE", "rows_checked": total, "fraction_sign_agrees": frac, "median_abs_diff": med}


def genotype_spelling(project_root: Path, run: Path, phase0: dict, out_path: Path) -> pd.DataFrame:
    files = [project_root / phase0["original_pairs_path"]]
    for paths in phase0.get("pool_paths", {}).values():
        files.extend(project_root / p for p in paths)
    pubchem_rows = run / "pubchem_extract" / "egfr_pubchem_acquisition" / "outputs" / "rows_v2.csv"
    if pubchem_rows.exists():
        files.append(pubchem_rows)
    rows = []
    for path in files:
        if not path.exists():
            continue
        header = read_csv(path, nrows=0)
        usecols = [c for c in header.columns if "delta" not in c.lower() and "target" != c.lower()]
        df = read_csv(path, usecols=usecols)
        genotype_cols = []
        for c in df.columns:
            low = c.lower()
            if low == "genotype" or low.endswith("_genotype") or low in {"target_string", "arm"} or "mutation" in low:
                genotype_cols.append(c)
        counts = Counter()
        for _, row in df.iterrows():
            seen = set()
            for col in genotype_cols:
                text = clean_str(row.get(col))
                if "L858" in text.upper():
                    seen.add(text)
            for text in seen:
                counts[text] += 1
        for genotype, count in sorted(counts.items()):
            rows.append({"file": str(path.relative_to(project_root)) if path.is_relative_to(project_root) else str(path.relative_to(run)), "genotype_string": genotype, "rows": count})
    out = pd.DataFrame(rows, columns=["file", "genotype_string", "rows"])
    out.to_csv(out_path, index=False)
    return out


def l858m_trace(project_root: Path, phase0: dict, tierb_frames: list[pd.DataFrame], out_path: Path) -> pd.DataFrame:
    path = project_root / phase0["original_pairs_path"]
    header = read_csv(path, nrows=0)
    safe_cols = [c for c in header.columns if "delta" not in c.lower() and "target" != c.lower()]
    df = read_csv(path, usecols=safe_cols)
    rows = []
    subset = df[(df.get("split", "") == "val") & (df.get("genotype", "") == "L858M+T790M")]
    for _, row in subset.iterrows():
        audit_bits = []
        for tdf in tierb_frames:
            matches = pd.Series([True] * len(tdf))
            if "molecule_chembl_id" in tdf.columns and clean_str(row.get("molecule_chembl_id")):
                matches &= tdf["molecule_chembl_id"].astype(str).eq(clean_str(row.get("molecule_chembl_id")))
            if "genotype" in tdf.columns:
                matches &= tdf["genotype"].astype(str).eq("L858M+T790M")
            if "document_chembl_id" in tdf.columns and clean_str(row.get("document_chembl_id")):
                matches &= tdf["document_chembl_id"].astype(str).eq(clean_str(row.get("document_chembl_id")))
            for _, m in tdf[matches].head(3).iterrows():
                audit_bits.append("; ".join(f"{c}={clean_str(m.get(c))}" for c in tdf.columns if c in {"assay_level_status", "row_level_status", "row_level_detail", "evidence_excerpt", "identity_value_status", "evidence_detail"} and clean_str(m.get(c))))
        rows.append({
            "row_id": clean_str(row.get("_row_id")),
            "split": clean_str(row.get("split")),
            "molecule_chembl_id": clean_str(row.get("molecule_chembl_id")),
            "document_chembl_id": clean_str(row.get("document_chembl_id")),
            "genotype": clean_str(row.get("genotype")),
            "mut_activity_id": clean_str(row.get("mut_activity_id")),
            "ref_activity_id": clean_str(row.get("ref_activity_id")),
            "mut_assay": clean_str(row.get("mut_assay")),
            "ref_assay": clean_str(row.get("ref_assay")),
            "mut_lab_genotype": clean_str(row.get("mut_lab_genotype")),
            "mut_lab_genotype_source": clean_str(row.get("mut_lab_genotype_source")),
            "mut_lab_assay_description": clean_str(row.get("mut_lab_assay_description")),
            "mut_lab_assay_variant_mutation": clean_str(row.get("mut_lab_assay_variant_mutation")),
            "ref_lab_genotype": clean_str(row.get("ref_lab_genotype")),
            "ref_lab_genotype_source": clean_str(row.get("ref_lab_genotype_source")),
            "ref_lab_assay_description": clean_str(row.get("ref_lab_assay_description")),
            "local_audit_matches": " || ".join([b for b in audit_bits if b]) or "no_local_audit_match_found",
        })
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def write_addendum(path: Path, out_root: Path, versioned: bool, candidates: pd.DataFrame, funnel: pd.DataFrame, sign: dict, spelling: pd.DataFrame, l858m: pd.DataFrame, recon: dict, missing_inputs: list[str]) -> None:
    counts = candidates.groupby(["candidate_category", "mutant_genotype"], dropna=False).size().reset_index(name="rows") if len(candidates) else pd.DataFrame(columns=["candidate_category", "mutant_genotype", "rows"])
    def table(df):
        if df.empty:
            return "No rows."
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
        for _, r in df.head(60).iterrows():
            lines.append("| " + " | ".join(str(r.get(c, "")).replace("|", "\\|") for c in cols) + " |")
        if len(df) > 60:
            lines.append(f"\nShowing first 60 of {len(df)} rows.")
        return "\n".join(lines)
    lines = ["# Pair Qualification Addendum", ""]
    if versioned:
        lines.append(f"Outputs were written to versioned directory `{out_root}` because a requested output path already existed.")
    if missing_inputs:
        lines.append(f"Missing expected inputs: `{missing_inputs}`. Completed bounded checks possible with available files.")
    lines.append("No split was assigned, no encoder was fitted, no matrices or model code were created, and no training was run.")
    lines.append("")
    lines.append("## Candidate Counts By Gate Category")
    lines.append(table(counts))
    lines.append("")
    qualified_value_not_checked = 0
    if len(candidates):
        qualified_value_not_checked = int(((candidates.get("candidate_category") == "qualified") & candidates.get("value_not_checked", pd.Series([False] * len(candidates))).astype(bool)).sum())
    lines.append(f"Qualified candidates carrying `value_not_checked`: {qualified_value_not_checked}.")
    lines.append(f"Incompatible/rejected: {int((candidates.get('candidate_category', pd.Series(dtype=str)) == 'incompatible_or_rejected').sum()) if len(candidates) else 0}; screening candidates: {int((candidates.get('candidate_category', pd.Series(dtype=str)) == 'screening_candidate').sum()) if len(candidates) else 0}; pending: {int((candidates.get('candidate_category', pd.Series(dtype=str)) == 'pending').sum()) if len(candidates) else 0}.")
    lines.append("Gate evidence is recorded per row in `catalogue/delta_pair_candidates_qualified.csv`: per-arm value checks, Gate A WT corroboration, Gate B protocol/readout match, Gate C tierB value coverage, quarantine status, condition evidence, and failing/unknown reason fields.")
    lines.append("")
    lines.append("## Reconciliation And Contamination Flags")
    lines.append(f"Stage-2 pending rows: {recon.get('stage2_pending_rows', 0)}; re-found under strict keys/roles: {recon.get('refound_stage2_candidates', 0)}; dropped by strict role rules: {recon.get('dropped_by_strict_role_rules', 0)}; stage-2 rows with missing key: {recon.get('stage2_missing_key_rows', 0)}.")
    lines.append(f"dup_of_original_train candidates: {int(candidates.get('dup_of_original_train', pd.Series(dtype=bool)).sum()) if len(candidates) else 0}; heldout_contamination_risk candidates: {int(candidates.get('heldout_contamination_risk', pd.Series(dtype=bool)).sum()) if len(candidates) else 0}; scaffold_in_old_heldout candidates: {int(candidates.get('scaffold_in_old_heldout', pd.Series(dtype=bool)).sum()) if len(candidates) else 0}.")
    lines.append("")
    lines.append("## Sign Convention Check")
    lines.append(f"Status: {sign.get('status')}; rows checked: {sign.get('rows_checked')}; fraction sign agrees: {sign.get('fraction_sign_agrees')}; median absolute difference: {sign.get('median_abs_diff')}. Test-row target values were never converted or retained; test-row split metadata was read only to skip non-train/val rows.")
    lines.append("")
    lines.append("## L858M Evidence Summary")
    lines.append("Genotype spellings containing `L858` found locally:")
    lines.append(table(spelling))
    lines.append(f"Original val rows labeled `L858M+T790M` traced: {len(l858m)}. The trace file records local genotype_source, assay_description, document, activity, assay, and audit evidence fields where present. This addendum makes no claim that the label is or is not a typo and proposes no relabeling.")
    lines.append("")
    lines.append("## Audit Limits")
    lines.append("Counts were reconciled against stage-2 candidate outputs, but measurement-level eligibility was not independently re-verified against raw sources. Context or BAO matches alone are not quality proof. tierB assay-level statuses are assay-level reports, not per-row value verifications. A WT arm with Gate A UNKNOWN remains `wt_unverified` even if a candidate is retained for screening/manual review.")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    project_root = Path(args.project_root).resolve()
    run = Path(args.run_dir).resolve()
    out_root, versioned = output_root(run)
    (out_root / "catalogue").mkdir(parents=True, exist_ok=True)
    (out_root / "audit").mkdir(parents=True, exist_ok=True)
    (out_root / "report").mkdir(parents=True, exist_ok=True)
    if versioned:
        script_copy = out_root / "stage2b_pair_qualification.py"
        if not script_copy.exists():
            script_copy.write_text(Path(__file__).read_text())

    phase0_path = run / "audit" / "phase0_summary.json"
    missing = []
    if not phase0_path.exists():
        raise SystemExit(f"Missing required input: {phase0_path}")
    phase0 = json.loads(phase0_path.read_text())
    expected = [
        run / "catalogue" / "measurements_eligible.csv",
        run / "catalogue" / "original_pairs_provenance_no_targets.csv",
        run / "audit" / "delta_pair_candidates_pending.csv",
    ]
    for path in expected:
        if not path.exists():
            missing.append(str(path))

    tierb_paths = [project_root / p for p in phase0.get("tierb_audit_paths", [])]
    by_activity, by_compound_genotype, tierb_frames = tierb_records(tierb_paths)

    eligible = read_csv(run / "catalogue" / "measurements_eligible.csv") if (run / "catalogue" / "measurements_eligible.csv").exists() else pd.DataFrame()
    role_counts = Counter()
    candidates = []
    if not eligible.empty:
        exact = eligible[eligible.get("endpoint_class", "") == "biochem_ic50_exact"].copy()
        key_mask = exact["document_chembl_id"].map(clean_str).ne("") & exact["inchikey"].map(clean_str).ne("")
        excluded_missing_key = int((~key_mask).sum())
        role_counts["excluded_from_pairing_missing_key"] = excluded_missing_key
        pairable = exact[key_mask].copy()
        for _, row in pairable.iterrows():
            if is_wt_label(row.get("genotype")):
                role_counts["explicit_wt_arm"] += 1
            elif is_mutant_label(row.get("genotype")):
                role_counts["mutant_arm"] += 1
            elif has_wt_description_only(row):
                role_counts["role_unknown_description_only_wt_mention"] += 1
            else:
                role_counts["role_unknown_other"] += 1
        for (doc, ik), grp in pairable.groupby(["document_chembl_id", "inchikey"], dropna=False):
            wt_rows = grp[grp["genotype"].map(is_wt_label)]
            mut_rows = grp[grp["genotype"].map(is_mutant_label)]
            for _, mut in mut_rows.iterrows():
                for _, wt in wt_rows.iterrows():
                    mut_units = status_units_nm(mut); wt_units = status_units_nm(wt)
                    mut_rel = status_relation_exact(mut); wt_rel = status_relation_exact(wt)
                    mut_val = status_value_positive(mut); wt_val = status_value_positive(wt)
                    gate_a, gate_a_reason, gate_a_evidence = wt_construct_gate(wt, by_activity)
                    gate_b, gate_b_reason, gate_b_evidence, cond_json = protocol_gate(mut, wt)
                    mut_gc, mut_assay_status, mut_gc_evidence = value_check_status(clean_str(mut.get("activity_id")), clean_str(mut.get("assay_chembl_id")), by_activity)
                    wt_gc, wt_assay_status, wt_gc_evidence = value_check_status(clean_str(wt.get("activity_id")), clean_str(wt.get("assay_chembl_id")), by_activity)
                    mut_quar = clean_str(mut.get("quarantine_status")) or "UNKNOWN"
                    wt_quar = clean_str(wt.get("quarantine_status")) or "UNKNOWN"
                    fail_reasons = []
                    unknown_reasons = []
                    checks = {
                        "mut_units_nm": mut_units, "wt_units_nm": wt_units,
                        "mut_relation_exact": mut_rel, "wt_relation_exact": wt_rel,
                        "mut_value_positive": mut_val, "wt_value_positive": wt_val,
                        "gate_a_wt_corroboration": gate_a, "gate_b_protocol_match": gate_b,
                    }
                    for name, status in checks.items():
                        if status == "FAIL":
                            fail_reasons.append(name)
                        elif status == "UNKNOWN":
                            unknown_reasons.append(name)
                    if mut_gc == "confirmed_discrepant":
                        fail_reasons.append("mut_gate_c_confirmed_discrepant")
                    if wt_gc == "confirmed_discrepant":
                        fail_reasons.append("wt_gate_c_confirmed_discrepant")
                    if mut_quar != "not_quarantined":
                        fail_reasons.append("mut_quarantine_status")
                    if wt_quar != "not_quarantined":
                        fail_reasons.append("wt_quarantine_status")
                    if mut_gc == "not_covered" or wt_gc == "not_covered":
                        unknown_reasons.append("gate_c_tierb_not_covered")
                    value_not_checked = mut_gc in {"not_covered", "unverified"} or wt_gc in {"not_covered", "unverified"}
                    coarse = coarse_context_compatible(mut, wt)
                    if fail_reasons:
                        category = "incompatible_or_rejected"
                    elif gate_a == "PASS" and gate_b == "PASS" and all(v == "PASS" for v in [mut_units, wt_units, mut_rel, wt_rel, mut_val, wt_val]):
                        category = "qualified"
                    elif coarse:
                        category = "screening_candidate"
                    else:
                        category = "pending"
                    pending_reasons = []
                    if category == "pending" or unknown_reasons:
                        for reason in unknown_reasons:
                            if reason == "gate_a_wt_corroboration":
                                pending_reasons.append("gate_a_wt_corroboration_unknown")
                            elif reason == "gate_b_protocol_match":
                                pending_reasons.append("gate_b_conditions_not_reported")
                            elif reason == "gate_c_tierb_not_covered":
                                pending_reasons.append("gate_c_tierb_not_covered")
                            else:
                                pending_reasons.append(reason + "_unknown")
                    candidates.append({
                        "candidate_category": category,
                        "failing_gates_checks": ";".join(dict.fromkeys(fail_reasons)),
                        "pending_reasons": ";".join(dict.fromkeys(pending_reasons)),
                        "value_not_checked": value_not_checked,
                        "mutant_activity_id": clean_str(mut.get("activity_id")),
                        "wt_activity_id": clean_str(wt.get("activity_id")),
                        "document_chembl_id": clean_str(doc),
                        "inchikey": clean_str(ik),
                        "molecule_chembl_id": clean_str(mut.get("molecule_chembl_id")) or clean_str(wt.get("molecule_chembl_id")),
                        "canonical_smiles": clean_str(mut.get("canonical_smiles")) or clean_str(wt.get("canonical_smiles")),
                        "mutant_genotype": clean_str(mut.get("genotype")),
                        "wt_genotype": clean_str(wt.get("genotype")),
                        "wt_arm_verification_label": "wt_verified" if gate_a == "PASS" else "wt_unverified",
                        "mut_units_nm": mut_units, "wt_units_nm": wt_units,
                        "mut_relation_exact": mut_rel, "wt_relation_exact": wt_rel,
                        "mut_value_positive": mut_val, "wt_value_positive": wt_val,
                        "gate_a_wt_corroboration": gate_a, "gate_a_reason": gate_a_reason, "gate_a_evidence": gate_a_evidence,
                        "gate_b_protocol_match": gate_b, "gate_b_reason": gate_b_reason, "gate_b_evidence": gate_b_evidence,
                        "compared_condition_values_json": cond_json,
                        "mut_gate_c_tierb_value_status": mut_gc, "wt_gate_c_tierb_value_status": wt_gc,
                        "mut_tierb_assay_level_status": mut_assay_status, "wt_tierb_assay_level_status": wt_assay_status,
                        "mut_gate_c_evidence": mut_gc_evidence, "wt_gate_c_evidence": wt_gc_evidence,
                        "mut_quarantine_status": mut_quar, "wt_quarantine_status": wt_quar,
                        "coarse_context_compatible": coarse,
                        "mut_context": clean_str(mut.get("context")), "wt_context": clean_str(wt.get("context")),
                        "mut_bao_label": clean_str(mut.get("bao_label")), "wt_bao_label": clean_str(wt.get("bao_label")),
                        "mut_assay_chembl_id": clean_str(mut.get("assay_chembl_id")), "wt_assay_chembl_id": clean_str(wt.get("assay_chembl_id")),
                        "mut_standard_value": clean_str(mut.get("standard_value")), "wt_standard_value": clean_str(wt.get("standard_value")),
                        "mut_standard_units": clean_str(mut.get("standard_units")), "wt_standard_units": clean_str(wt.get("standard_units")),
                        "mut_relation": clean_str(mut.get("relation")), "wt_relation": clean_str(wt.get("relation")),
                        "mut_pair_in_old_heldout": bool_value(mut.get("pair_in_old_heldout")),
                        "wt_pair_in_old_heldout": bool_value(wt.get("pair_in_old_heldout")),
                        "mut_scaffold_in_old_heldout": bool_value(mut.get("scaffold_in_old_heldout")),
                        "wt_scaffold_in_old_heldout": bool_value(wt.get("scaffold_in_old_heldout")),
                    })
    cand_df = pd.DataFrame(candidates)

    orig = read_csv(run / "catalogue" / "original_pairs_provenance_no_targets.csv") if (run / "catalogue" / "original_pairs_provenance_no_targets.csv").exists() else pd.DataFrame()
    train_keys, held_keys = set(), set()
    if not orig.empty:
        orig["_inchikey"] = orig.get("canonical_smiles", pd.Series([""] * len(orig))).map(mol_inchikey)
        orig["_pair_key"] = orig["_inchikey"].astype(str) + "|" + orig.get("genotype", pd.Series([""] * len(orig))).astype(str)
        train_keys = set(orig.loc[orig.get("split", "") == "train", "_pair_key"])
        held_keys = set(orig.loc[orig.get("split", "").isin(["val", "test"]), "_pair_key"])
    if not cand_df.empty:
        cand_df["pair_key"] = cand_df["inchikey"].astype(str) + "|" + cand_df["mutant_genotype"].astype(str)
        cand_df["dup_of_original_train"] = cand_df["pair_key"].isin(train_keys)
        cand_df["heldout_contamination_risk"] = cand_df["pair_key"].isin(held_keys) | cand_df["mut_pair_in_old_heldout"] | cand_df["wt_pair_in_old_heldout"]
        cand_df["scaffold_in_old_heldout"] = cand_df["mut_scaffold_in_old_heldout"] | cand_df["wt_scaffold_in_old_heldout"]

    pending_stage2 = read_csv(run / "audit" / "delta_pair_candidates_pending.csv") if (run / "audit" / "delta_pair_candidates_pending.csv").exists() else pd.DataFrame()
    strict_keys = {candidate_key(r) for _, r in cand_df.iterrows()} if not cand_df.empty else set()
    pending_keys = {candidate_key(r) for _, r in pending_stage2.iterrows()} if not pending_stage2.empty else set()
    stage2_missing = 0
    if not pending_stage2.empty:
        stage2_missing = int((pending_stage2["document_chembl_id"].map(clean_str).eq("") | pending_stage2["inchikey"].map(clean_str).eq("")).sum())
    recon = {
        "stage2_pending_rows": int(len(pending_stage2)),
        "refound_stage2_candidates": int(len(pending_keys & strict_keys)),
        "dropped_by_strict_role_rules": int(len(pending_keys - strict_keys)),
        "stage2_missing_key_rows": stage2_missing,
    }

    cand_path = out_root / "catalogue" / "delta_pair_candidates_qualified.csv"
    cand_df.to_csv(cand_path, index=False)

    sign = sign_check(project_root / phase0["original_pairs_path"], out_root / "audit" / "delta_sign_check_trainval.txt")
    spelling = genotype_spelling(project_root, run, phase0, out_root / "audit" / "genotype_spelling_check.csv")
    l858m = l858m_trace(project_root, phase0, tierb_frames, out_root / "audit" / "l858m_provenance_trace.csv")

    funnel_rows = []
    if not cand_df.empty:
        for _, row in cand_df.groupby(["candidate_category", "mutant_genotype"], dropna=False).size().reset_index(name="count").iterrows():
            funnel_rows.append({"section": "candidate_category_by_genotype", "metric": "count", "candidate_category": row["candidate_category"], "mutant_genotype": row["mutant_genotype"], "count": int(row["count"])})
    for metric, count in role_counts.items():
        funnel_rows.append({"section": "role_classification", "metric": metric, "candidate_category": "", "mutant_genotype": "", "count": int(count)})
    for metric, count in recon.items():
        funnel_rows.append({"section": "reconciliation", "metric": metric, "candidate_category": "", "mutant_genotype": "", "count": int(count)})
    if not cand_df.empty:
        for metric in ["value_not_checked", "dup_of_original_train", "heldout_contamination_risk", "scaffold_in_old_heldout"]:
            funnel_rows.append({"section": "candidate_flags", "metric": metric, "candidate_category": "", "mutant_genotype": "", "count": int(cand_df[metric].sum())})
    funnel = pd.DataFrame(funnel_rows, columns=["section", "metric", "candidate_category", "mutant_genotype", "count"])
    funnel.to_csv(out_root / "audit" / "pair_qualification_funnel.csv", index=False)
    write_addendum(out_root / "report" / "pair_qualification_addendum.md", out_root, versioned, cand_df, funnel, sign, spelling, l858m, recon, missing)

    print(f"Stage 2b outputs written under: {out_root}")
    print("Pair qualification funnel")
    print(funnel.to_string(index=False) if not funnel.empty else "No funnel rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
