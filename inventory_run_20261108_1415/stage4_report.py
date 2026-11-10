#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pandas as pd


UNKNOWN_ORIGINAL_QUARANTINE_SENTENCE = "The original 1,317 pairs could not be checked against the 32 quarantined activity IDs because no activity-ID mapping exists; the original dataset is used unchanged and provisional, not cleared."


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def md_table(df: pd.DataFrame, max_rows: int = 200) -> str:
    if df is None or df.empty:
        return "No rows."
    view = df.head(max_rows).copy()
    cols = list(view.columns)
    def clean(x):
        text = str(x).replace("\n", " ").replace("|", "\\|")
        return text
    lines = ["| " + " | ".join(clean(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(clean(row.get(c, "")) for c in cols) + " |")
    if len(df) > max_rows:
        lines.append(f"\nShowing first {max_rows} of {len(df)} rows.")
    return "\n".join(lines)


def vc(df: pd.DataFrame, cols: list[str], name="rows") -> pd.DataFrame:
    if df.empty or any(c not in df.columns for c in cols):
        return pd.DataFrame(columns=cols + [name])
    return df.groupby(cols, dropna=False).size().reset_index(name=name).sort_values(name, ascending=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    root = Path(args.project_root).resolve()
    run = Path(args.run_dir).resolve()
    audit = run / "audit"
    catalogue = run / "catalogue"
    report = run / "report"

    phase0 = json.loads((audit / "phase0_summary.json").read_text())
    counts = json.loads((catalogue / "catalogue_counts.json").read_text()) if (catalogue / "catalogue_counts.json").exists() else {}
    eligible = read_csv(catalogue / "measurements_eligible.csv")
    pending = read_csv(catalogue / "measurements_pending.csv")
    pairs = read_csv(catalogue / "delta_pair_candidates.csv")
    pending_pairs = read_csv(audit / "delta_pair_candidates_pending.csv")
    stage1 = read_csv(audit / "stage1_funnel.csv")
    stage1b = read_csv(audit / "stage1b_pubchem_funnel.csv")
    quarantine = read_csv(audit / "quarantined_rows.csv")
    orig_pairs = read_csv(catalogue / "original_pairs_provenance_no_targets.csv")
    original_overlap = json.loads((audit / "original_split_overlap.json").read_text()) if (audit / "original_split_overlap.json").exists() else {}
    impact = (audit / "original_pairs_quarantine_impact.txt").read_text().strip() if (audit / "original_pairs_quarantine_impact.txt").exists() else UNKNOWN_ORIGINAL_QUARANTINE_SENTENCE
    pipeline_notes = (report / "existing_pipeline_notes.md").read_text() if (report / "existing_pipeline_notes.md").exists() else "Existing pipeline notes missing."

    original_genotype = vc(orig_pairs, ["split", "genotype"]) if not orig_pairs.empty and {"split", "genotype"}.issubset(orig_pairs.columns) else pd.DataFrame()
    eligible_genotype = vc(eligible, ["genotype", "endpoint_class", "source_pool"])
    paired_genotypes = vc(pairs, ["old_split", "genotype"]) if not pairs.empty and {"old_split", "genotype"}.issubset(pairs.columns) else pd.DataFrame()
    thin = eligible_genotype[eligible_genotype["rows"] < 5][["genotype", "endpoint_class", "rows"]].drop_duplicates() if not eligible_genotype.empty else pd.DataFrame()
    original_gens = set(orig_pairs["genotype"].dropna().astype(str)) if "genotype" in orig_pairs.columns else set()
    eligible_gens = set(eligible["genotype"].dropna().astype(str)) if "genotype" in eligible.columns else set()
    zero_coverage = sorted(original_gens - eligible_gens)

    rerun = [
        f"{root}/.venv/bin/python {run}/stage0_discover.py --project-root {root} --run-dir {run}",
        f"{root}/.venv/bin/python {run}/stage1_quarantine_eligibility.py --project-root {root} --run-dir {run}",
        f"{root}/.venv/bin/python {run}/stage1b_pubchem_qualify.py --project-root {root} --run-dir {run}",
        f"{root}/.venv/bin/python {run}/stage2_pair_candidates.py --project-root {root} --run-dir {run}",
        f"{root}/.venv/bin/python {run}/stage3_catalogue.py --project-root {root} --run-dir {run}",
        f"{root}/.venv/bin/python {run}/stage4_report.py --project-root {root} --run-dir {run}",
    ]

    lines = []
    lines.append("# EGFR Mutant Selectivity Inventory Report")
    lines.append("")
    lines.append("This inventory run assigned no final split and did not build model inputs. All outputs were written inside this run directory only.")
    lines.append("")
    lines.append("## Phase 0 Discovery")
    lines.append(f"Environment path: `{root}/.venv` used read-only. No dependency installation was performed.")
    lines.append(f"Original pair file: `{phase0.get('original_pairs_path')}`; split counts: `{phase0.get('original_split_counts')}`.")
    lines.append("Claude pool paths:")
    for pool, paths in phase0.get("pool_paths", {}).items():
        lines.append(f"- {pool}: {paths}")
    lines.append(f"PubChem ZIP paths: `{phase0.get('pubchem_zip_paths')}`.")
    lines.append("")
    lines.append("## Eligibility Funnel")
    lines.append("Claude pools:")
    lines.append(md_table(stage1.groupby(["source", "stage", "reason"], dropna=False)["rows"].sum().reset_index() if not stage1.empty else stage1))
    lines.append("")
    lines.append("PubChem package:")
    lines.append(md_table(stage1b.groupby(["source", "stage", "reason"], dropna=False)["rows"].sum().reset_index() if not stage1b.empty else stage1b))
    lines.append("")
    lines.append("Data size by label/end-point type:")
    lines.append(md_table(vc(eligible, ["endpoint_class", "source_pool"])))
    lines.append("")
    lines.append(f"Original delta-pair candidates retained as provisional references: {counts.get('original_pair_candidates_total', 0)}.")
    lines.append(f"New qualified same-paper delta candidates: {counts.get('qualified_delta_pair_candidates_total', 0)}.")
    lines.append(f"Pending same-paper delta candidates: {counts.get('pending_delta_pair_candidates_total', 0)}.")
    lines.append("")
    lines.append("## Genotype Inventory")
    lines.append("Eligible measurements by genotype, endpoint, and source:")
    lines.append(md_table(eligible_genotype))
    lines.append("")
    lines.append("Original 1,176/71/70 rows by genotype, using metadata only and no target columns:")
    lines.append(md_table(original_genotype))
    lines.append("")
    lines.append("Thin eligible genotype/endpoints (<5 rows):")
    lines.append(md_table(thin))
    lines.append("")
    lines.append(f"Original genotypes with zero eligible measurement coverage in this catalogue: `{zero_coverage}`.")
    lines.append("")
    lines.append("## Quarantine Disposition")
    lines.append(f"Rows removed by 32-ID quarantine list: {len(quarantine)}.")
    lines.append(md_table(vc(quarantine, ["source_pool", "quarantine_status"])))
    lines.append("")
    if impact == UNKNOWN_ORIGINAL_QUARANTINE_SENTENCE:
        lines.append(UNKNOWN_ORIGINAL_QUARANTINE_SENTENCE)
    else:
        lines.append(impact)
    lines.append("")
    lines.append("## Overlap And Group Integrity")
    lines.append("Candidate-vs-old-heldout overlap counts:")
    lines.append(f"- doc_in_old_heldout: `{counts.get('overlap_counts', {}).get('doc_in_old_heldout', {})}`")
    lines.append(f"- mol_in_old_heldout: `{counts.get('overlap_counts', {}).get('mol_in_old_heldout', {})}`")
    lines.append(f"- pair_in_old_heldout: `{counts.get('overlap_counts', {}).get('pair_in_old_heldout', {})}`")
    lines.append(f"- scaffold_in_old_heldout: `{counts.get('overlap_counts', {}).get('scaffold_in_old_heldout', {})}`")
    if original_overlap.get("paper_check_status") == "UNKNOWN":
        lines.append("paper_check = UNKNOWN for candidate rows because no usable original heldout document mapping could be established. Paper-level overlap is claimed only where the check could be evaluated.")
    lines.append("Original split overlap as found:")
    lines.append("```json")
    lines.append(json.dumps(original_overlap, indent=2, sort_keys=True, default=str))
    lines.append("```")
    lines.append("")
    lines.append("## Pair Comparability")
    lines.append(f"Qualified new pair candidates: {counts.get('qualified_delta_pair_candidates_total', 0)}.")
    lines.append(f"Pending pair candidates: {len(pending_pairs)}.")
    lines.append("Evidence fields used or required: document_chembl_id, molecule InChIKey, endpoint_class, ctx, bao_label, assay_description, assay_chembl_id, explicit WT evidence, and unresolved ATP/readout-time conflicts.")
    lines.append("Pending reasons:")
    lines.append(md_table(vc(pending_pairs, ["pending_reason"])))
    lines.append("Delta sign convention for future labels: `pchembl_mutant - pchembl_WT`; positive means more potent against mutant. Original sign convention check is UNKNOWN because target columns were not loaded to protect test targets.")
    lines.append("")
    lines.append("## Exactness And Provenance")
    lines.append(f"Exactness counts among eligible measurements: `{counts.get('exactness_counts', {})}`.")
    lines.append(f"Genotype confidence counts among eligible measurements: `{counts.get('genotype_confidence_counts', {})}`.")
    lines.append(f"Pending measurements: {len(pending)}. Pending rows are in `catalogue/measurements_pending.csv`.")
    lines.append("UNKNOWN or PENDING statuses were not recorded as passed or clean.")
    lines.append("")
    lines.append("## Existing Pipeline Notes")
    lines.append(pipeline_notes)
    lines.append("")
    lines.append("## Reproducibility Manifest")
    lines.append("Scripts created:")
    for name in ["stage0_discover.py", "stage1_quarantine_eligibility.py", "stage1b_pubchem_qualify.py", "stage2_pair_candidates.py", "stage3_catalogue.py", "stage4_report.py"]:
        lines.append(f"- `{run / name}`")
    lines.append("")
    lines.append("Ordered rerun commands:")
    lines.append("```bash")
    lines.extend(rerun)
    lines.append("```")
    lines.append("Source dependencies: the required original pair file, the six classified Claude pool CSVs, the two tierB audit CSVs, and the local PubChem ZIP listed in `audit/phase0_summary.json`. Configuration constants include the 32 quarantined ChEMBL activity IDs embedded in `stage1_quarantine_eligibility.py`.")
    lines.append("Exclusion and traceability logs: `audit/stage1_funnel.csv`, `audit/stage1b_pubchem_funnel.csv`, `audit/quarantined_rows.csv`, `audit/measurements_excluded.csv`, `audit/duplicate_activity_ids.csv`, `audit/replicate_groups.csv`, `audit/delta_pair_candidates_pending.csv`, `audit/scaffold_failures.csv`, and `audit/mol_in_vt_disagreements.csv`.")
    lines.append("")
    lines.append("## Honest Caveats")
    lines.append("Genotype labels from cell-line context and depositor constructs are lower confidence. Censored and auxiliary endpoints are not the primary selectivity objective. Additional unverified rows may exist beyond the quarantined IDs. No clinical generalization is claimed.")
    lines.append("")
    lines.append("## STOP")
    lines.append("This run assigned no split, fitted no encoder, built no fingerprint matrices, one-hot matrices, graph inputs, or model code, and ran no training. The train/train-dev/dev/test assignment is the next decision, made with the user from this inventory.")

    (report / "inventory_report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {report / 'inventory_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
