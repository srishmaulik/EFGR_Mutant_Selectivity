#!/usr/bin/env python3
"""Build analysis-ready EGFR pair outputs from frozen input data.

This script treats Data/ as read-only. It writes all generated artifacts to
analysis/ and does not train models or compute learned features.
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"
FROZEN = DATA / "00-egfr_capstone_data_package_v2"
SUPPLEMENT = DATA / "01-egfr_new_data_2026-10-16"
ANALYSIS = ROOT / "analysis"

PAIRS_FILE = FROZEN / "egfr_chembl37_wt_mutant_pairs_v3c.csv"
CLASSES_FILE = FROZEN / "robichaux_mutation_classes.csv"
LIT_FILE = FROZEN / "egfr_literature_kinetic_tables_v5.csv"
COUNTS_CHECK = FROZEN / "counts_check.py"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_checksums() -> list[tuple[str, str]]:
    files = sorted(p for p in DATA.rglob("*") if p.is_file())
    return [(file_sha256(path), path.relative_to(ROOT).as_posix()) for path in files]


def write_checksums(path: Path, checksums: list[tuple[str, str]]) -> None:
    path.write_text(
        "".join(f"{digest}  {relpath}\n" for digest, relpath in checksums),
        encoding="utf-8",
    )


def value_counts(rows: list[dict[str, str]], column: str) -> Counter[str]:
    return Counter((row.get(column) or "(blank)") for row in rows)


def markdown_count_table(title: str, counts: Counter[str]) -> list[str]:
    lines = [f"## {title}", "", "| Value | Count |", "|---|---:|"]
    for value, count in counts.most_common():
        lines.append(f"| {value} | {count} |")
    lines.append("")
    return lines


def exact_class_join_audit(pairs: list[dict[str, str]]) -> tuple[int, int, list[dict[str, str]]]:
    _, class_rows = read_csv(CLASSES_FILE)
    class_by_mutation = {row["mutation"]: row["robichaux_class"] for row in class_rows}
    exact_matches = 0
    disagreements: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in pairs:
        exact = class_by_mutation.get(row["genotype"], "")
        if exact:
            exact_matches += 1
        existing = row.get("robichaux_class", "")
        if exact != existing:
            key = (row["genotype"], existing, exact, row.get("class_source", ""))
            disagreements[key] = {
                "genotype": row["genotype"],
                "carried_robichaux_class": existing or "(blank)",
                "exact_join_robichaux_class": exact or "(blank)",
                "carried_class_source": row.get("class_source", "") or "(blank)",
            }
    return exact_matches, len(pairs) - exact_matches, list(disagreements.values())


def build_pairs_table(pairs: list[dict[str, str]], fields: list[str]) -> tuple[list[str], list[dict[str, str]]]:
    out_fields = fields + ["pair_row_id"]
    out_rows = []
    for index, row in enumerate(pairs, start=1):
        out = dict(row)
        out["pair_row_id"] = f"pair_{index:06d}"
        out_rows.append(out)
    return out_fields, out_rows


def build_provenance(pairs_ready: list[dict[str, str]]) -> tuple[list[str], list[dict[str, str]]]:
    fields = [
        "pair_row_id",
        "source_file",
        "document_id",
        "mut_activity_id",
        "ref_activity_id",
    ]
    rows = []
    for row in pairs_ready:
        rows.append(
            {
                "pair_row_id": row["pair_row_id"],
                "source_file": PAIRS_FILE.relative_to(ROOT).as_posix(),
                "document_id": row.get("document_chembl_id", ""),
                "mut_activity_id": row.get("mut_activity_id", ""),
                "ref_activity_id": row.get("ref_activity_id", ""),
            }
        )
    return fields, rows


def run_counts_check() -> str:
    run_dir = ANALYSIS / "counts_check_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PAIRS_FILE, run_dir / "pairs_v3c.csv")
    shutil.copyfile(LIT_FILE, run_dir / "egfr_literature_kinetic_tables_v5.csv")
    result = subprocess.run(
        [sys.executable, str(COUNTS_CHECK)],
        cwd=run_dir,
        text=True,
        capture_output=True,
        check=False,
    )
    output = result.stdout
    if result.stderr:
        output += "\nSTDERR:\n" + result.stderr
    (ANALYSIS / "counts_check_output.txt").write_text(output, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"counts_check.py failed with exit code {result.returncode}")
    return output


def frozen_denominator_checks(pairs: list[dict[str, str]]) -> list[tuple[str, int, int]]:
    rep_ic50 = [row for row in pairs if row["endpoint_origin"] == "reported IC50"]
    derived_ki = [row for row in pairs if row["endpoint_origin"].startswith("derived_Ki")]
    inferred_ki = [row for row in pairs if row["endpoint_origin"].startswith("reported Ki")]
    covalent = [row for row in pairs if row["endpoint_origin"].startswith("reported IC50, covalent")]
    warhead_reported = [
        row
        for row in rep_ic50
        if row["atp_annotated_screen_status"] == "warhead_flagged_exclude_pending_review"
    ]
    screen_surviving = [
        row
        for row in pairs
        if row["atp_annotated_screen_status"] == "screen_surviving_structure_level_only"
    ]
    return [
        ("candidate pairs", len(pairs), 2351),
        ("ATP-annotated reported-IC50 pairs", len(rep_ic50), 174),
        ("Morrison/Cheng-Prusoff-derived Ki pairs", len(derived_ki), 24),
        ("reported Ki with inferred ATP", len(inferred_ki), 1),
        ("covalent time-dependent row", len(covalent), 1),
        ("annotated endpoint total", len(rep_ic50) + len(derived_ki) + len(inferred_ki) + len(covalent), 200),
        ("warhead-flagged among reported-IC50", len(warhead_reported), 164),
        ("screen-surviving ATP-annotated IC50 candidates", len(screen_surviving), 10),
    ]


def build_coverage_report(pairs: list[dict[str, str]], counts_output: str) -> str:
    exact_matches, exact_blanks, disagreements = exact_class_join_audit(pairs)
    checks = frozen_denominator_checks(pairs)
    failed = [name for name, actual, expected in checks if actual != expected]

    annotated_endpoint = Counter()
    for row in pairs:
        if row["endpoint_origin"]:
            annotated_endpoint["ATP-annotated endpoint rows"] += 1
        elif row["doc_verified_atp_nM"]:
            annotated_endpoint["doc ATP noted, endpoint not in annotated denominator"] += 1
        else:
            annotated_endpoint["not ATP-annotated"] += 1

    lines = [
        "# Coverage Report",
        "",
        "Generated from `Data/00-egfr_capstone_data_package_v2/egfr_chembl37_wt_mutant_pairs_v3c.csv`.",
        "The table is organized for review only; no row is marked training-eligible.",
        "",
        "## Frozen Denominator Checks",
        "",
        "| Check | Actual | Expected | Status |",
        "|---|---:|---:|---|",
    ]
    for name, actual, expected in checks:
        status = "PASS" if actual == expected else "FAIL"
        lines.append(f"| {name} | {actual} | {expected} | {status} |")
    lines.extend(
        [
            "",
            f"Overall frozen denominator status: {'PASS' if not failed else 'FAIL: ' + ', '.join(failed)}.",
            "",
            "## Explicit WT Reference",
            "",
            "| ref_is_explicit_wt | Count |",
            "|---|---:|",
        ]
    )
    for value, count in value_counts(pairs, "ref_is_explicit_wt").most_common():
        lines.append(f"| {value} | {count} |")
    lines.append("")
    lines.extend(markdown_count_table("Robichaux Class", value_counts(pairs, "robichaux_class")))
    lines.extend(markdown_count_table("Endpoint Origin", value_counts(pairs, "endpoint_origin")))
    lines.extend(markdown_count_table("ATP Annotation Status", annotated_endpoint))
    lines.extend(markdown_count_table("doc_atp_uniformity", value_counts(pairs, "doc_atp_uniformity")))
    lines.extend(markdown_count_table("atp_arm_scope", value_counts(pairs, "atp_arm_scope")))
    lines.extend(markdown_count_table("Screen Status", value_counts(pairs, "atp_annotated_screen_status")))
    lines.extend(
        [
            "## Mutation-Class Join Audit",
            "",
            "Existing `robichaux_class` and `class_source` columns were carried unchanged, as required.",
            f"An exact join of `genotype` to `robichaux_mutation_classes.csv::mutation` matches {exact_matches} rows and leaves {exact_blanks} rows without an exact class.",
            "This is reported as provenance context rather than used to overwrite curated columns.",
            "",
            "| genotype | carried_robichaux_class | exact_join_robichaux_class | carried_class_source |",
            "|---|---|---|---|",
        ]
    )
    for row in disagreements[:25]:
        lines.append(
            "| {genotype} | {carried_robichaux_class} | {exact_join_robichaux_class} | {carried_class_source} |".format(
                **row
            )
        )
    if len(disagreements) > 25:
        lines.append(f"| ... | ... | ... | {len(disagreements) - 25} additional distinct disagreements |")
    lines.extend(
        [
            "",
            "## counts_check.py Output",
            "",
            "`counts_check.py` was run unchanged from the frozen package in an analysis work directory with read-only input copies named as the script expects.",
            "",
            "```text",
            counts_output.strip(),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def csv_shape(path: Path) -> str:
    fields, rows = read_csv(path)
    return f"{len(rows)} rows x {len(fields)} columns"


def build_supplement_audit() -> str:
    audit = {
        "README_new_data_2026-10-16.md": (
            "documentation",
            "not a data table",
            "Use as source of truth for endpoint, overlap, and caveats before any supplement integration.",
        ),
        "cross2014_supp_table1.csv": (
            "enzyme apparent IC50; cellular pEGFR IC50; viability IC50",
            "partly overlapping: AZ compounds/selected genotypes exist in frozen under aliases; Cross 2014 source itself is absent",
            "Verify ATP concentration from primary methods, reconcile aliases and genotypes, preserve censored <1 nM rows, and separate enzyme/cellular/viability endpoints.",
        ),
        "cross2014_supp_table1.pdf": (
            "source PDF for Cross 2014 supplement table",
            "supports the overlapping CSV above",
            "Use only for source verification; do not merge without extracting endpoint-specific rows and ATP-method provenance.",
        ),
        "robichaux2018_exon20_panel.csv": (
            "Ba/F3 viability IC50 aggregate exon20ins panel",
            "new source; some compound/genotype combinations exist in frozen, but Robichaux 2018 is absent",
            "Keep as viability, not enzyme potency; check per-variant figure values if needed because the table has N=6 exon20ins averages.",
        ),
        "robichaux2018_natmed_si.pdf": (
            "source PDF for Robichaux 2018 supplement",
            "supports the new viability CSV above",
            "Use only for source verification; avoid treating aggregate exon20ins averages as per-mutation enzyme measurements.",
        ),
        "yasuda2013_km_ki_panel.csv": (
            "Km[ATP] and reported gefitinib Ki enzyme kinetics",
            "new; no gefitinib Ki rows exist in frozen data",
            "Keep this lab's Km/Ki series separate; confirm Ki derivation/fit before comparing with direct Ki or IC50-derived Ki.",
        ),
        "jia2016_eai045_atp_x_genotype.csv": (
            "enzyme IC50 across ATP concentrations",
            "new relative to frozen EAI045 single-ATP Zhao rows",
            "Treat EAI045 as an allosteric ATP-noncompetitive mechanism control and account for conditions optimized at each ATP level.",
        ),
        "pubchem_ncgc_matched_panel.csv": (
            "enzyme AC50 dose-response panel",
            "mostly new by structure; gefitinib/erlotinib/staurosporine overlap frozen in different assays",
            "Deduplicate exact source rows, preserve Inactive/Inconclusive outcomes separately from numeric AC50, and reconcile PubChem CIDs to ChEMBL structures.",
        ),
    }
    lines = [
        "# Supplement Audit",
        "",
        "No supplement rows were merged into the frozen pair table.",
        "",
        "| File | Shape | Endpoint | README overlap status | Checks before adding |",
        "|---|---:|---|---|---|",
    ]
    for path in sorted(p for p in SUPPLEMENT.iterdir() if p.is_file()):
        endpoint, overlap, checks = audit.get(
            path.name,
            ("unknown", "not described in audit mapping", "Inspect README and source before use."),
        )
        shape = csv_shape(path) if path.suffix.lower() == ".csv" else "n/a"
        lines.append(f"| `{path.name}` | {shape} | {endpoint} | {overlap} | {checks} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ANALYSIS.mkdir(parents=True, exist_ok=True)

    before = data_checksums()
    write_checksums(ANALYSIS / "data_checksums_before.sha256", before)

    pair_fields, pairs = read_csv(PAIRS_FILE)
    if len(pairs) != 2351:
        raise RuntimeError(f"Expected 2351 candidate pairs, found {len(pairs)}")

    ready_fields, ready_rows = build_pairs_table(pairs, pair_fields)
    write_csv(ANALYSIS / "pairs_analysis_ready.csv", ready_fields, ready_rows)

    provenance_fields, provenance_rows = build_provenance(ready_rows)
    if len(provenance_rows) != len(ready_rows):
        raise RuntimeError("Provenance row count does not match pair table row count")
    missing_trace = [
        row
        for row in provenance_rows
        if not row["source_file"] or not row["document_id"] or not row["mut_activity_id"] or not row["ref_activity_id"]
    ]
    if missing_trace:
        raise RuntimeError(f"Found {len(missing_trace)} provenance rows without complete trace fields")
    write_csv(ANALYSIS / "provenance_manifest.csv", provenance_fields, provenance_rows)

    counts_output = run_counts_check()
    coverage = build_coverage_report(pairs, counts_output)
    (ANALYSIS / "coverage_report.md").write_text(coverage, encoding="utf-8")

    supplement_audit = build_supplement_audit()
    (ANALYSIS / "supplement_audit.md").write_text(supplement_audit, encoding="utf-8")

    after = data_checksums()
    write_checksums(ANALYSIS / "data_checksums_after.sha256", after)
    checksum_status = "PASS" if before == after else "FAIL"
    (ANALYSIS / "data_checksum_comparison.txt").write_text(
        f"Data checksum comparison: {checksum_status}\n"
        f"Files before: {len(before)}\n"
        f"Files after: {len(after)}\n",
        encoding="utf-8",
    )
    if before != after:
        raise RuntimeError("Data checksums changed during build")

    print("Wrote analysis/pairs_analysis_ready.csv")
    print("Wrote analysis/provenance_manifest.csv")
    print("Wrote analysis/coverage_report.md")
    print("Wrote analysis/supplement_audit.md")
    print("Wrote analysis/data_checksums_before.sha256")
    print("Wrote analysis/data_checksums_after.sha256")
    print("Wrote analysis/data_checksum_comparison.txt")
    print("Data checksum comparison: PASS")


if __name__ == "__main__":
    main()
