#!/usr/bin/env python3
"""Non-destructive integration review for the EGFR acquisition files.

This script intentionally uses only the Python standard library. It reads the
downloaded inputs and existing Data/ tables, writes derived audit artifacts under
integration_review/, and never edits source data.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "integration_review"
INPUT_DIR = ROOT / "Unsure_of_what_its_for"
DATA_DIR = ROOT / "Data"

INPUT_FILES = [
    INPUT_DIR / "final_activities.tsv",
    INPUT_DIR / "matched_pairs.tsv",
    INPUT_DIR / "kinetic_anchors.tsv",
    INPUT_DIR / "literature_notes.md",
    INPUT_DIR / "README-1.md",
]

EXPECTED = {
    "final_activities.tsv": {
        "rows": 2899,
        "columns": [
            "document_chembl_id",
            "assay_chembl_id",
            "molecule_chembl_id",
            "molecule_pref_name",
            "standard_type",
            "standard_relation",
            "standard_value",
            "standard_units",
            "pchembl_value",
            "data_validity_comment",
            "genotype_mentions",
            "atp_condition_in_desc",
            "doc_has_wt_stated_row",
            "package_inventory_status",
            "assay_description",
            "assay_target_chembl_id",
            "assay_method_flag",
        ],
    },
    "matched_pairs.tsv": {
        "rows": 917,
        "columns": [
            "document_chembl_id",
            "molecule_chembl_id",
            "standard_type",
            "genotype_mentions",
            "mut_assay_chembl_id",
            "mut_relation",
            "mut_standard_value",
            "mut_standard_units",
            "mut_data_validity",
            "mut_atp_condition",
            "mut_assay_method_flag",
            "wt_assay_chembl_id",
            "wt_relation",
            "wt_standard_value",
            "wt_standard_units",
            "wt_data_validity",
            "wt_atp_condition",
            "wt_assay_method_flag",
            "conditions_comparability",
            "pairing_note",
        ],
    },
    "kinetic_anchors.tsv": {
        "rows": 44,
        "columns": [
            "paper",
            "genotype",
            "parameter",
            "value",
            "value_error",
            "units",
            "assay_method",
            "conditions",
            "source_table",
            "source_url",
            "row_context",
        ],
    },
}

CANON_ALIASES = {
    "compound": [
        "molecule_chembl_id",
        "compound_chembl_id",
        "compound_id",
        "molecule_id",
        "chembl_id",
        "cid",
        "pubchem_cid",
        "compound",
        "molecule",
        "drug",
        "inhibitor",
        "name",
        "molecule_pref_name",
    ],
    "paper": [
        "document_chembl_id",
        "doc_chembl_id",
        "chembl_doc_id",
        "doc_id",
        "document_id",
        "document",
        "paper",
        "source_paper",
        "reference",
        "source_document",
        "publication",
        "doi",
    ],
    "assay": [
        "assay_chembl_id",
        "assay_id",
        "assay",
        "aid",
        "pubchem_aid",
        "assay_name",
        "assay_description",
    ],
    "genotype": [
        "genotype_mentions",
        "genotype",
        "mutation",
        "mutant",
        "variant",
        "mutation_class",
        "target_genotype",
        "egfr_variant",
    ],
    "endpoint": [
        "standard_type",
        "endpoint",
        "activity_type",
        "type",
        "parameter",
        "measurement",
        "metric",
        "assay_endpoint",
    ],
    "relation": [
        "standard_relation",
        "relation",
        "operator",
        "qualifier",
        "activity_relation",
        "rel",
    ],
    "value": [
        "standard_value",
        "value",
        "activity_value",
        "ic50",
        "ic50_nm",
        "ki",
        "kd",
        "ac50",
        "pchembl_value",
    ],
    "units": [
        "standard_units",
        "units",
        "unit",
        "activity_units",
        "value_units",
    ],
    "condition": [
        "conditions",
        "condition",
        "atp",
        "atp_condition",
        "atp_condition_in_desc",
        "assay_method",
        "method",
        "substrate",
        "buffer",
        "doc_verified_atp_nm",
        "doc_atp_source",
        "doc_atp_uniformity",
        "atp_arm_scope",
    ],
}

EXACT_FIELDS = ["compound", "paper", "assay", "genotype", "endpoint", "relation", "value", "units"]
PARTIAL_COMBOS = [
    ("compound", "paper", "assay", "endpoint", "value", "units"),
    ("compound", "paper", "endpoint", "relation", "value", "units"),
    ("compound", "paper", "genotype", "endpoint", "value", "units"),
    ("compound", "paper", "endpoint", "value", "units"),
    ("compound", "paper", "assay", "endpoint"),
    ("compound", "paper", "genotype", "endpoint"),
    ("compound", "assay", "endpoint", "value", "units"),
]


@dataclass
class Table:
    path: Path
    relpath: str
    delimiter: str
    header: list[str]
    rows: list[dict[str, str]]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="", encoding="utf-8-sig", errors="replace")
    return path.open("r", newline="", encoding="utf-8-sig", errors="replace")


def detect_delimiter(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".tsv") or name.endswith(".tsv.gz"):
        return "\t"
    return ","


def read_table(path: Path) -> Table:
    delimiter = detect_delimiter(path)
    with open_text(path) as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        header = list(reader.fieldnames or [])
        rows = [{k: (v if v is not None else "") for k, v in row.items()} for row in reader]
    return Table(path, path.relative_to(ROOT).as_posix(), delimiter, header, rows)


def write_rows(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str] | None = None, delimiter: str = "\t") -> None:
    rows = list(rows)
    if fieldnames is None:
        seen = []
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.append(key)
        fieldnames = seen
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def norm_text(value: object) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"\s+", " ", text.strip())
    return text.lower()


def norm_value(value: object) -> str:
    text = norm_text(value)
    if text == "":
        return ""
    try:
        return str(Decimal(text).normalize())
    except (InvalidOperation, ValueError):
        return text


def norm_field(field: str, value: object) -> str:
    if field == "value":
        return norm_value(value)
    return norm_text(value)


def matching_columns(header: list[str], canon: str) -> list[str]:
    lowered = {h.lower(): h for h in header}
    exact = [lowered[a] for a in CANON_ALIASES[canon] if a in lowered]
    if exact:
        return exact
    matches = []
    for h in header:
        hl = h.lower()
        tokens = set(re.split(r"[^a-z0-9]+", hl))
        for alias in CANON_ALIASES[canon]:
            if len(alias) <= 4 and alias in tokens:
                matches.append(h)
                break
            if len(alias) > 4 and alias in hl:
                matches.append(h)
                break
    return matches


def first_value(row: dict[str, str], columns: list[str]) -> str:
    for col in columns:
        value = row.get(col, "")
        if str(value).strip():
            return str(value)
    return ""


def canonicalize(row: dict[str, str], header: list[str]) -> dict[str, str]:
    mapped = {}
    for field in EXACT_FIELDS:
        mapped[field] = first_value(row, matching_columns(header, field))
    return mapped


def key_for(mapped: dict[str, str], fields: Iterable[str]) -> tuple[str, ...] | None:
    values = [norm_field(field, mapped.get(field, "")) for field in fields]
    if any(v == "" for v in values):
        return None
    return tuple(values)


def source_rows(table: Table) -> list[dict[str, str]]:
    out = []
    for idx, row in enumerate(table.rows, start=2):
        new = {"__source_file": table.path.name, "__source_row_number": idx}
        new.update(row)
        out.append(new)
    return out


def table_files_under_data() -> list[Path]:
    files = []
    for path in DATA_DIR.rglob("*"):
        if not path.is_file():
            continue
        lower = path.name.lower()
        if lower.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz")):
            files.append(path)
    return sorted(files)


def schema_and_counts(tables: dict[str, Table]) -> list[dict[str, object]]:
    rows = []
    for name, spec in EXPECTED.items():
        table = tables[name]
        actual_cols = table.header
        expected_cols = spec["columns"]
        rows.append(
            {
                "file": name,
                "expected_rows": spec["rows"],
                "actual_rows": len(table.rows),
                "row_count_status": "OK" if len(table.rows) == spec["rows"] else "MISMATCH",
                "expected_columns": json.dumps(expected_cols),
                "actual_columns": json.dumps(actual_cols),
                "schema_status": "OK" if actual_cols == expected_cols else "MISMATCH",
                "missing_expected_columns": json.dumps([c for c in expected_cols if c not in actual_cols]),
                "unexpected_columns": json.dumps([c for c in actual_cols if c not in expected_cols]),
            }
        )
    return rows


def data_inventory(existing_tables: list[Table]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    table_rows = []
    field_rows = []
    doc_rows = []
    for table in existing_tables:
        field_matches = {canon: matching_columns(table.header, canon) for canon in CANON_ALIASES}
        candidate_plausibility = []
        lower_name = table.path.name.lower()
        if len(table.rows) == 2351:
            candidate_plausibility.append("row_count_2351")
        if "pair" in lower_name or "candidate" in lower_name:
            candidate_plausibility.append("name_suggests_pairs_or_candidates")
        table_rows.append(
            {
                "file": table.relpath,
                "rows": len(table.rows),
                "columns": len(table.header),
                "candidate_2351_plausibility": "; ".join(candidate_plausibility),
                "compound_fields": "; ".join(field_matches["compound"]),
                "paper_fields": "; ".join(field_matches["paper"]),
                "assay_fields": "; ".join(field_matches["assay"]),
                "genotype_fields": "; ".join(field_matches["genotype"]),
                "endpoint_fields": "; ".join(field_matches["endpoint"]),
                "units_fields": "; ".join(field_matches["units"]),
                "condition_fields": "; ".join(field_matches["condition"]),
                "all_columns": json.dumps(table.header),
            }
        )
        for canon, cols in field_matches.items():
            field_rows.append({"file": table.relpath, "field_group": canon, "matching_columns": "; ".join(cols)})
        doc_cols = field_matches["paper"]
        for col in doc_cols:
            counts = Counter(str(row.get(col, "")).strip() for row in table.rows if str(row.get(col, "")).strip())
            for doc_id, count in sorted(counts.items()):
                doc_rows.append({"file": table.relpath, "document_field": col, "document_id": doc_id, "row_count": count})
    return table_rows, field_rows, doc_rows


def overlap_reports(final_table: Table, existing_tables: list[Table]):
    final_rows = source_rows(final_table)
    final_docs = Counter(row["document_chembl_id"] for row in final_rows if row.get("document_chembl_id"))
    final_compounds = Counter(row["molecule_chembl_id"] for row in final_rows if row.get("molecule_chembl_id"))

    doc_index = defaultdict(list)
    compound_index = defaultdict(list)
    exact_index = defaultdict(list)
    partial_indexes = {combo: defaultdict(list) for combo in PARTIAL_COMBOS}

    for table in existing_tables:
        map_cols = {field: matching_columns(table.header, field) for field in EXACT_FIELDS}
        for idx, row in enumerate(table.rows, start=2):
            mapped = {field: first_value(row, map_cols[field]) for field in EXACT_FIELDS}
            mapped["__existing_file"] = table.relpath
            mapped["__existing_row_number"] = str(idx)
            for doc_col in map_cols["paper"]:
                doc = str(row.get(doc_col, "")).strip()
                if doc:
                    doc_index[norm_text(doc)].append((table.relpath, doc_col, idx))
            for compound_col in map_cols["compound"]:
                cmpd = str(row.get(compound_col, "")).strip()
                if cmpd:
                    compound_index[norm_text(cmpd)].append((table.relpath, compound_col, idx))
            exact_key = key_for(mapped, EXACT_FIELDS)
            if exact_key:
                exact_index[exact_key].append(mapped.copy())
            for combo in PARTIAL_COMBOS:
                key = key_for(mapped, combo)
                if key:
                    partial_indexes[combo][key].append(mapped.copy())

    document_overlap = []
    for doc_id, acquired_count in sorted(final_docs.items()):
        hits = doc_index.get(norm_text(doc_id), [])
        files = Counter(h[0] for h in hits)
        document_overlap.append(
            {
                "document_chembl_id": doc_id,
                "acquired_activity_rows": acquired_count,
                "existing_matching_rows": len(hits),
                "existing_files": json.dumps(dict(sorted(files.items()))),
                "overlap_status": "present_in_existing_inventory" if hits else "not_found_in_existing_inventory",
            }
        )

    compound_overlap = []
    for cmpd, acquired_count in sorted(final_compounds.items()):
        hits = compound_index.get(norm_text(cmpd), [])
        files = Counter(h[0] for h in hits)
        compound_overlap.append(
            {
                "molecule_chembl_id": cmpd,
                "acquired_activity_rows": acquired_count,
                "existing_matching_rows": len(hits),
                "existing_files": json.dumps(dict(sorted(files.items()))),
                "overlap_status": "present_in_existing_inventory" if hits else "not_found_in_existing_inventory",
            }
        )

    exact_matches = []
    partial_matches = []
    unresolved = []
    acquired_exact_rows = set()
    acquired_partial_rows = set()

    for row in final_rows:
        mapped = canonicalize(row, final_table.header)
        exact_key = key_for(mapped, EXACT_FIELDS)
        acquired_ref = f"{row['__source_file']}:{row['__source_row_number']}"
        if exact_key and exact_key in exact_index:
            hits = exact_index[exact_key]
            acquired_exact_rows.add(acquired_ref)
            for hit in hits:
                exact_matches.append(match_row("exact_all_shared_fields", EXACT_FIELDS, row, mapped, hit, len(hits)))
            continue

        found_partial = False
        for combo in PARTIAL_COMBOS:
            key = key_for(mapped, combo)
            if not key:
                continue
            hits = partial_indexes[combo].get(key, [])
            if not hits:
                continue
            found_partial = True
            acquired_partial_rows.add(acquired_ref)
            status = "ambiguous_partial" if len(hits) > 1 else "partial"
            for hit in hits:
                partial_matches.append(match_row(status, combo, row, mapped, hit, len(hits)))
        if not found_partial:
            missing = [field for field in EXACT_FIELDS if not norm_field(field, mapped.get(field, ""))]
            unresolved.append(
                {
                    "area": "activity_overlap",
                    "source_ref": acquired_ref,
                    "reason": "no exact or partial record-level match found; missing identifiers remain unknown, not new",
                    "missing_comparison_fields": "; ".join(missing),
                }
            )

    return document_overlap, compound_overlap, exact_matches, partial_matches, unresolved


def match_row(match_type: str, fields: Iterable[str], acquired_row: dict[str, str], acquired_mapped: dict[str, str], hit: dict[str, str], match_count: int) -> dict[str, object]:
    out = {
        "match_type": match_type,
        "matched_fields": "; ".join(fields),
        "match_count_for_key": match_count,
        "acquired_source_file": acquired_row["__source_file"],
        "acquired_source_row_number": acquired_row["__source_row_number"],
        "existing_file": hit["__existing_file"],
        "existing_row_number": hit["__existing_row_number"],
    }
    for field in EXACT_FIELDS:
        out[f"acquired_{field}"] = acquired_mapped.get(field, "")
        out[f"existing_{field}"] = hit.get(field, "")
    return out


def pair_audit(final_table: Table, pairs_table: Table):
    activity_by_key = defaultdict(list)
    activity_by_assay = defaultdict(list)
    for row in source_rows(final_table):
        key = (row.get("document_chembl_id", ""), row.get("molecule_chembl_id", ""), row.get("assay_chembl_id", ""), row.get("standard_type", ""))
        activity_by_key[key].append(row)
        activity_by_assay[(row.get("document_chembl_id", ""), row.get("assay_chembl_id", ""), row.get("standard_type", ""))].append(row)

    arm_rows = []
    condition_rows = []
    status_counts = Counter()
    unresolved = []
    compare_fields = [
        ("standard_units", "mut_standard_units", "wt_standard_units"),
        ("relation", "mut_relation", "wt_relation"),
        ("atp_condition", "mut_atp_condition", "wt_atp_condition"),
        ("assay_method_flag", "mut_assay_method_flag", "wt_assay_method_flag"),
        ("data_validity", "mut_data_validity", "wt_data_validity"),
    ]

    for pair_idx, pair in enumerate(source_rows(pairs_table), start=1):
        mut_key = (pair["document_chembl_id"], pair["molecule_chembl_id"], pair["mut_assay_chembl_id"], pair["standard_type"])
        wt_key = (pair["document_chembl_id"], pair["molecule_chembl_id"], pair["wt_assay_chembl_id"], pair["standard_type"])
        mut_hits = activity_by_key.get(mut_key, [])
        wt_hits = activity_by_key.get(wt_key, [])
        if len(mut_hits) != 1:
            unresolved.append({"area": "pair_arm_metadata", "source_ref": f"matched_pairs.tsv:{pair['__source_row_number']}", "reason": f"mutant arm activity lookup returned {len(mut_hits)} rows", "missing_comparison_fields": ""})
        if len(wt_hits) != 1:
            unresolved.append({"area": "pair_arm_metadata", "source_ref": f"matched_pairs.tsv:{pair['__source_row_number']}", "reason": f"WT arm activity lookup returned {len(wt_hits)} rows", "missing_comparison_fields": ""})
        mut = mut_hits[0] if len(mut_hits) == 1 else {}
        wt = wt_hits[0] if len(wt_hits) == 1 else {}
        arm = dict(pair)
        for prefix, hit in [("mut_activity", mut), ("wt_activity", wt)]:
            for col in [
                "__source_row_number",
                "assay_description",
                "genotype_mentions",
                "standard_relation",
                "standard_value",
                "standard_units",
                "data_validity_comment",
                "atp_condition_in_desc",
                "assay_method_flag",
                "assay_target_chembl_id",
            ]:
                arm[f"{prefix}_{col}"] = hit.get(col, "") if hit else ""
        arm_rows.append(arm)

        for label, mut_col, wt_col in compare_fields:
            mut_val = pair.get(mut_col, "")
            wt_val = pair.get(wt_col, "")
            status = condition_status(label, mut_val, wt_val)
            status_counts[(label, status)] += 1
            condition_rows.append(
                {
                    "pair_source_row_number": pair["__source_row_number"],
                    "document_chembl_id": pair["document_chembl_id"],
                    "molecule_chembl_id": pair["molecule_chembl_id"],
                    "standard_type": pair["standard_type"],
                    "genotype_mentions": pair["genotype_mentions"],
                    "field": label,
                    "mut_value": mut_val,
                    "wt_value": wt_val,
                    "status": status,
                    "note": "recorded field agreement only; does not prove full experimental comparability",
                }
            )

    summary = [
        {"field": field, "status": status, "pair_count": count}
        for (field, status), count in sorted(status_counts.items())
    ]
    return arm_rows, condition_rows, summary, unresolved


def condition_status(field: str, left: str, right: str) -> str:
    left_n = norm_text(left)
    right_n = norm_text(right)
    if not left_n and not right_n:
        return "missing_both"
    if not left_n or not right_n:
        return "missing_one_arm"
    if left_n == right_n:
        return "recorded_agreement"
    return "recorded_disagreement"


def classify_anchor(row_context: str) -> str:
    text = norm_text(row_context)
    if "kinetic_parameter" in text:
        return "kinetic_measurement"
    if "potency assay" in text:
        return "potency_assay_condition"
    if "mechanism experiment" in text:
        return "mechanism_experiment_condition"
    if "assay_condition" in text:
        return "assay_condition_other"
    return "unclassified"


def anchor_doc_id(paper: str) -> str:
    p = norm_text(paper)
    if "chang 2012" in p:
        return "CHEMBL2029259"
    if "pteridinone 2013" in p:
        return "CHEMBL2434822"
    if "jang 2017" in p or "chembl4382192" in p:
        return "CHEMBL4382192"
    if "ast1306" in p:
        return "CHEMBL5661981"
    return ""


def genotype_tokens(text: str) -> set[str]:
    t = text.upper().replace("/", "+")
    tokens = set(re.findall(r"[A-Z]\d+[A-Z]|EX19DEL|DEL\(?746-750\)?|WT", t))
    if "WILD" in t:
        tokens.add("WT")
    if "DEL746-750" in t or "DEL(746-750)" in t:
        tokens.add("EX19DEL")
    return tokens


def genotype_supported(anchor_genotype: str, activity_genotype: str) -> bool:
    activity_n = norm_text(activity_genotype)
    if not activity_n or activity_n == "unspecified":
        return False
    anchor_tokens = genotype_tokens(anchor_genotype)
    activity_tokens = genotype_tokens(activity_genotype)
    return bool(anchor_tokens and activity_tokens and activity_tokens.issubset(anchor_tokens))


def method_supported(anchor_method: str, activity: dict[str, str]) -> bool:
    haystack = norm_text(" ".join([activity.get("assay_description", ""), activity.get("assay_method_flag", "")]))
    method = norm_text(anchor_method)
    terms = []
    if "egfr:" in method and "adp-glo" in method:
        terms = ["adp-glo", "adp glo"]
    elif "z'-lyte" in method or "z-lyte" in method:
        terms = ["z'-lyte", "z-lyte", "z lyte"]
    elif "adp-glo" in method:
        terms = ["adp-glo", "adp glo"]
    elif "elisa" in method:
        terms = ["elisa"]
    elif "caliper" in method or "mobility" in method:
        terms = ["caliper", "mobility"]
    if not terms:
        return False
    return any(term in haystack for term in terms)


def kinetic_anchor_audit(anchors_table: Table, final_table: Table):
    activities = source_rows(final_table)
    index_rows = []
    link_rows = []
    unresolved = []
    for anchor in source_rows(anchors_table):
        category = classify_anchor(anchor.get("row_context", ""))
        doc_id = anchor_doc_id(anchor.get("paper", ""))
        index_rows.append(
            {
                "anchor_source_row_number": anchor["__source_row_number"],
                "paper": anchor.get("paper", ""),
                "source_table": anchor.get("source_table", ""),
                "genotype": anchor.get("genotype", ""),
                "parameter": anchor.get("parameter", ""),
                "row_context": anchor.get("row_context", ""),
                "anchor_category": category,
                "mapped_document_chembl_id_if_available": doc_id,
            }
        )
        if category != "potency_assay_condition":
            unresolved.append(
                {
                    "area": "kinetic_anchor_linking",
                    "source_ref": f"kinetic_anchors.tsv:{anchor['__source_row_number']}",
                    "reason": "not linked to activity records because row is not a potency-assay condition for the activity table",
                    "missing_comparison_fields": "paper/genotype/assay evidence insufficient for row-level activity attachment",
                }
            )
            continue
        if not doc_id:
            unresolved.append(
                {
                    "area": "kinetic_anchor_linking",
                    "source_ref": f"kinetic_anchors.tsv:{anchor['__source_row_number']}",
                    "reason": "no unambiguous ChEMBL document mapping for anchor paper",
                    "missing_comparison_fields": "document_chembl_id",
                }
            )
            continue
        matched = 0
        ambiguous_doc_genotype = 0
        for activity in activities:
            if activity.get("document_chembl_id") != doc_id:
                continue
            if not genotype_supported(anchor.get("genotype", ""), activity.get("genotype_mentions", "")):
                continue
            ambiguous_doc_genotype += 1
            if not method_supported(anchor.get("assay_method", ""), activity):
                continue
            matched += 1
            link_rows.append(
                {
                    "anchor_source_row_number": anchor["__source_row_number"],
                    "anchor_category": category,
                    "paper": anchor.get("paper", ""),
                    "source_table": anchor.get("source_table", ""),
                    "anchor_genotype": anchor.get("genotype", ""),
                    "parameter": anchor.get("parameter", ""),
                    "anchor_value": anchor.get("value", ""),
                    "anchor_units": anchor.get("units", ""),
                    "document_chembl_id": doc_id,
                    "activity_source_row_number": activity["__source_row_number"],
                    "activity_assay_chembl_id": activity.get("assay_chembl_id", ""),
                    "activity_genotype_mentions": activity.get("genotype_mentions", ""),
                    "activity_standard_type": activity.get("standard_type", ""),
                    "activity_assay_description": activity.get("assay_description", ""),
                    "link_basis": "same mapped paper/document, genotype supported, and assay-method evidence present; still condition-level only",
                }
            )
        if matched == 0:
            unresolved.append(
                {
                    "area": "kinetic_anchor_linking",
                    "source_ref": f"kinetic_anchors.tsv:{anchor['__source_row_number']}",
                    "reason": f"no activity rows met document+genotype+assay-method evidence; document+genotype candidates={ambiguous_doc_genotype}",
                    "missing_comparison_fields": "assay evidence" if ambiguous_doc_genotype else "genotype or assay evidence",
                }
            )
    return index_rows, link_rows, unresolved


def checksum_rows(stage: str) -> list[dict[str, str]]:
    return [
        {"stage": stage, "file": path.relative_to(ROOT).as_posix(), "sha256": sha256(path), "bytes": str(path.stat().st_size)}
        for path in INPUT_FILES
    ]


def write_summary(
    initial_checksums,
    final_checksums,
    schema_rows,
    table_inventory,
    document_overlap,
    compound_overlap,
    exact_matches,
    partial_matches,
    pair_condition_summary,
    anchor_index,
    anchor_links,
    unresolved,
):
    unchanged = all(before["sha256"] == after["sha256"] for before, after in zip(initial_checksums, final_checksums))
    candidate_tables = [r for r in table_inventory if "row_count_2351" in str(r.get("candidate_2351_plausibility", ""))]
    plausible_candidate_tables = [r for r in table_inventory if str(r.get("candidate_2351_plausibility", ""))]
    exact_acquired = len({(r["acquired_source_file"], r["acquired_source_row_number"]) for r in exact_matches})
    partial_acquired = len({(r["acquired_source_file"], r["acquired_source_row_number"]) for r in partial_matches})
    doc_present = sum(1 for r in document_overlap if r["overlap_status"] == "present_in_existing_inventory")
    cmp_present = sum(1 for r in compound_overlap if r["overlap_status"] == "present_in_existing_inventory")
    anchor_counts = Counter(r["anchor_category"] for r in anchor_index)
    outputs = [
        "input_checksums_initial.tsv",
        "input_checksums_final.tsv",
        "input_checksum_verification.tsv",
        "input_schema_counts.tsv",
        "working_final_activities.tsv",
        "working_matched_pairs.tsv",
        "working_kinetic_anchors.tsv",
        "data_table_inventory.tsv",
        "field_inventory.tsv",
        "existing_document_id_inventory.tsv",
        "document_overlap.tsv",
        "compound_overlap.tsv",
        "record_exact_matches.tsv",
        "record_partial_ambiguous_matches.tsv",
        "matched_pair_arm_audit.tsv",
        "matched_pair_condition_status_by_pair.tsv",
        "matched_pair_condition_status.tsv",
        "kinetic_anchor_index.tsv",
        "kinetic_anchor_candidate_links.tsv",
        "unresolved_joins.tsv",
        "SUMMARY.md",
    ]
    lines = []
    lines.append("# Integration Review Summary")
    lines.append("")
    lines.append("Run scope: non-destructive audit only. No source data, package code, `PLAN.md`, or downloaded input files were edited; no model fitting or training-data replacement was performed.")
    lines.append("")
    lines.append("## Input Validation")
    for row in schema_rows:
        lines.append(f"- `{row['file']}`: {row['actual_rows']} rows, schema `{row['schema_status']}`, row count `{row['row_count_status']}` (expected {row['expected_rows']}).")
    lines.append(f"- Input checksum verification after the run: {'UNCHANGED' if unchanged else 'CHANGED - investigate before using outputs'}.")
    lines.append("")
    lines.append("## Existing Data Discovery")
    if candidate_tables:
        for row in candidate_tables:
            lines.append(f"- 2,351-candidate count table: `{row['file']}` with {row['rows']} rows.")
    else:
        lines.append("- No table with exactly 2,351 rows was found under `Data/`.")
    if len(plausible_candidate_tables) > 1:
        lines.append("- Ambiguity: multiple pair/candidate-plausible tables were found; see `data_table_inventory.tsv` for separate analysis.")
    else:
        lines.append("- No additional 2,351-row ambiguity was detected by row count; pair-like filenames are still inventoried separately.")
    lines.append("")
    lines.append("## Activity Overlap")
    lines.append(f"- Document-level overlap: {doc_present} of {len(document_overlap)} acquired ChEMBL documents appear in existing document fields.")
    lines.append(f"- Compound-level overlap: {cmp_present} of {len(compound_overlap)} acquired molecule IDs appear in existing compound fields.")
    lines.append(f"- Record-level exact matches: {len(exact_matches)} match rows covering {exact_acquired} acquired rows.")
    lines.append(f"- Record-level partial/ambiguous matches: {len(partial_matches)} match rows covering {partial_acquired} acquired rows.")
    lines.append("- Missing IDs were treated as unknown, not as evidence of novelty; same paper alone or same compound alone was not used as duplicate evidence.")
    lines.append("")
    lines.append("## WT-Mutant Pair Audit")
    for row in pair_condition_summary:
        lines.append(f"- `{row['field']}` `{row['status']}`: {row['pair_count']} pairs.")
    lines.append("- Recorded agreement is only a field-level observation. Matching recorded fields do not prove full experimental comparability, and missing ATP on both arms is reported as missing, not a match.")
    lines.append("")
    lines.append("## Kinetic Anchors")
    for category, count in sorted(anchor_counts.items()):
        lines.append(f"- `{category}`: {count} rows.")
    lines.append(f"- Candidate condition links to activity records: {len(anchor_links)} rows, limited to mapped paper/document plus genotype plus assay-method evidence.")
    lines.append("- Kinetic parameters and mechanism-experiment conditions were not broadcast onto activity records; unresolved links remain in `unresolved_joins.tsv`.")
    lines.append("")
    lines.append("## Unresolved Joins")
    lines.append(f"- Total unresolved join/audit notes: {len(unresolved)}.")
    unresolved_by_area = Counter(r["area"] for r in unresolved)
    for area, count in sorted(unresolved_by_area.items()):
        lines.append(f"- `{area}`: {count}.")
    lines.append("")
    lines.append("## Output Files")
    for name in outputs:
        lines.append(f"- `{name}`")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(exist_ok=True)

    initial = checksum_rows("initial")
    write_rows(OUT / "input_checksums_initial.tsv", initial)

    downloaded_tables = {path.name: read_table(path) for path in INPUT_FILES if path.suffix in {".tsv", ".csv"}}
    write_rows(OUT / "input_schema_counts.tsv", schema_and_counts(downloaded_tables))

    write_rows(OUT / "working_final_activities.tsv", source_rows(downloaded_tables["final_activities.tsv"]))
    write_rows(OUT / "working_matched_pairs.tsv", source_rows(downloaded_tables["matched_pairs.tsv"]))
    write_rows(OUT / "working_kinetic_anchors.tsv", source_rows(downloaded_tables["kinetic_anchors.tsv"]))

    existing_tables = [read_table(path) for path in table_files_under_data()]
    table_inv, field_inv, doc_inv = data_inventory(existing_tables)
    write_rows(OUT / "data_table_inventory.tsv", table_inv)
    write_rows(OUT / "field_inventory.tsv", field_inv)
    write_rows(OUT / "existing_document_id_inventory.tsv", doc_inv)

    doc_overlap, cmp_overlap, exact_matches, partial_matches, unresolved = overlap_reports(downloaded_tables["final_activities.tsv"], existing_tables)
    write_rows(OUT / "document_overlap.tsv", doc_overlap)
    write_rows(OUT / "compound_overlap.tsv", cmp_overlap)
    write_rows(OUT / "record_exact_matches.tsv", exact_matches)
    write_rows(OUT / "record_partial_ambiguous_matches.tsv", partial_matches)

    pair_arm, pair_condition_by_pair, pair_condition_summary, pair_unresolved = pair_audit(downloaded_tables["final_activities.tsv"], downloaded_tables["matched_pairs.tsv"])
    unresolved.extend(pair_unresolved)
    write_rows(OUT / "matched_pair_arm_audit.tsv", pair_arm)
    write_rows(OUT / "matched_pair_condition_status_by_pair.tsv", pair_condition_by_pair)
    write_rows(OUT / "matched_pair_condition_status.tsv", pair_condition_summary)

    anchor_index, anchor_links, anchor_unresolved = kinetic_anchor_audit(downloaded_tables["kinetic_anchors.tsv"], downloaded_tables["final_activities.tsv"])
    unresolved.extend(anchor_unresolved)
    write_rows(OUT / "kinetic_anchor_index.tsv", anchor_index)
    write_rows(
        OUT / "kinetic_anchor_candidate_links.tsv",
        anchor_links,
        fieldnames=[
            "anchor_source_row_number",
            "anchor_category",
            "paper",
            "source_table",
            "anchor_genotype",
            "parameter",
            "anchor_value",
            "anchor_units",
            "document_chembl_id",
            "activity_source_row_number",
            "activity_assay_chembl_id",
            "activity_genotype_mentions",
            "activity_standard_type",
            "activity_assay_description",
            "link_basis",
        ],
    )
    write_rows(OUT / "unresolved_joins.tsv", unresolved)

    final = checksum_rows("final")
    write_rows(OUT / "input_checksums_final.tsv", final)
    verify = []
    for before, after in zip(initial, final):
        verify.append(
            {
                "file": before["file"],
                "initial_sha256": before["sha256"],
                "final_sha256": after["sha256"],
                "status": "UNCHANGED" if before["sha256"] == after["sha256"] else "CHANGED",
            }
        )
    write_rows(OUT / "input_checksum_verification.tsv", verify)

    write_summary(
        initial,
        final,
        schema_and_counts(downloaded_tables),
        table_inv,
        doc_overlap,
        cmp_overlap,
        exact_matches,
        partial_matches,
        pair_condition_summary,
        anchor_index,
        anchor_links,
        unresolved,
    )


if __name__ == "__main__":
    main()
