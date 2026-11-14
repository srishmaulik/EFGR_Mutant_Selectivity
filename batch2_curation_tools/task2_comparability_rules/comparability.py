#!/usr/bin/env python3
"""comparability.py - comparability rules engine for assay-record pairs.

Given two assay records in the audit schema (mechanism_evidence.csv columns),
return COMPARABLE, UNCERTAIN or NOT_COMPARABLE with machine-readable reason
codes. Every code is documented in rules.md with the manual check and source
it traces to. A rule with no justification does not ship.

Record schema (batch-1 audit CSV):
  record_id, record_kind, compound_name, exact_genotype, assay_system,
  endpoint, relation, value, units, ATP_concentration, ATP_Km,
  preincubation_or_exposure, source_url, figure_table_page, extraction_note

Design rules from the batch-2 plan, with the fail-safe semantics added in the
correction round:

  - A difference in mechanism (e.g. covalent vs allosteric) never excludes a
    pair by itself. Mechanism is reported as an informational note only.
  - MISSING metadata yields UNCERTAIN, never NOT_COMPARABLE: a field that is
    not reported means we cannot tell, not that the records differ. Only an
    EXPLICIT difference (both sides stated, values disagree) or an EXPLICIT
    grouped/censored/qualitative record can exclude.
  - A single-arm record with no value yields UNCERTAIN, never a free pass:
    no number, no quantitative verdict. A numeric value with NO relation
    ('=', '<', ...) is also UNCERTAIN: we cannot confirm it is a point
    estimate. NaN, inf and non-positive concentrations are unreadable and
    treated as missing, never silently accepted.
  - Enzymatic pairs need ATP context: if both records are purified-enzyme
    measurements and ATP is missing or differs, the verdict is UNCERTAIN
    (U_ATP_CONTEXT_UNRESOLVED). The engine never says COMPARABLE over
    unchecked ATP context. Cellular ATP is intracellular/uncontrolled by
    design and is not checked.
  - Genotypes must be stated on both records; missing genotype is UNCERTAIN.
    Differing genotypes do not exclude (selectivity comparisons are the
    point of the audit). For cellular pairs, the same named cell line is NOT
    proof of an isogenic background: without explicit evidence the pair is
    UNCERTAIN (U_BACKGROUND_EVIDENCE_MISSING).
  - Units in the same dimension (nM/uM/mM) are converted before comparison;
    a convertible unit difference is an informational note, never an
    exclusion. Only genuinely different dimensions exclude.
  - Genotype comparison recognizes order and separator variants of the same
    compound mutation; it never rewrites spellings or guesses alleles.
    Parentheticals containing digits are allele information and are kept;
    digit-free parentheticals are annotation and are dropped.

CLI:
  python comparability.py --a record_a.csv --b record_b.csv
Each file is a one-row CSV in the audit schema (header required).
Prints JSON with verdict and reason codes.
"""

import argparse
import csv
import json
import math
import re
import sys

VERDICT_COMPARABLE = "COMPARABLE"
VERDICT_UNCERTAIN = "UNCERTAIN"
VERDICT_NOT_COMPARABLE = "NOT_COMPARABLE"

# Reason codes (each is justified in rules.md):
NC_DIFFERENT_COMPOUND = "NC_DIFFERENT_COMPOUND"
NC_DIFFERENT_ENDPOINT = "NC_DIFFERENT_ENDPOINT"
NC_DIFFERENT_ASSAY_SYSTEM = "NC_DIFFERENT_ASSAY_SYSTEM"
NC_DIFFERENT_UNITS = "NC_DIFFERENT_UNITS"
NC_CENSORED_OR_NONNUMERIC = "NC_CENSORED_OR_NONNUMERIC"
NC_GROUPED_RECORD = "NC_GROUPED_RECORD"
U_MISSING_FIELD = "U_MISSING_FIELD"
U_MISSING_RECORD_KIND = "U_MISSING_RECORD_KIND"
U_MISSING_VALUE = "U_MISSING_VALUE"
U_RELATION_MISSING = "U_RELATION_MISSING"
U_VALUE_UNREADABLE = "U_VALUE_UNREADABLE"
U_NONISOGENIC_BACKGROUND = "U_NONISOGENIC_BACKGROUND"
U_BACKGROUND_EVIDENCE_MISSING = "U_BACKGROUND_EVIDENCE_MISSING"
U_BACKGROUND_UNRESOLVED = "U_BACKGROUND_UNRESOLVED"
U_EXPOSURE_UNRESOLVED = "U_EXPOSURE_UNRESOLVED"
U_ATP_CONTEXT_UNRESOLVED = "U_ATP_CONTEXT_UNRESOLVED"
U_CONTEXT_UNRESOLVED = "U_CONTEXT_UNRESOLVED"
U_ASSAY_SYSTEM_UNSUPPORTED = "U_ASSAY_SYSTEM_UNSUPPORTED"
NC_CONTEXT_MISMATCH = "NC_CONTEXT_MISMATCH"
INFO_MECHANISM_DIFFERS = "INFO_MECHANISM_DIFFERS"
INFO_UNITS_CONVERTED = "INFO_UNITS_CONVERTED"

MISSING_TOKENS = {"", "not_reported", "unknown", "not_applicable", "na", "n/a",
                  "not_controlled_cellular", "not_applicable_in_vivo"}

_SEPARATOR_RE = re.compile(r"[/+,]")
_WS_RE = re.compile(r"\s+")
_CELL_RE = re.compile(r"\bin\s+([A-Za-z0-9][A-Za-z0-9\-]*)\s+cells?\b", re.I)
_PAREN_RE = re.compile(r"\(([^)]*)\)")

ENZYME_SYSTEMS = {"purified enzyme", "enzyme", "biochemical"}

# Assay systems the engine knows how to gate. A pair from any other system
# (e.g. animal) abstains: the engine cannot check what it does not model.
SUPPORTED_SYSTEMS = {"cell"} | ENZYME_SYSTEMS

# Explicit censoring relations, ASCII and Unicode.
CENSORED_RELATIONS = {"<", ">", "<=", ">=", "\u2264", "\u2265", "\u226a", "\u226b"}

# Concentration units in the nM dimension; ATP units in the uM dimension.
_NM_FACTOR = {"nm": 1.0, "um": 1000.0, "µm": 1000.0, "μm": 1000.0,
              "mm": 1_000_000.0}
_UM_FACTOR = {"um": 1.0, "µm": 1.0, "μm": 1.0, "mm": 1000.0}


def _is_missing(v):
    return v is None or v.strip().lower() in MISSING_TOKENS


def _parse_concentration(raw):
    """Parse '8', '8 nM', '100 µM' -> (value, unit) with value a positive
    finite float. Returns (None, None) when missing or unreadable; NaN, inf
    and non-positive concentrations are unreadable, never accepted."""
    if _is_missing(raw):
        return None, None
    s = raw.strip()
    m = re.match(r"^([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*"
                 r"(nM|uM|µM|μM|mM)?$", s, re.I)
    if not m:
        return None, None
    try:
        v = float(m.group(1))
    except ValueError:
        return None, None
    if math.isnan(v) or math.isinf(v) or v <= 0:
        return None, None
    unit = m.group(2).lower() if m.group(2) else None
    return v, unit


def normalize_genotype(raw):
    """Separator and whitespace normalization only; no spelling rewriting."""
    if raw is None:
        return ""
    s = _SEPARATOR_RE.sub(" ", raw)
    return _WS_RE.sub(" ", s).strip()


def genotype_key(raw):
    """Order-invariant key: uppercase sorted components, '|'-joined.

    Cell-line context ('in H1975 cells') is removed before keying and
    compared separately as background. Parentheticals are handled
    conservatively: a parenthetical whose content contains a digit is
    allele information (e.g. 'Ex19del (E746_A750del)', 'S768dupSVD
    (+/V769M)') and its contents are kept as components; a digit-free
    parenthetical is annotation (e.g. '(some note)') and is dropped.
    Nothing else is rewritten: unparsed prose stays as tokens, so two
    records match only when their actual tokens match.
    """
    if raw is None:
        return ""
    s = _CELL_RE.sub(" ", raw)
    def _paren(m):
        inner = m.group(1)
        return " " + inner + " " if re.search(r"\d", inner) else " "
    s = _PAREN_RE.sub(_paren, s)
    s = normalize_genotype(s)
    parts = [p.upper() for p in s.split(" ") if p]
    return "|".join(sorted(parts))


def cell_backgrounds(raw):
    """Cell-line tokens from a genotype/background string, or None if the
    record does not state one."""
    if raw is None:
        return None
    found = tuple(sorted(m.group(1).upper() for m in _CELL_RE.finditer(raw)))
    return found or None


def same_genotype(a, b):
    """True when both records state the same genotype (order/separator
    variants recognized). False when either is missing or they differ."""
    ka, kb = genotype_key(a), genotype_key(b)
    return bool(ka) and ka == kb


def _compound_names(raw):
    """Normalized alias set: 'AZD9291 (osimertinib)' -> {'azd9291',
    'osimertinib'}. Aliases are only those printed in the record itself; no
    external synonym table is assumed."""
    if raw is None:
        return set()
    names = {_WS_RE.sub(" ", _PAREN_RE.sub(" ", raw)).strip().lower()}
    for m in _PAREN_RE.finditer(raw):
        names.add(m.group(1).strip().lower())
    return {n for n in names if n}


def _same_compound(a, b):
    na, nb = _compound_names(a), _compound_names(b)
    return bool(na & nb) if na and nb else False


def _is_explicitly_grouped(rec):
    """Explicit grouped/qualitative record: the record_kind says so.
    A MISSING record_kind is not grouped; it is unknown (UNCERTAIN)."""
    kind = (rec.get("record_kind") or "").strip().lower()
    if not kind or kind in MISSING_TOKENS:
        return None  # unknown
    return kind != "single_arm_measurement"


def _value_state(rec):
    """Classify the value arm of a record:
      'point'           - numeric value with an explicit '=' relation
      'censored'        - explicit censoring relation ('<', '>', '<=', '>=',
                          or Unicode forms)
      'nonnumeric'      - explicit non-numeric value (range, qualitative)
      'missing'         - no value stated
      'unreadable'      - value parses as NaN/inf or is non-positive
      'unknown_relation'- numeric value but the relation is missing or is
                          anything other than '=' or explicit censoring
                          ('~', 'approx', garbage text); a point value is
                          accepted only with relation exactly '='
    """
    rel = (rec.get("relation") or "").strip()
    val = (rec.get("value") or "").strip()
    if rel in CENSORED_RELATIONS:
        return "censored"
    if _is_missing(val):
        return "missing"
    v, _ = _parse_concentration(val)
    if v is None:
        # numeric-looking but NaN/inf/non-positive vs genuinely non-numeric
        try:
            float(val)
            return "unreadable"
        except ValueError:
            return "nonnumeric"
    if rel == "=":
        return "point"
    return "unknown_relation"


def _context_evidence(rec):
    """Parse a record's context_match field -> (status, reference, fields).

    Accepts a mapping: {"status": "matched"|"mismatched"|"unknown",
    "reference": "<source-backed citation>", and/or the structured fields
    "buffer"/"construct"/"substrate"}. Anything absent or unparseable is
    'unknown'. Structured fields are returned only when all three are
    present (a partial field set cannot evidence a match).
    """
    cm = rec.get("context_match")
    if not cm or not isinstance(cm, dict):
        return "unknown", None, {}
    status = str(cm.get("status") or "").strip().lower() or "unknown"
    ref = (cm.get("reference") or "").strip() or None
    fields = {k: str(cm[k]).strip().lower()
              for k in ("buffer", "construct", "substrate")
              if cm.get(k) not in (None, "")}
    if len(fields) != 3:
        fields = {}
    elif status == "unknown":
        status = "fields"
    return status, ref, fields


def _mechanism_note(rec):
    note = (rec.get("extraction_note") or "").lower()
    for kw in ("covalent", "irreversible", "allosteric", "atp-competitive",
               "reversible"):
        if kw in note:
            return kw
    return ""


def _atp_value(rec):
    """ATP concentration in uM, or None when missing/unreadable."""
    v, unit = _parse_concentration(rec.get("ATP_concentration"))
    if v is None or unit is None:
        return None
    f = _UM_FACTOR.get(unit)
    return v * f if f else None


def compare_records(a, b):
    """Compare two audit-schema records. Returns dict with verdict, codes
    (excluding then uncertainty reasons), per-code human-readable reasons,
    and informational notes."""
    nc, u, info = [], [], []

    # 1. Record kind: explicit grouped/qualitative records cannot be
    #    measurement arms (P3, P4, P5). A MISSING record_kind is unknown,
    #    not grouped.
    ga, gb = _is_explicitly_grouped(a), _is_explicitly_grouped(b)
    for rec, side, g in ((a, "A", ga), (b, "B", gb)):
        if g is True:
            nc.append((NC_GROUPED_RECORD,
                       f"record {rec.get('record_id', side)} is "
                       f"{rec.get('record_kind')}, not a single_arm_measurement"))
        elif g is None:
            u.append((U_MISSING_RECORD_KIND,
                      f"record {rec.get('record_id', side)} has no record_kind; "
                      "cannot confirm it is a single-arm measurement"))

    # 2. Compound identity (P5).
    if _is_missing(a.get("compound_name")) or _is_missing(b.get("compound_name")):
        u.append((U_MISSING_FIELD, "compound_name missing on at least one record"))
    elif not _same_compound(a["compound_name"], b["compound_name"]):
        nc.append((NC_DIFFERENT_COMPOUND,
                   f"{a['compound_name']!r} vs {b['compound_name']!r}"))

    # 3. Endpoint (P4).
    if _is_missing(a.get("endpoint")) or _is_missing(b.get("endpoint")):
        u.append((U_MISSING_FIELD, "endpoint missing on at least one record"))
    elif a["endpoint"].strip().lower() != b["endpoint"].strip().lower():
        nc.append((NC_DIFFERENT_ENDPOINT,
                   f"{a['endpoint']!r} vs {b['endpoint']!r}"))

    # 4. Assay system (P5).
    if _is_missing(a.get("assay_system")) or _is_missing(b.get("assay_system")):
        u.append((U_MISSING_FIELD, "assay_system missing on at least one record"))
    elif a["assay_system"].strip().lower() != b["assay_system"].strip().lower():
        nc.append((NC_DIFFERENT_ASSAY_SYSTEM,
                   f"{a['assay_system']!r} vs {b['assay_system']!r}"))

    # 5. Genotype must be stated on both records. Differing genotypes do not
    #    exclude (selectivity comparisons compare across genotypes by design),
    #    but an unstated genotype means we do not know what was assayed.
    if _is_missing(a.get("exact_genotype")) or _is_missing(b.get("exact_genotype")):
        u.append((U_MISSING_FIELD, "exact_genotype missing on at least one "
                                   "record; the assayed construct is unknown"))

    # 6. Units: convert within the concentration dimension; only a genuine
    #    dimension difference excludes. nM vs uM is convertible and is an
    #    informational note, never NC.
    ua, ub = a.get("units"), b.get("units")
    if _is_missing(ua) or _is_missing(ub):
        u.append((U_MISSING_FIELD, "units missing on at least one record"))
    else:
        la, lb = ua.strip().lower(), ub.strip().lower()
        if la != lb:
            if la in _NM_FACTOR and lb in _NM_FACTOR:
                info.append((INFO_UNITS_CONVERTED,
                             f"units {ua!r} vs {ub!r} are convertible within "
                             "the concentration dimension; conversion "
                             "eligibility recorded, magnitudes not compared "
                             "by this engine"))
            else:
                nc.append((NC_DIFFERENT_UNITS, f"{ua!r} vs {ub!r}"))

    # 7. Value arm: explicit censoring or a grouped/range/qualitative value
    #    excludes quantitative comparison (P3). Missing value, missing
    #    relation, or an unreadable number (NaN/inf/non-positive) is
    #    UNCERTAIN, never silently accepted.
    for rec, side, g in ((a, "A", ga), (b, "B", gb)):
        if g is not False:
            continue  # grouped/unknown-kind records handled in step 1
        state = _value_state(rec)
        rid = rec.get("record_id", side)
        if state == "censored":
            nc.append((NC_CENSORED_OR_NONNUMERIC,
                       f"record {rid} has explicit censoring relation "
                       f"{rec.get('relation')!r}; no quantitative arm value"))
        elif state == "nonnumeric":
            nc.append((NC_CENSORED_OR_NONNUMERIC,
                       f"record {rid} has non-numeric value "
                       f"{rec.get('value')!r}; no quantitative arm value"))
        elif state == "missing":
            u.append((U_MISSING_VALUE,
                      f"record {rid} states no value; nothing to compare "
                      "quantitatively"))
        elif state == "unreadable":
            u.append((U_VALUE_UNREADABLE,
                      f"record {rid} value {rec.get('value')!r} is NaN, "
                      "infinite or non-positive; treated as missing"))
        elif state == "unknown_relation":
            u.append((U_RELATION_MISSING,
                      f"record {rid} has a numeric value but relation "
                      f"{rec.get('relation')!r}; a point value is accepted "
                      "only with relation exactly '='"))

    # 8. Cellular background (P1, P2). Only meaningful for cell-vs-cell
    #    pairs. The same named cell line is NOT proof of an isogenic
    #    background: without explicit evidence, abstain.
    sys_pair = ((a.get("assay_system") or "").strip().lower(),
                (b.get("assay_system") or "").strip().lower())
    if sys_pair[0] == sys_pair[1] == "cell":
        bg_a = cell_backgrounds(a.get("exact_genotype"))
        bg_b = cell_backgrounds(b.get("exact_genotype"))
        if bg_a is None or bg_b is None:
            u.append((U_BACKGROUND_UNRESOLVED,
                      "cell background not stated on at least one record"))
        elif bg_a != bg_b:
            u.append((U_NONISOGENIC_BACKGROUND,
                      f"different cell backgrounds {bg_a} vs {bg_b}; potency "
                      "difference mixes genotype with cell-line context"))
        else:
            u.append((U_BACKGROUND_EVIDENCE_MISSING,
                      f"same named background {bg_a}, but a shared name is "
                      "not evidence of an isogenic pair; no evidence field "
                      "in the audit schema establishes it"))

    # 9. ATP context: only purified-enzyme pairs are ATP-dependent in a way
    #    the audit can check (cellular ATP is intracellular/uncontrolled).
    #    Missing or differing ATP on an enzymatic pair is UNCERTAIN; the
    #    engine never says COMPARABLE over unchecked ATP context.
    both_enzyme = sys_pair[0] == sys_pair[1] and sys_pair[0] in ENZYME_SYSTEMS
    if both_enzyme:
        atp_a, atp_b = _atp_value(a), _atp_value(b)
        if atp_a is None or atp_b is None:
            u.append((U_ATP_CONTEXT_UNRESOLVED,
                      "enzymatic pair but ATP concentration missing or "
                      "unreadable on at least one record"))
        elif abs(atp_a - atp_b) > 1e-9 * max(atp_a, atp_b):
            u.append((U_ATP_CONTEXT_UNRESOLVED,
                      f"enzymatic pair with different ATP concentrations "
                      f"({atp_a:g} vs {atp_b:g} uM); potency at different "
                      "ATP is a different measurement for ATP-competitive "
                      "compounds"))

    # 9b. Enzyme context evidence gate: matched ATP and exposure are not
    #     enough. Buffer, construct and substrate also define an enzymatic
    #     potency measurement, and the audit schema does not carry them, so
    #     the engine requires an explicit source-backed context_match
    #     assertion on BOTH records: either {"status": "matched",
    #     "reference": "<source>"} on both, or all three structured fields
    #     (buffer/construct/substrate) stated and equal. Absent evidence is
    #     UNCERTAIN, never a pass; an explicit mismatch excludes.
    if both_enzyme:
        sta, refa, fa = _context_evidence(a)
        stb, refb, fb = _context_evidence(b)
        if "mismatched" in (sta, stb):
            nc.append((NC_CONTEXT_MISMATCH,
                       "explicit context_match status 'mismatched' on at "
                       "least one record"))
        elif sta == "matched" and stb == "matched" and refa and refb:
            pass  # source-backed match asserted on both sides
        elif fa and fb:
            shared = set(fa) & set(fb)
            missing_fields = [k for k in ("buffer", "construct", "substrate")
                              if k not in shared]
            diffs = [k for k in shared if fa[k] != fb[k]]
            if diffs:
                nc.append((NC_CONTEXT_MISMATCH,
                           "enzyme context fields differ: " + "; ".join(
                               f"{k} {fa[k]!r} vs {fb[k]!r}" for k in diffs)))
            elif missing_fields:
                u.append((U_CONTEXT_UNRESOLVED,
                          "enzyme context fields incomplete on at least one "
                          "record: " + ", ".join(missing_fields)))
        else:
            u.append((U_CONTEXT_UNRESOLVED,
                      "enzymatic pair without source-backed context_match "
                      "evidence on both records; buffer/construct/substrate "
                      "unchecked"))

    # 9c. Unsupported assay systems: a pair from a system the engine does
    #     not model (e.g. animal) can never be COMPARABLE.
    if sys_pair[0] == sys_pair[1] and sys_pair[0] not in SUPPORTED_SYSTEMS \
            and not _is_missing(a.get("assay_system")):
        u.append((U_ASSAY_SYSTEM_UNSUPPORTED,
                  f"assay system {a['assay_system']!r} is not one the engine "
                  "can gate; abstaining"))

    # 10. Exposure / preincubation (mechanism_limits.md: cellular potencies
    #     mix exposure duration with mechanism).
    ex_a, ex_b = a.get("preincubation_or_exposure"), b.get("preincubation_or_exposure")
    if not _is_missing(ex_a) and not _is_missing(ex_b):
        if ex_a.strip().lower() != ex_b.strip().lower():
            u.append((U_EXPOSURE_UNRESOLVED,
                      f"different stated exposures {ex_a!r} vs {ex_b!r}"))
    elif _is_missing(ex_a) or _is_missing(ex_b):
        u.append((U_EXPOSURE_UNRESOLVED,
                  "exposure/preincubation not reported on at least one record; "
                  "cellular potencies with different exposure times are not the "
                  "same measurement"))

    # Mechanism difference: informational only, never excluding (plan rule).
    ma, mb = _mechanism_note(a), _mechanism_note(b)
    if ma and mb and ma != mb:
        info.append((INFO_MECHANISM_DIFFERS,
                     f"mechanisms differ ({ma} vs {mb}); does not exclude the "
                     "pair, only conditions later ATP-based conversion"))

    if nc:
        verdict = VERDICT_NOT_COMPARABLE
    elif u:
        verdict = VERDICT_UNCERTAIN
    else:
        verdict = VERDICT_COMPARABLE
    return {
        "verdict": verdict,
        "codes": [c for c, _ in nc] + [c for c, _ in u],
        "excluding_reasons": [f"{c}: {m}" for c, m in nc],
        "uncertainty_reasons": [f"{c}: {m}" for c, m in u],
        "info_notes": [f"{c}: {m}" for c, m in info],
        "same_genotype_stated": same_genotype(a.get("exact_genotype"),
                                              b.get("exact_genotype")),
    }


def _load_one(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 1:
        raise SystemExit(f"{path}: expected exactly one record row, got {len(rows)}")
    return rows[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True, help="one-row audit-schema CSV")
    ap.add_argument("--b", required=True, help="one-row audit-schema CSV")
    args = ap.parse_args(argv)
    result = compare_records(_load_one(args.a), _load_one(args.b))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
