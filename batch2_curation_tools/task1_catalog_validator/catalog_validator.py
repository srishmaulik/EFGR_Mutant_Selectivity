#!/usr/bin/env python3
"""catalog_validator.py - grade genotype-to-class labels against Robichaux 2021 Suppl. Table 4.

Takes any genotype-to-label mapping (CSV) and grades each label against the
paper's own per-genotype assignments parsed into st4_catalog.csv.

Verdicts per row:
  PAPER_CONFIRMED       - genotype key is in the catalog and its paper class
                          (and subdivision, when the label claims one) matches
  CONFLICT              - genotype key is in the catalog but the paper assigns
                          a different class/subdivision
  AMBIGUOUS_IN_CATALOG  - the same printed genotype appears in ST4 under more
                          than one class (a catalog finding, never silently
                          resolved); the label is not graded
  UNKNOWN               - genotype key is not in the catalog; the paper's ST4
                          says nothing about it as printed. Wildcards (e.g.
                          G719X) and unsupported spellings (e.g. E746-A750del,
                          L747_K754del-insATSPE) stay UNKNOWN by design.
                          UNKNOWN rows carry an informational near_miss note
                          when the probe's components are a strict subset of a
                          catalog entry's components (e.g. probe "Ex19del" vs
                          the printed entry "Ex19del E746_A750del"). A near
                          miss is NOT a match and changes no verdict.

Genotype grammar (conservative, shared with parse_st4.py):
  - separators '/', '+', ',' and whitespace split components
  - insertion/duplication suffix tokens that the paper wraps onto their own
    printed line (tokens starting with ins/dup/delins, or bare residue
    strings such as ASV, SVD, NPG, HH, DNP, ATSPE) are bound to the preceding
    position token before keying, so a wrapped insertion suffix can never be
    reordered into a free-standing allele
  - comparison is case-insensitive and component-order-invariant on the bound
    components ("Ex19del T790M" == "T790M Ex19del")
  - nothing else is rewritten: a spelling that differs from the printed
    supplement string (hyphens, del-ins vs delins, short forms like
    A767insASV) does not match.

Paper classes and project subdivisions are graded as separate claims:
verdict_class and verdict_subdivision are reported independently.

CLI:
  python catalog_validator.py --catalog st4_catalog.csv --input probes.csv \
      --genotype-col genotype --label-col claimed_label --out label_validation.csv
"""

import argparse
import csv
import re
import sys
from collections import Counter

# --- genotype grammar --------------------------------------------------------

_SEPARATOR_RE = re.compile(r"[/+,]")
_WS_RE = re.compile(r"\s+")
# A token that begins an insertion/duplication suffix (possibly with residues).
_INS_TOKEN_RE = re.compile(r"^(INS|DUP|DELINS)[A-Z0-9]*$")
# A bare residue string (inserted amino acids wrapped onto their own line):
# all caps, letters only, short. Digits make it an allele (A647T, T790M).
_BARE_RESIDUE_RE = re.compile(r"^[A-Z]{1,6}$")


def split_components(raw):
    """Split a genotype string into raw components (separators/whitespace)."""
    if raw is None:
        return []
    s = _SEPARATOR_RE.sub(" ", raw)
    return [p for p in _WS_RE.sub(" ", s).strip().split(" ") if p]


def bind_components(parts):
    """Bind insertion-suffix tokens to their preceding position token.

    'A767_V769dup ASV' -> ['A767_V769dupASV']
    'E709_T710del insD' -> ['E709_T710delinsD']
    'S768_D770dup SVD L858Q' -> ['S768_D770dupSVD', 'L858Q']
    'Ex19del T790M' -> ['Ex19del', 'T790M']  (unchanged)
    A bare residue string with no preceding ins/dup/delins token stays its
    own component (conservative: no re-anchoring).
    """
    out = []
    for tok in parts:
        up = tok.upper()
        if out:
            prev = out[-1].upper()
            starts_suffix = bool(_INS_TOKEN_RE.match(up))
            bare_after_suffix = (bool(_BARE_RESIDUE_RE.match(up))
                                 and re.search(r"(INS|DUP|DELINS)$", prev))
            ends_position = prev[-1].isdigit()
            if starts_suffix and (ends_position or re.search(r"(DEL|INS|DUP|DELINS)$", prev)):
                out[-1] = out[-1] + tok
                continue
            if bare_after_suffix:
                out[-1] = out[-1] + tok
                continue
        out.append(tok)
    return out


def normalize_genotype(raw):
    """Display normalization: separators to spaces, whitespace collapsed,
    insertion suffixes bound, original casing kept. No spelling rewriting."""
    return " ".join(bind_components(split_components(raw)))


def genotype_key(raw):
    """Order-invariant match key: bound components, uppercase, sorted."""
    parts = bind_components(split_components(raw))
    return "|".join(sorted(p.upper() for p in parts if p))


# --- label -> expected paper claim ----------------------------------------
_LABEL_MAP = {
    "classical-like": ("Classical-Like", None, False),
    "classical": ("Classical-Like", None, False),
    "pacc": ("PACC", None, False),
    "ex20ins-l": ("Ex20ins", None, False),
    "ex20ins": ("Ex20ins", None, False),
    "ex20 loop insertions": ("Ex20ins", None, False),
    "ex20ins-nl": ("Ex20ins", "Near-loop", True),
    "ex20ins-fl": ("Ex20ins", "Far-loop", True),
    "t790m-like": ("T790M-like", None, False),
    "t790m-like-3s": ("T790M-like", "3S", True),
    "t790m-like-3r": ("T790M-like", "3R", True),
    "3s": ("T790M-like", "3S", True),
    "3r": ("T790M-like", "3R", True),
}


def label_expectation(label):
    if label is None:
        return None
    return _LABEL_MAP.get(_WS_RE.sub(" ", label.strip().lower()))


# --- catalog ---------------------------------------------------------------

def load_catalog(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    by_key = {}
    for row in rows:
        by_key.setdefault(row["genotype_key"], []).append(row)
    return rows, by_key


def _near_misses(key, by_key):
    """Informational only: catalog entries whose component set strictly
    contains the probe's components. Never affects the verdict."""
    if not key:
        return []
    probe = set(key.split("|"))
    hits = []
    for k, rows in by_key.items():
        comp = set(k.split("|"))
        if probe < comp:
            for r in rows:
                hits.append(f"{r['genotype_printed']} ({r['row_id']}, "
                            f"{r['paper_class']}"
                            + (f"/{r['paper_subdivision']}" if r["paper_subdivision"] else "")
                            + ")")
    return hits


# --- grading ---------------------------------------------------------------

def grade_genotype(key, claimed_label, by_key):
    matches = by_key.get(key, [])
    if not matches:
        note = ("not in Supplementary Table 4 as printed; wildcards and "
                "unsupported spellings are not resolved")
        nm = _near_misses(key, by_key)
        if nm:
            note += (" | near-miss information only (NOT a match): probe "
                     "components are a subset of: " + "; ".join(nm))
        return {
            "verdict": "UNKNOWN",
            "verdict_class": "UNKNOWN",
            "verdict_subdivision": "UNKNOWN",
            "catalog_classes": "",
            "matched_catalog_rows": "",
            "note": note,
        }
    classes = sorted({m["paper_class"] for m in matches})
    subs = sorted({m["paper_subdivision"] for m in matches if m["paper_subdivision"]})
    cat_str = "; ".join(
        f"{m['paper_class']}"
        + (f"/{m['paper_subdivision']}" if m["paper_subdivision"] else "")
        for m in matches)
    row_ids = "; ".join(m["row_id"] for m in matches)
    if len(classes) > 1:
        return {
            "verdict": "AMBIGUOUS_IN_CATALOG",
            "verdict_class": "AMBIGUOUS_IN_CATALOG",
            "verdict_subdivision": "AMBIGUOUS_IN_CATALOG",
            "catalog_classes": cat_str,
            "matched_catalog_rows": row_ids,
            "note": "same printed genotype assigned to more than one class in "
                    "ST4; not resolved automatically",
        }
    if not claimed_label:
        return {
            "verdict": "CATALOG_ONLY",
            "verdict_class": classes[0],
            "verdict_subdivision": subs[0] if subs else "",
            "catalog_classes": cat_str,
            "matched_catalog_rows": row_ids,
            "note": "no label supplied; catalog assignment reported without grading",
        }
    exp = label_expectation(claimed_label)
    if exp is None:
        return {
            "verdict": "UNGRADED",
            "verdict_class": "UNGRADED",
            "verdict_subdivision": "UNGRADED",
            "catalog_classes": cat_str,
            "matched_catalog_rows": row_ids,
            "note": f"label {claimed_label!r} is not a class label this validator "
                    "understands; not graded",
        }
    exp_class, exp_sub, sub_claimed = exp
    class_ok = classes == [exp_class]
    class_verdict = "PAPER_CONFIRMED" if class_ok else "CONFLICT"
    note = ""
    if sub_claimed:
        sub_ok = bool(subs) and set(subs) == {exp_sub}
        subdivision_verdict = "PAPER_CONFIRMED" if sub_ok else "CONFLICT"
    else:
        sub_ok = True
        subdivision_verdict = "NOT_CLAIMED"
    if class_ok and sub_ok:
        verdict = "PAPER_CONFIRMED"
    else:
        verdict = "CONFLICT"
        if class_ok and not sub_ok:
            note = (f"class matches but subdivision does not: catalog has "
                    f"{'/'.join(subs) or 'no subdivision'}, label claims {exp_sub}")
        elif not class_ok:
            note = (f"catalog assigns {classes[0]}"
                    + (f"/{subs[0]}" if subs else "")
                    + f", label claims {exp_class}"
                    + (f"/{exp_sub}" if sub_claimed else ""))
    return {
        "verdict": verdict,
        "verdict_class": class_verdict,
        "verdict_subdivision": subdivision_verdict,
        "catalog_classes": cat_str,
        "matched_catalog_rows": row_ids,
        "note": note,
    }


# --- CLI -------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--genotype-col", default="genotype")
    ap.add_argument("--label-col", default="claimed_label")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    rows, by_key = load_catalog(args.catalog)
    out_fields = ["input_row", "genotype_input", "genotype_normalized",
                  "genotype_key", "claimed_label", "verdict", "verdict_class",
                  "verdict_subdivision", "catalog_classes",
                  "matched_catalog_rows", "note"]
    counts = Counter()
    results = []
    with open(args.input, newline="", encoding="utf-8") as fh:
        for i, rec in enumerate(csv.DictReader(fh), start=1):
            geno = rec.get(args.genotype_col, "")
            label = rec.get(args.label_col, "") or ""
            graded = grade_genotype(genotype_key(geno), label, by_key)
            counts[graded["verdict"]] += 1
            results.append({
                "input_row": i,
                "genotype_input": geno,
                "genotype_normalized": normalize_genotype(geno),
                "genotype_key": genotype_key(geno),
                "claimed_label": label,
                **graded,
            })
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=out_fields)
        w.writeheader()
        w.writerows(results)

    print(f"catalog rows: {len(rows)}; input rows graded: {len(results)}")
    for verdict, n in sorted(counts.items()):
        print(f"  {verdict}: {n}")
    conflicts = [r for r in results if r["verdict"] in ("CONFLICT", "AMBIGUOUS_IN_CATALOG")]
    if conflicts:
        print("conflicts/ambiguities (listed, not resolved):")
        for r in conflicts:
            print(f"  row {r['input_row']}: {r['genotype_input']!r} "
                  f"label={r['claimed_label']!r} -> {r['verdict']} "
                  f"(catalog: {r['catalog_classes']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
