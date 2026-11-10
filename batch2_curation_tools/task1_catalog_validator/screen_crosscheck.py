#!/usr/bin/env python3
"""screen_crosscheck.py - independent validation of st4_catalog.csv against
the paper's own machine-readable drug-screen source data.

Source: Fig. 2a source data, 41586_2021_3898_MOESM4_ESM.xlsx (Panel A: 76
Ba/F3 cell lines with their 'Group' assignment), downloaded 2026-11-09 from
https://www.nature.com/articles/s41586-021-03898-1#MOESM4. Archived copy in
source/.

Every screen mutation whose key appears in the catalog must carry the same
class/subdivision; any contradiction would mean the ST4 parse is wrong.
Spelling-variant short forms used in the screen (e.g. "A767insASV" for ST4's
"A767_V769dup ASV") are NOT normalized by the validator; the eight known
cases are listed here explicitly with their identity evidence from
Supplementary Table 7 (vector list), which names both forms for the same
engineered line.

Run: python screen_crosscheck.py   (from this directory)
"""

import csv
import os
import sys

import openpyxl

from catalog_validator import genotype_key, load_catalog

HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(HERE, "source", "41586_2021_3898_MOESM4_ESM.xlsx")
CATALOG = os.path.join(HERE, "st4_catalog.csv")
OUT = os.path.join(HERE, "screen_crosscheck.csv")

# Screen short form -> ST4 printed form, identity per Supplementary Table 7
# (same engineered vector/line) or same compound spelling with different
# spacing. Documented, per-case; never auto-normalized.
KNOWN_VARIANTS = {
    "Ex19del": ("Ex19del E746_A750del",
                "ST7 names this line 'Ex19del (E746_A750del)'"),
    "A767insASV": ("A767_V769dup ASV", "ST7 vector 'A767insASV' (Addgene #32066)"),
    "S768dupSVD": ("S768_D770dup SVD", "ST7 vector 'S768dupSVD'"),
    "S768dupSVD/V769M": ("S768_D770dup SVD V769M", "ST7 vector 'S768dupSVD V769M'"),
    "D770insNPG": ("D770_N771ins NPG", "ST7 vector 'D770insNPG' (Addgene #11016)"),
    "H773insNPH": ("H773_V774 insNPH", "ST7 vector 'H773insNPH'"),
    "E709_T710delInsD": ("E709_T710del insD", "ST7 vector 'E709_T710del insD'; spacing only"),
    "L747_K754delInsATSPE": ("L747_K754 delinsATSPE",
                             "ST7 vector 'L747_K754del insATSPE'; spacing only"),
}

GROUPMAP = {"Classical-Like": ("Classical-Like", ""),
            "PACC": ("PACC", ""),
            "Ex20ins-L": ("Ex20ins", ""),
            "T790M-like-3S": ("T790M-like", "3S"),
            "T790M-like-3R": ("T790M-like", "3R")}


def main():
    import openpyxl  # noqa: F401 (extraction-time dependency only)
    wb = openpyxl.load_workbook(XLSX, read_only=True)
    rows = list(wb["Panel A"].iter_rows(values_only=True))
    hdr = rows[0]
    mi = [i for i, h in enumerate(hdr) if h and "Mutation" in str(h)][0]
    gi = [i for i, h in enumerate(hdr) if h and str(h).strip() == "Group"][0]
    screen = [(str(r[mi]).strip(), str(r[gi]).strip()) for r in rows[1:] if r[mi]]

    cat_rows, by_key = load_catalog(CATALOG)
    by_printed = {r["genotype_printed"]: r for r in cat_rows}

    out, n_direct, n_variant, n_mismatch = [], 0, 0, 0
    for mut, grp in screen:
        exp_class, exp_sub = GROUPMAP[grp]
        hits = by_key.get(genotype_key(mut), [])
        via = "direct_key"
        variant_evidence = ""
        if not hits and mut in KNOWN_VARIANTS:
            printed, variant_evidence = KNOWN_VARIANTS[mut]
            hits = [by_printed[printed]] if printed in by_printed else []
            via = "documented_spelling_variant"
        if not hits:
            status = "NOT_IN_CATALOG"
        else:
            ok = any(h["paper_class"] == exp_class
                     and (not exp_sub or h["paper_subdivision"] == exp_sub)
                     for h in hits)
            status = "CONSISTENT" if ok else "CONTRADICTION"
        if status == "CONSISTENT" and via == "direct_key":
            n_direct += 1
        elif status == "CONSISTENT":
            n_variant += 1
        elif status == "CONTRADICTION":
            n_mismatch += 1
        out.append({
            "screen_mutation": mut,
            "screen_group": grp,
            "match_route": via if hits else "",
            "catalog_rows": "; ".join(h["row_id"] for h in hits),
            "catalog_class": "; ".join(
                h["paper_class"] + ("/" + h["paper_subdivision"] if h["paper_subdivision"] else "")
                for h in hits),
            "status": status,
            "identity_evidence": variant_evidence,
        })
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"screen lines: {len(out)}; consistent direct: {n_direct}; "
          f"consistent via documented variant: {n_variant}; "
          f"contradictions: {n_mismatch}; not in catalog: "
          f"{sum(1 for r in out if r['status'] == 'NOT_IN_CATALOG')}")
    return 1 if n_mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
