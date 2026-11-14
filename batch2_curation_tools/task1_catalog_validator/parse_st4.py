#!/usr/bin/env python3
"""parse_st4.py - rebuild st4_catalog.csv from the Robichaux 2021 supplement PDF.

Source of truth: 41586_2021_3898_MOESM1_ESM.pdf ("Supplementary Tables",
Supplemental Table 4, PDF page 7, printed page 6), downloaded from
https://www.nature.com/articles/s41586-021-03898-1#MOESM1 on 2026-11-09.

Method: the table is ruled (every cell bordered). Cells are recovered from
the PDF's vertical ruling segments per column band, so wrapped cells
(genotypes printed over two lines) stay one entry. Wrapped lines are joined
with a single space; the paper itself writes these variants both ways
(e.g. "E709_T710del insD" with a space in Supplementary Table 7,
"E746_T751delinsV" without one in Supplementary Table 2), so genotype_printed
here is the space-joined form and matching in catalog_validator.py is
whitespace- and case-insensitive and component-order-invariant.

Requires pdfplumber (extraction-time dependency only; the emitted CSV and the
validator are plain CSV/stdlib).
"""

import csv
import sys

import pdfplumber

from catalog_validator import normalize_genotype, genotype_key

PDF_PAGE_INDEX = 6  # 0-based; printed page 6, heading "Supplemental Table 4"

# (column header in ST4, paper_class, paper_subdivision)
COLUMN_META = [
    ("Classical-Like Mutations", "Classical-Like", ""),
    ("PACC Mutations (print column 1 of 2)", "PACC", ""),
    ("PACC Mutations (print column 2 of 2)", "PACC", ""),
    ("Ex20 Loop Insertions - Near-loop", "Ex20ins", "Near-loop"),
    ("Ex20 Loop Insertions - Far-loop", "Ex20ins", "Far-loop"),
    ("T790M-like Mutations - 3S", "T790M-like", "3S"),
    ("T790M-like Mutations - 3R", "T790M-like", "3R"),
]

HEADER_WORDS = {
    "classical-like", "mutations", "pacc", "ex20 loop", "near-loop",
    "far-loop", "t790m-like", "3s", "3r", "ex20",
    "classical-like mutations", "pacc mutations", "t790m-like mutations",
    "t790m-like- 3s", "t790m-like- 3r", "ex20 loop insertions",
}


def extract_columns(page):
    vsegs = {}
    for r in page.rects:
        w = r["x1"] - r["x0"]
        h = r["bottom"] - r["top"]
        if h > w * 3 and h > 3:
            vsegs.setdefault(round(r["x0"], 1), []).append((r["top"], r["bottom"]))
    xs = sorted(vsegs)
    if len(xs) != 8:
        raise RuntimeError(f"expected 8 ruling x-positions, found {len(xs)}: {xs}")
    bands = [(xs[i], xs[i + 1]) for i in range(7)]
    words = page.extract_words()
    columns = []
    for x0, x1 in bands:
        cells = []
        for top, bot in sorted(set(vsegs[x0])):
            cell_words = [w for w in words
                          if w["x0"] >= x0 - 1 and w["x1"] <= x1 + 1
                          and w["top"] >= top - 0.5 and w["bottom"] <= bot + 0.5]
            cell_words.sort(key=lambda w: (round(w["top"]), w["x0"]))
            lines = {}
            for w in cell_words:
                lines.setdefault(round(w["top"]), []).append(w["text"])
            text = "\n".join(" ".join(t) for _, t in sorted(lines.items()))
            cells.append({"top": round(top, 1), "bottom": round(bot, 1), "text": text})
        columns.append(cells)
    return columns


def is_header(text):
    return text.strip().lower().replace("\n", " ") in HEADER_WORDS


def main(pdf_path, out_path):
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[PDF_PAGE_INDEX]
        columns = extract_columns(page)

    out_rows = []
    for (header, pclass, psub), cells in zip(COLUMN_META, columns):
        idx = 0
        for cell in cells:
            text = cell["text"].strip()
            if not text or is_header(text):
                continue
            idx += 1
            printed_lines = text  # exactly as printed, line breaks preserved
            printed = " ".join(text.split("\n"))
            note = ""
            if "\n" in text:
                note = ("genotype wraps two printed lines inside one ruled "
                        "cell; genotype_printed_lines preserves the break, "
                        "genotype_printed joins with a single space")
            out_rows.append({
                "row_id": f"ST4-{len(out_rows) + 1:03d}",
                "st4_column": header,
                "genotype_printed": printed,
                "genotype_printed_lines": printed_lines,
                "genotype_normalized": normalize_genotype(printed),
                "genotype_key": genotype_key(printed),
                "paper_class": pclass,
                "paper_subdivision": psub,
                "cell_top": cell["top"],
                "cell_bottom": cell["bottom"],
                "parse_note": note,
                "source": "Robichaux et al. 2021, Nature; Supplementary Table 4 "
                          "(41586_2021_3898_MOESM1_ESM.pdf, PDF page 7 / printed page 6); "
                          "https://www.nature.com/articles/s41586-021-03898-1#MOESM1; "
                          "accessed 2026-11-09",
            })

    # Flag duplicates: same normalized key appearing more than once.
    by_key = {}
    for r in out_rows:
        by_key.setdefault(r["genotype_key"], []).append(r)
    for key, rs in by_key.items():
        if len(rs) > 1:
            classes = sorted({r["paper_class"] for r in rs})
            kind = ("CROSS-CLASS DUPLICATE" if len(classes) > 1
                    else "within-class duplicate")
            for r in rs:
                flag = f"{kind}: key also in {', '.join(x['row_id'] for x in rs if x is not r)}"
                r["parse_note"] = (r["parse_note"] + "; " + flag).strip("; ")

    fields = ["row_id", "st4_column", "genotype_printed", "genotype_printed_lines",
              "genotype_normalized", "genotype_key", "paper_class", "paper_subdivision",
              "cell_top", "cell_bottom", "parse_note", "source"]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    counts = {}
    for r in out_rows:
        label = r["paper_class"] + ("/" + r["paper_subdivision"] if r["paper_subdivision"] else "")
        counts[label] = counts.get(label, 0) + 1
    print(f"wrote {len(out_rows)} rows to {out_path}")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")
    dups = [r for r in out_rows if "DUPLICATE" in r["parse_note"] or "duplicate" in r["parse_note"]]
    print(f"duplicate-key rows: {len(dups)}")
    for r in dups:
        print(f"  {r['row_id']} {r['genotype_printed']!r} -> {r['paper_class']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "source/41586_2021_3898_MOESM1_ESM.pdf",
         sys.argv[2] if len(sys.argv) > 2 else "st4_catalog.csv")
