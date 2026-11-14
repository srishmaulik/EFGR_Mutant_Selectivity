# Task 1: paper-catalog validator (Robichaux 2021 Supplementary Table 4)

Prepared 2026-11-09. Candidate research utility under team review. No
relabeling; does not modify existing pipeline code or data.

## Source and access record

- Article: Robichaux et al. 2021, "Structure-based classification predicts
  drug response in EGFR-mutant NSCLC", Nature.
  https://www.nature.com/articles/s41586-021-03898-1
- Supplement: "Supplementary Tables" PDF (contains Supplementary Tables 1-7),
  downloaded 2026-11-09 from the article page's MOESM1 link:
  https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03898-1/MediaObjects/41586_2021_3898_MOESM1_ESM.pdf
  Archived copy retained in the original review ZIP; not committed here
  (947 KB binary). Re-fetch from the MOESM1 link above if re-extraction is
  needed.
- Supplementary Table 4 is PDF page 7 (printed page 6): "List of EGFR
  mutations and assigned subgroups used in manuscript".
- The supplement was reachable without institutional access on 2026-11-09.
  No access block was encountered or worked around.

## Parse method and parse caveats

- The table body has NO horizontal rules between rows (rules exist only at
  the header bands and the table foot). Cell identity comes from the
  vertical ruling segments, whose y-boundaries align identically across all
  7 columns (a shared row grid: each ruled row holds exactly one mutation
  per column). Two printed lines inside one ruled cell are ONE genotype
  wrapped by layout, not two entries. This was independently confirmed
  against the paper's own machine-readable screen data (see "Independent
  validation" below): compound genotypes that exist only as wrapped 2-line
  cells (e.g. "Ex19del\nT790M") match single Ba/F3 lines in the screen data
  with the expected class.
- Wrapped lines are joined with a single space in `genotype_printed`; the
  original printed line breaks are preserved per row in
  `genotype_printed_lines` (`\n`-separated) so the printed form is never
  lost. The paper writes these variants both ways ("E709_T710del insD" with
  a space in Supplementary Table 7, "E746_T751delinsV" without one in
  Supplementary Table 2), so matching is whitespace/case-insensitive and
  component-order-invariant, and insertion suffixes bind to their position
  token (see below).
- All 139 genotype cells parsed; no cell was dropped. Rows that could not be
  parsed: none. Four rows carry duplicate flags in `parse_note`:
  - "E746_A750del A647T" is printed under BOTH Classical-Like (ST4-007) and
    PACC (ST4-043) - a cross-class duplicate in the paper itself. The
    validator reports it as AMBIGUOUS_IN_CATALOG and never picks one.
  - "G719A S768I" is printed twice within PACC (ST4-054, ST4-055).
- Spot-verified against the rendered page image and cross-checked against
  Supplementary Table 7 (vector list) for wrap-join conventions
  (e.g. "N771dupN G724S", "D770_N771insY H773Y" style).
- The two PACC print columns are layout columns of one class, not
  subdivisions. Subdivisions are recorded only where ST4 states them
  (Ex20ins: Near-loop/Far-loop; T790M-like: 3S/3R).

## Independent validation (correction round)

The parse is not validated only against itself. The Fig. 2a screen source
data (76 Ba/F3 lines with paper-assigned Groups, MOESM4 xlsx archived in
`source/`) was cross-checked against the catalog: 71/77 lines match catalog
keys directly with the same class/subdivision, 6 more match through
spelling variants whose identity is documented per case in Supplementary
Table 7 (e.g. screen "A767insASV" = ST4 "A767_V769dup ASV" = ST7 vector
"A767insASV", Addgene #32066), and there are 0 contradictions and 0 missing
lines. The wrapped-cell reading is proven by this check: compound genotypes
that exist in ST4 only as two-line wrapped cells (e.g. "Ex19del\nT790M")
appear as single screen lines with the matching class.

## Files

- `st4_catalog.csv` - 139 rows: row_id, st4_column, genotype_printed,
  genotype_printed_lines, genotype_normalized, genotype_key, paper_class,
  paper_subdivision, cell coordinates, parse_note, source. Paper classes
  only; the project's 3S and 3R labels stay separate claims that the
  validator grades.
- `catalog_validator.py` - grades any genotype-to-label CSV against the
  catalog. Stdlib only. See module docstring for the verdict definitions.
  Normalization is conservative: case/whitespace/separator/order only, and
  insertion suffix tokens (ins/dup/delins tails and bare residue strings
  like ASV/SVD/NPG) BIND to the preceding position token, so a wrapped
  insertion suffix can never be reordered into a free-standing allele.
  Unsupported spellings are never guessed into alleles. UNKNOWN verdicts
  carry informational near-miss notes (e.g. bare "Ex19del" points to the
  catalog's "Ex19del E746_A750del" entry) that are explicitly NOT matches.
- `parse_st4.py` - rebuilds the catalog from the archived PDF (needs
  pdfplumber at extraction time only).
- `probes_class_definitions.csv` - the genotype strings named in batch-1
  `class_definitions.csv` (kept as written, including its spellings), plus
  the three flagged unlabeled families and a few clearly-marked added anchors.
- `label_validation.csv` - validator output on those probes, with the
  family/probe context merged back in.
- `screen_crosscheck.py` / `screen_crosscheck.csv` - independent validation
  of the parse against the paper's Fig. 2a source data
  (`source/41586_2021_3898_MOESM4_ESM.xlsx`, 76 Ba/F3 lines with Group
  assignments). Result: 77 screen lines, 71 consistent by direct key, 6
  consistent via documented spelling variants (identity per Supplementary
  Table 7's vector list), 0 contradictions, 0 missing. The cross-check is
  independent evidence: it does not trust the parse's own cells.
- `test_catalog_validator.py` - 26 tests. Anchors are selected from the
  parsed supplement and checked against their actual ST4 rows; the screen
  cross-check results are asserted as their own test class; no assumed
  mappings; wildcards and unsupported spellings must stay UNKNOWN.
  Run: `python -m unittest test_catalog_validator -v`. All pass (2026-11-09).

## What the validator found (probe run)

Verdict counts: 16 PAPER_CONFIRMED, 0 CONFLICT, 1 AMBIGUOUS_IN_CATALOG,
18 UNKNOWN. (The earlier run's single CONFLICT came from a deliberately
wrong synthetic probe; synthetic fail cases now live only in the test
suite, so label_validation.csv contains real claims only.)

Catalog findings that matter for the class work:

1. Exon 19 deletions: the bare STRING "Ex19del" is not standalone in ST4,
   but the Ex19del line IS present, printed as the two-line cell
   "Ex19del\nE746_A750del" in Classical-Like (ST4-010; Supplementary Table
   7 names the same line "Ex19del (E746_A750del)", and the Fig. 2a screen
   source data lists "Ex19del" as Classical-Like). So the batch-1
   classical-like example is paper-supported via that entry, while the
   exact batch-1 string "Ex19del (e.g. E746-A750del)" still does not match
   verbatim: it uses a hyphen spelling the supplement does not use, and a
   bare "Ex19del" probe grades UNKNOWN with a near-miss note pointing to
   the ST4-010 entry. (Correction: the first version of this README claimed
   there was no Ex19del row at all; that was wrong - the wrapped two-line
   cell is the row.)
2. The three flagged unlabeled families, as families:
   - C797S+T790M: no bare "C797S T790M" string exists in ST4, but the two
     T790M+C797S-containing genotypes it does list ("Ex19del T790M C797S",
     "L858R T790M C797S") are both T790M-like-3R. Consistent with the
     batch-1 REVIEW hypothesis (plausibly 3R), still not a per-genotype
     assignment for the 36 blank rows - those stay REVIEW.
   - L858M+T790M: "L858M" does not appear anywhere in ST4 (the catalog's
     L858 entries are all L858R compounds). The catalog supports the
     existing flag: unusual genotype string, curate against source document
     CHEMBL3091333 before use; do not silently read it as L858R.
   - Ex20ins: the coarse string "Ex20ins" is not in ST4; the catalog lists
     20 Near-loop and 5 Far-loop exact insertions. Mapping any data row
     needs its exact insertion sequence, as batch 1 already concluded.
3. Named PACC examples resolve only where they are exact: S768I, L718Q,
   L747P and E709K/G719S confirm; G719X/L747X/L792X (wildcards), T854I and
   G796S (present only inside compound genotypes) come back UNKNOWN. The
   65 rule-extension PACC labels can now be screened the same way once the
   frozen pair table is available (follow-through, not done here).
4. T790M+L792H is position-dependent in the paper: "Ex19del T790M L792H" is
   3R but "L858R T790M L792H" is 3S - a bare "T790M L792H" claim stays
   UNKNOWN rather than being guessed.

## What this task does not promise

Classifying the 75 individual blank-class frozen-pair rows needs the frozen
pair table from the repo; that row-level join is follow-through. The
validator grades labels; it never relabels.
