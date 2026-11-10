# Batch 2 review summary - 2026-11-09 (corrected, second pass)

Candidate tools under review; not integrated into the pipeline. This summary supersedes the first
version: the review pass found one wrong claim (Ex19del) and several
fail-safe gaps in the comparability engine, all fixed and re-tested here.

## What was built

**Task 1 - paper-catalog validator.** Robichaux 2021 Supplementary Table 4
was fetched from the article page (reachable without institutional access on
2026-11-09; archived copy retained in the original review ZIP, not
committed here) and parsed cell-by-cell into
`st4_catalog.csv`: 139 genotype entries with the paper's own class (34
Classical-Like, 60 PACC, 20 Ex20ins Near-loop, 5 Far-loop, 13 T790M-like-3S,
7 3R), subdivision only where the supplement states it, the original
printed line breaks preserved per row (`genotype_printed_lines`), and a
source row for each entry. `catalog_validator.py` grades any
genotype-to-label mapping against it: PAPER_CONFIRMED / CONFLICT /
AMBIGUOUS_IN_CATALOG / UNKNOWN, with paper classes and subdivisions graded
as separate claims. Normalization is conservative (case, whitespace,
`/ + ,` separators, component order) and never rewrites spellings:
"E746-A750del", "L747_K754del-insATSPE" and wildcards like G719X stay
UNKNOWN by design. Insertion suffixes bind to their position token so a
wrapped suffix can never reorder into a free-standing allele. UNKNOWN
verdicts carry informational near-miss notes that are not matches.

**Independent validation.** The parse is not trusted on its own cells: the
paper's Fig. 2a screen source data (76 Ba/F3 lines with assigned Groups,
MOESM4 xlsx, archived) was cross-checked against the catalog. 71/77 lines
match by direct key with the same class, 6 more via spelling variants whose
identity is documented per case in Supplementary Table 7, 0 contradictions,
0 missing. This also proves the wrapped-cell reading: two-line cells are
single genotypes, and the row segmentation is the paper's own grid.

**Task 2 - comparability rules engine.** `comparability.py` turns the
batch-1 comparability contract into tested code: given two audit records it
returns COMPARABLE / UNCERTAIN / NOT_COMPARABLE with reason codes, each code
justified in `rules.md`. Fail-safe semantics after the correction round:
only explicit differences and explicit grouped/censored records exclude;
missing metadata (record kind, value, relation, genotype, ATP, units)
yields UNCERTAIN, never NOT_COMPARABLE and never a silent pass; NaN,
infinite and non-positive concentrations are unreadable; nM/uM/mM are
converted, not rejected; a same-named cell line is not isogenic evidence;
enzymatic pairs with missing or mismatched ATP can never be COMPARABLE, and
enzyme pairs additionally need source-backed context_match evidence
(buffer/construct/substrate) on both records - the audit schema carries no
such column, so real enzyme pairs default to UNCERTAIN until someone adds
that evidence. A point value counts only with relation exactly '='. Assay
systems the engine does not model (animal, anything new) can never be
COMPARABLE. Mechanism differences stay informational only and never exclude
a pair. Known limitation: the context gate's evidence field is new and no
batch-1 record carries it, which is deliberate - it makes the unchecked
context visible instead of silently passing it.

## Findings worth your attention

1. **Ex19del, corrected.** The bare string "Ex19del" is not standalone in
   ST4, but the Ex19del line IS present, printed as the two-line cell
   "Ex19del / E746_A750del" in Classical-Like (ST4-010; ST7 names the same
   line "Ex19del (E746_A750del)"; the screen source data lists "Ex19del" as
   Classical-Like). Your classical-like example is therefore paper-supported
   via that entry. The exact batch-1 string "Ex19del (e.g. E746-A750del)"
   still does not match verbatim (hyphen spelling the paper does not use),
   and a bare "Ex19del" probe grades UNKNOWN with a near-miss pointer to
   ST4-010. (The first pass of this summary claimed there was no Ex19del row
   at all; that was wrong.)
2. **The paper contradicts itself once.** "E746_A750del A647T" is printed
   under both Classical-Like and PACC in ST4. The validator flags it
   AMBIGUOUS_IN_CATALOG instead of picking one. Also "G719A S768I" appears
   twice within PACC (harmless duplicate).
3. **Your three flagged families:**
   - C797S+T790M: no bare "C797S T790M" in ST4, but both T790M+C797S
     compounds the paper lists are 3R - consistent with your REVIEW
     hypothesis, still not a per-genotype assignment for the 36 blank rows.
   - L858M+T790M: "L858M" appears nowhere in ST4 (all L858 entries are
     L858R). Supports your curation flag; do not read it as L858R.
   - Ex20ins: only exact insertions are classified (20 near-loop, 5
     far-loop); the coarse label cannot be mapped, as you concluded.
4. **Position-dependent assignment:** "Ex19del T790M L792H" is 3R but
   "L858R T790M L792H" is 3S - same resistance mutation, different class by
   backbone. A bare "T790M L792H" claim stays UNKNOWN.
5. **Named PACC examples:** S768I, L718Q, L747P, E709K/G719S confirmed
   against the paper; G719X/L747X/L792X (wildcards) and standalone T854I /
   G796S (compounds only) come back UNKNOWN - they should not be cited as
   ST4-backed standalone genotypes. Near-miss notes on UNKNOWNs point at
   the compound entries but are explicitly not matches.
6. **Comparability engine:** all five audited pairs still reproduce their
   manual verdicts (P1/P2 UNCERTAIN, P3/P4/P5 NOT_COMPARABLE) under the new
   fail-safe semantics. The one deliberate difference is reasons, not
   verdicts: manual P5 listed mechanism among the differences; the engine
   never excludes on mechanism (plan rule).
7. **Real vs synthetic data.** label_validation.csv now contains real claims
   only (16 confirmed, 1 catalog ambiguity, 18 unknown, 0 conflicts). The
   synthetic conflict probe from the first pass was removed; synthetic fail
   cases live only in the test suites.

## Test status

70 tests total, all passing (26 + 44), including the independent screen
cross-check and the fail-safe cases. Stdlib-only code at runtime; pdfplumber
and openpyxl needed only to re-extract the archived sources.

## Not done (by design)

- No classification of the 75 blank frozen rows (needs the frozen pair
  table; follow-through).
- No ChEMBL cross-check or ATP rulebook (optional follow-through; new public
  harvesting needs coordinating with Srish first).
- No relabeling; no changes to existing data, splits, eval configs or
  pipeline code.
