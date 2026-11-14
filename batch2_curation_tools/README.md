# Batch 2 core run - curation review tools

Prepared 2026-11-09. Builds on the batch-1 package
(anisha_research_20261109/). Candidate research utilities, added for team
review. Standalone: nothing here modifies existing data, splits, test
outcomes, eval configs or pipeline code. Not merge-integrated; broader
validation still needed (see REVIEW_SUMMARY.md).

## Contents

- `task1_catalog_validator/` - Robichaux 2021 Supplementary Table 4 parsed
  into `st4_catalog.csv` (139 genotypes with the paper's own class and
  subdivision assignments, printed line breaks preserved, source row per
  entry), plus `catalog_validator.py` grading any genotype-to-label mapping
  against it, `label_validation.csv` from the batch-1 class definitions
  (real claims only; synthetic fail cases live in the tests), an
  independent cross-check against the paper's Fig. 2a screen source data
  (77/77 lines consistent, 0 contradictions), 26 passing tests, and a
  README with the source/access/parse record.
- `task2_comparability_rules/` - `comparability.py` encoding the batch-1
  comparability contract as tested code (COMPARABLE / UNCERTAIN /
  NOT_COMPARABLE with justified reason codes) with fail-safe semantics:
  missing metadata abstains (UNCERTAIN), unreadable numbers are rejected,
  nM/uM are converted, enzyme pairs need checked ATP context, and same-named
  cell lines are not isogenic evidence. `rules.md` maps every code to its
  source check; 44 passing constructed-case tests; a rerun of the five
  audited pairs with verdicts matching the manual ones.
- `REVIEW_SUMMARY.md` - what was built, what it found, what it does not do.

## Test status

- task1: `python -m unittest test_catalog_validator -v` - 26 tests, all pass.
- task2: `python -m unittest test_comparability -v` - 44 tests, all pass.
- All runtime code is Python stdlib only; re-extracting the archived sources
  (`parse_st4.py`, `screen_crosscheck.py`) needs pdfplumber/openpyxl, and
  both output CSVs are committed here so re-extraction is optional.

## Boundaries kept

Optional follow-through tasks (ChEMBL cross-check, ATP-correction rulebook)
were not started: the plan gates new public harvesting on coordinating with
Srish first. The 75 blank-class frozen rows were not classified (needs the
frozen pair table; follow-through). No label or pair became trusted; the
code grades and abstains, it never relabels silently.
