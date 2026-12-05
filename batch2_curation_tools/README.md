# Batch 2: catalog validator + comparability engine

Two candidate research utilities, not yet wired into the main pipeline:

- `task1_catalog_validator/` — grades any genotype-to-class mapping against
  a hand-parsed, independently cross-checked copy of Robichaux 2021's
  Supplementary Table 4. Used by `m3_class_aware/class_mapper.py` instead
  of re-parsing genotypes.
- `task2_comparability_rules/` — turns the batch-1 comparability contract
  (when are two potency records allowed to be compared at all) into tested
  code with machine-readable reason codes.

Both are pure Python stdlib at runtime (pdfplumber/openpyxl are only needed
if you want to re-extract the archived PDF/xlsx sources from scratch) and
ship with their own unit tests — see each subfolder's README for exact
commands. `REVIEW_SUMMARY.md` is the write-up from the review pass that
checked both tools against the real paper and the real audit data; read
that first if you want the findings rather than the implementation.
