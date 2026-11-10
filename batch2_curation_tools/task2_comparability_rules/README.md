# Task 2: comparability rules engine

Prepared 2026-11-09. Candidate research utility under team review. No
label changes; does not modify existing pipeline code or data.

## Files

- `comparability.py` - the rules engine. `compare_records(a, b)` takes two
  audit-schema records (batch-1 mechanism_evidence.csv columns) and returns
  COMPARABLE / UNCERTAIN / NOT_COMPARABLE with machine-readable reason codes.
  CLI: `python comparability.py --a one_row_a.csv --b one_row_b.csv` prints JSON.
- `rules.md` - every reason code mapped to the manual check and rationale it
  came from. A rule with no justification does not ship.
- `test_comparability.py` - 44 constructed-case tests probing each rule,
  including the fail-safe cases (missing metadata -> UNCERTAIN, NaN/inf/
  non-positive rejected, ATP context, unit conversion, isogenic evidence).
  Run: `python -m unittest test_comparability -v`. All pass (2026-11-09).
  Stdlib only, no dependencies.
- `run_pair_review.py` - reruns the engine on the five audited pairs and
  diffs against the manual verdicts. Run: `python run_pair_review.py`.
- `pair_review_engine_results.csv` - engine output on P1-P5 with the
  per-pair agreement column.
- `inputs/` - copies of batch-1 `mechanism_evidence.csv`, `pair_review.csv`,
  `class_definitions.csv` so the check is self-contained and rerunnable.

## Result on the five real pairs

| Pair | Manual | Engine | Agreement |
|------|--------|--------|-----------|
| P1 (R02 vs R04) | UNCERTAIN | UNCERTAIN | MATCH (non-isogenic background; exposure unreported) |
| P2 (R03 vs R05) | UNCERTAIN | UNCERTAIN | MATCH (same structure) |
| P3 (R06 vs R07) | NOT_COMPARABLE | NOT_COMPARABLE | MATCH (grouped/censored records) |
| P4 (R04 vs R07) | NOT_COMPARABLE | NOT_COMPARABLE | MATCH (endpoint mixing; grouped record) |
| P5 (R02 vs R08) | NOT_COMPARABLE | NOT_COMPARABLE | MATCH (different compound/endpoint/system; grouped record) |

Deliberate difference in reasons, not verdicts: manual P5 listed mechanism
(covalent vs allosteric) among the differences; the engine treats mechanism
as informational only (INFO_MECHANISM_DIFFERS) and never as an excluding
reason, per the batch-2 plan.

## Fail-safe semantics (correction round, 2026-11-09)

- Only EXPLICIT differences and EXPLICIT grouped/censored/qualitative records
  exclude. Missing record_kind is U_MISSING_RECORD_KIND (UNCERTAIN), no
  longer forced into NC_GROUPED_RECORD; a missing value is U_MISSING_VALUE
  (UNCERTAIN), no longer folded into NC_CENSORED_OR_NONNUMERIC.
- A numeric value with no relation is U_RELATION_MISSING: a bare number is
  not confirmed to be a point estimate.
- NaN, infinite and non-positive concentrations are U_VALUE_UNREADABLE
  (treated as missing), never silently accepted by float parsing.
- nM/uM/mM differences are converted (INFO_UNITS_CONVERTED), never hard
  rejections; only a genuine dimension change is NC_DIFFERENT_UNITS.
- exact_genotype missing on either record -> UNCERTAIN; differing stated
  genotypes do not exclude (selectivity spans genotypes by design).
- Same named cell line is NOT isogenic evidence: cell-vs-cell pairs without
  explicit evidence get U_BACKGROUND_EVIDENCE_MISSING (UNCERTAIN).
- Purified-enzyme pairs with missing or mismatched ATP get
  U_ATP_CONTEXT_UNRESOLVED (UNCERTAIN): the engine never says COMPARABLE
  over unchecked ATP context. Cellular ATP is uncontrolled by design and
  not checked.
- Genotype parentheticals are constrained: digit-bearing ones are allele
  info and kept; digit-free ones are annotation and dropped. Blanket
  parenthesis-stripping was removed.
- Final pass: a point value is accepted only with relation exactly '='
  ('~', 'approx', garbage text abstain; Unicode <=/>= count as explicit
  censoring). Enzyme pairs additionally require source-backed context_match
  evidence on both records (status + reference, or equal structured
  buffer/construct/substrate fields); absent evidence is UNCERTAIN,
  explicit mismatch is NC_CONTEXT_MISMATCH. Assay systems the engine does
  not model (e.g. animal) can never be COMPARABLE. The units note records
  conversion eligibility only; the engine never compares magnitudes.

## Boundaries

- No pair becomes trusted because the engine says COMPARABLE; the engine only
  encodes the exclusion/uncertainty contract. Source verification stays a
  separate step.
- The engine never relabels anything and touches no dataset, split, test set
  or eval config.
- Optional ChEMBL scale-out (batch-2 plan follow-through 3) is NOT started:
  that needs coordination with Srish first, which this batch does not do.
