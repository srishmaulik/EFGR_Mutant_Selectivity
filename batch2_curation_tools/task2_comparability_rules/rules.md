# Comparability rules - every coded rule and its justification

Prepared 2026-11-09. Each rule traces to a manual check from batch 1
(pair_review.csv P1-P5, mechanism_limits.md) or to the batch-2 plan itself.
A rule with no justification does not ship.

Verdict precedence: any `NC_*` code -> NOT_COMPARABLE; else any `U_*` code ->
UNCERTAIN; else COMPARABLE. `INFO_*` codes never affect the verdict.

Fail-safe semantics (correction round): only EXPLICIT differences and
EXPLICIT grouped/censored/qualitative records exclude. Missing metadata
yields UNCERTAIN, never NOT_COMPARABLE; a missing value yields UNCERTAIN,
never a silent pass; NaN, infinite and non-positive concentrations are
unreadable and treated as missing.

## Excluding rules (NOT_COMPARABLE)

| Code | Rule | Traces to |
|------|------|-----------|
| NC_GROUPED_RECORD | A record EXPLICITLY typed `grouped_or_qualitative_observation` cannot serve as a measurement arm in a record-level pair. Grouped checks stay qualitative. A MISSING record_kind is not grouped; it is U_MISSING_RECORD_KIND (UNCERTAIN). | P3 manual verdict (both arms grouped/censored: "a censored, grouped arm cannot support a quantitative selectivity value S; qualitative direction only"); batch-1 record_kind typing. |
| NC_CONTEXT_MISMATCH | Enzymatic pair with an EXPLICIT context mismatch: a record asserting context_match status "mismatched", or structured context fields (buffer/construct/substrate) stated on both sides and differing. An explicit difference excludes; absent evidence is U_CONTEXT_UNRESOLVED instead. | Final review pass: the context gate must be able to exclude on evidence, not only abstain. |
| NC_DIFFERENT_COMPOUND | Different compounds cannot form a potency pair. Combination records (e.g. "EAI045 + cetuximab") are not the single agent (R09 note: EAI045 alone is not a single-agent cellular/in-vivo result). Aliases printed in the same record (e.g. "AZD9291 (osimertinib)") are recognized; no external synonym table is assumed. | P5 manual verdict (AZD9291 vs EAI045). |
| NC_DIFFERENT_ENDPOINT | Different endpoints (e.g. Sytox proliferation IC50 vs phospho-EGFR ELISA IC50) cannot be compared. Endpoint mixing is the failure mode the project contract forbids. | P4 manual verdict; review_checklist.md "Endpoints were never mixed". |
| NC_DIFFERENT_ASSAY_SYSTEM | Cell vs purified enzyme vs animal are different measurements. | P5 manual verdict (cell proliferation vs purified-enzyme HTRF). |
| NC_DIFFERENT_UNITS | Both units present, different, and NOT convertible within the concentration dimension (e.g. nM vs 'fold change'). Convertible differences (nM/uM/mM) are normalized before comparison and reported as INFO_UNITS_CONVERTED; a unit difference alone never excludes. | Correction-round fix: nM and uM are the same dimension; rejecting them was a false exclusion. Only a genuine dimension change makes the numbers incommensurable. |
| NC_CENSORED_OR_NONNUMERIC | An EXPLICIT censored relation (`<`, `>`, `<=`, `>=`) or an EXPLICIT non-numeric value (range "480-1865", qualitative "low nanomolar") on a single-arm record cannot support a quantitative comparison. Distinct from a MISSING value, which is U_MISSING_VALUE (UNCERTAIN): an explicit bound is positive knowledge that no point value exists; a blank tells us nothing. | P3 manual verdict; mechanism_limits.md S convention ("must never be computed ... with a censored arm"). |

## Uncertainty rules (UNCERTAIN - never a forced verdict)

| Code | Rule | Traces to |
|------|------|-----------|
| U_MISSING_FIELD | compound_name, endpoint, assay_system, units or exact_genotype missing/`not_reported` on either record. A missing field cannot confirm sameness, and the engine does not guess it. A missing genotype means the assayed construct itself is unknown; differing stated genotypes do NOT exclude (selectivity comparisons span genotypes by design). | Batch-2 plan: "unknown or missing fields yield UNCERTAIN rather than a forced verdict"; correction-round review: COMPARABLE over a missing genotype is an over-claim. |
| U_MISSING_RECORD_KIND | record_kind absent on either record: the engine cannot confirm the record is a single-arm measurement, so it abstains instead of assuming either way. | Correction-round fix: previously a missing record_kind was treated as grouped (forced NOT_COMPARABLE). |
| U_MISSING_VALUE | A single-arm record states no value: there is no number to compare, so no quantitative verdict is possible. Never silently accepted. | Correction-round fix: previously a missing value was folded into NC_CENSORED_OR_NONNUMERIC (forced NOT_COMPARABLE). |
| U_RELATION_MISSING | A point value is accepted only with relation exactly `=`. A numeric value whose relation is missing or anything else (`~`, `approx`, garbage text) cannot be confirmed as a point estimate; it could be a bound. Unicode censoring (`\u2264`, `\u2265`, `\u226a`, `\u226b`) is treated as explicit censoring (NC_CENSORED_OR_NONNUMERIC), not as a point value. | Correction-round addition: a bare number is not evidence of a point measurement; final pass tightened acceptance to relation exactly `=`. |
| U_VALUE_UNREADABLE | value parses as NaN, +/-inf, or a non-positive concentration. Physically meaningless here and treated as missing. | Correction-round addition: Python's float() accepts 'nan'/'inf'; the engine must not. |
| U_ATP_CONTEXT_UNRESOLVED | Both records are purified-enzyme measurements and ATP concentration is missing/unreadable on either record, or stated ATP differs between them. Enzymatic potency of ATP-competitive compounds is ATP-dependent, so unchecked or mismatched ATP context blocks COMPARABLE. Cellular ATP is intracellular and uncontrolled by design (R01 note), so cell pairs are not checked. | Correction-round review: the engine must not say COMPARABLE for purified-enzyme records with mismatched ATP or missing conditions. |
| U_CONTEXT_UNRESOLVED | Enzymatic pair without source-backed context_match evidence on BOTH records. Matched ATP and exposure are not enough: buffer, construct and substrate also define the measurement, and the audit schema does not carry them. Passing requires either {"status": "matched", "reference": "<source>"} on both records or all three structured fields (buffer/construct/substrate) stated and equal. Absent or one-sided evidence abstains. | Final review pass: enzyme pairs with same ATP/exposure but unchecked buffer/construct/substrate were slipping to COMPARABLE. |
| U_ASSAY_SYSTEM_UNSUPPORTED | Both records use an assay system the engine does not model (anything outside cell / purified enzyme / biochemical, e.g. animal). The engine cannot gate what it cannot check, so it abstains. | Final review pass: unsupported systems must not slip to COMPARABLE. |
| U_BACKGROUND_EVIDENCE_MISSING | Both records name the SAME cell line but the audit schema carries no evidence that the two lines are an isogenic pair. A shared name is not evidence: drift, subclones and vendor batches make same-name lines non-isogenic in practice. | Correction-round review: "same named cell line doesn't prove isogenic - need evidence-backed metadata". |
| U_NONISOGENIC_BACKGROUND | Both records state cell backgrounds and they differ (e.g. H1975 vs Calu3): a potency difference then mixes genotype with cell-line context. | P1 and P2 manual verdicts ("not an isogenic pair, so a potency difference mixes genotype with cell-line context"). |
| U_BACKGROUND_UNRESOLVED | Cell assay where at least one record does not state its cell background, so isogenicity cannot be checked. | Same P1/P2 rationale; absence of evidence is not evidence of isogenicity. |
| U_EXPOSURE_UNRESOLVED | Exposure/preincubation differs or is not reported on either record. Cellular potencies mix exposure duration with mechanism; two cellular IC50s with different exposure times are not the same measurement, especially for a covalent compound. | mechanism_limits.md "Exposure time" section; R01-R05 exposure caveats. |

## Informational only (never excludes)

| Code | Rule | Traces to |
|------|------|-----------|
| INFO_MECHANISM_DIFFERS | Records' own extraction notes state different mechanism keywords (covalent/irreversible/allosteric/ATP-competitive/reversible). Reported as a note; it conditions whether a later ATP-based potency conversion is meaningful, never whether the pair is comparable. Detection is keyword-based on each record's own `extraction_note`; a note that only references another record ("same mechanism ... as R01") does not propagate keywords. | Batch-2 plan boundary: "A difference in mechanism ... never excludes a pair by itself. Mechanism only conditions whether an ATP-based potency conversion is meaningful later." |
| INFO_UNITS_CONVERTED | Units differ but live in the same concentration dimension (nM/uM/mM); the note records conversion ELIGIBILITY only. The engine never compares value magnitudes, so the note does not claim a computation it did not do. Never an exclusion. | Correction-round review: "nM/uM unit differences are convertible - normalize explicitly or UNCERTAIN, not hard reject"; final pass: note must not claim computation absent returned values. |

## Genotype recognition (used by same_genotype / background parsing)

- Component order and separator variants of the same compound mutation are
  recognized ("Ex19del T790M" == "T790M/Ex19del" == "T790M+Ex19del").
- Spelling is never rewritten: "E746-A750del" does not match "E746_A750del",
  wildcards (G719X) match nothing but themselves. This mirrors the batch-2
  plan's "no assumed mappings, and no wildcard strings such as G719X treated
  as exact genotypes" and the catalog validator's normalization.
- Cell-line context ("in H1975 cells") is parsed out of the genotype string
  and compared as background, not as allele.
- Parentheticals are constrained: a parenthetical whose content contains a
  digit is allele information and its contents are kept as components
  ("Ex19del (E746_A750del)" does NOT reduce to bare "Ex19del"; "S768dupSVD
  (+/V769M)" keeps V769M); a digit-free parenthetical is annotation and is
  dropped. The previous blanket parenthesis-stripping could erase allele
  information and was removed in the correction round. Unparsed prose stays
  as tokens: two records match only when their actual tokens match.

## Engine vs manual verdicts on the five audited pairs

All five engine verdicts MATCH the manual ones (see
pair_review_engine_results.csv). One deliberate difference in reasons, not
verdicts: the manual P5 reasons list "different mechanisms (irreversible
ATP-site covalent vs allosteric)" among the differences; the engine never
codes mechanism as an excluding reason (plan rule), so P5's engine exclusion
rests on compound, endpoint, assay system and record kind only.
