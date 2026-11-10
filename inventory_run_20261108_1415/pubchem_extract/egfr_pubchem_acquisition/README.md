# EGFR public-data acquisition package

Date: 2026-11-08
Source: PubChem BioAssay public records (https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{AID}/JSON), 262 assay JSONs in raw_assays/, plus two mapping CSVs built from PubChem substance/compound lookups.
Your own dataset is not part of this package and is unchanged.

## What this is

A reproducible inventory of public EGFR biochemical measurements and the candidate
reference/construct combinations that can be formed from them, built by one
deterministic script (`build_egfr_candidates.py`, Python 3 standard library only).

## What was acquired

- 262 raw PubChem assay records (`raw_assays/aid_*.json`), hashed in `outputs/inputs_manifest.csv`.
- 15,404 deduplicated numeric EGFR IC50 rows (`outputs/rows_v2.csv`), after:
  24,491 records -> 48,610 numeric values -> drop 737 non-IC50 endpoints,
  16,582 off-target rows, 4 unmapped substances, 15,883 duplicate unit
  representations (PubChem stores each value twice: uM and nM; one copy kept).
- 2,994 candidate reference/construct combinations (`outputs/candidate_pairs_v2.csv`)
  covering 1,074 compounds (CID), 1,078 substances (SID), 40 cited patent documents.
  - 2,462 same-assay / 532 cross-assay.
  - 810 are flagged multi-reference-context (more than one distinct unbracketed-EGFR
    reference value for the same substance + patent document).

## What this is NOT

- The candidate combinations are cross-products of existing measurement rows.
  They are not new measurements, not new labels, and not training examples.
  2,994 combinations come from 2,457 unique (compound, construct) keys and 2,612
  unique (compound, construct, assay, value) keys - they are not independent
  measurements.
- No training-ready pair set is claimed. No data-size multiplier is claimed.

## Caveats that must travel with any use of these files

- Reference rows are unbracketed "Epidermal growth factor receptor" = depositor
  WT-putative. Primary-source wild-type confirmation is not established.
- A value with no ">"/"<" qualifier means no bound was recorded; it does not mean
  the value is exact. 1,107 pair attempts were blocked because at least one side
  carried a bound (the stage counter S3_censored_row_sides = 1,533 counts row
  sides within those attempts, not pairs).
- Bin/range legend status is unresolved. The script flags bin language found in raw
  assay text (8 assays "detected", 254 "not_detected"). "not_detected" means no bin
  language was found in the text fields inspected; it does not establish the assay
  is not binned, and the sensitivity of text detection is unknown. A separate
  value-distribution check flags a disjoint set of assays, so binning status should
  be treated as unknown throughout.
- Same-assay does not certify same experimental context. At least one source assay
  mixes enzymatic and cellular values under one title (AID 1919856).
- Construct brackets parse depositor strings only. Deletion-range notations
  (e.g. del746-750 as deposited segments) and mixed deletion-range+point strings
  are flagged via construct_note; they do not establish a clinical genotype
  (e.g. Ex19del) without primary-source confirmation.
- Patent grouping uses raw document identifiers from each assay's own xref fields.
  A document identifier is not a patent family; cross-citation ambiguity is preserved.

## Reproduce

```
cd egfr_pubchem_acquisition
python3 build_egfr_candidates.py
```

Expected output hashes (sha256):
- outputs/rows_v2.csv: 6d9dd1a2d9d54500dc7e184ce22566e102ca05159d5523d290c0280731d8e4ce
- outputs/candidate_pairs_v2.csv: c7aaad26bcb4912f776b1ad7572d9895597c9a61efe018cca11104300ff6a795
- outputs/inputs_manifest.csv: 79c9a17271783485fac5d1b28f66d8c268167f33830a7eb4bd23a123ad8c7ce9
- outputs/stage_counts.json: fcfb30e15da19a8259cebcda884a1e355a649a29fd9aec082e69c4d69aa8a714

## Provenance

- Raw assay records: PubChem BioAssay JSON API, fetched 2026-11-08.
- pubchem_sid_structures_v2.csv: substance -> compound (CID), InChIKey, SMILES (PubChem PUG REST).
- pubchem_nonchembl_manifest_v2.csv: assay manifest (AID, patent citations, scope, source);
  4 assays have patent IDs in the raw xref that this manifest missed; the script uses the
  raw xref and counts the mismatches (S0_patent_manifest_mismatch).
- Unit codes: 5 = uM, 6 = nM (ftp.ncbi.nlm.nih.gov/pubchem/specifications/pubchem.asn).
