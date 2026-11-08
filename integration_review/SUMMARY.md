# Integration Review Summary

Run scope: non-destructive audit only. No source data, package code, `PLAN.md`, or downloaded input files were edited; no model fitting or training-data replacement was performed.

## Input Validation
- `final_activities.tsv`: 2899 rows, schema `OK`, row count `OK` (expected 2899).
- `matched_pairs.tsv`: 917 rows, schema `OK`, row count `OK` (expected 917).
- `kinetic_anchors.tsv`: 44 rows, schema `OK`, row count `OK` (expected 44).
- Input checksum verification after the run: UNCHANGED.

## Existing Data Discovery
- 2,351-candidate count table: `Data/00-egfr_capstone_data_package_v2/egfr_chembl37_wt_mutant_pairs_v3c.csv` with 2351 rows.
- No additional 2,351-row ambiguity was detected by row count; pair-like filenames are still inventoried separately.

## Activity Overlap
- Document-level overlap: 85 of 85 acquired ChEMBL documents appear in existing document fields.
- Compound-level overlap: 1004 of 1004 acquired molecule IDs appear in existing compound fields.
- Record-level exact matches: 688 match rows covering 688 acquired rows.
- Record-level partial/ambiguous matches: 11721 match rows covering 2134 acquired rows.
- Missing IDs were treated as unknown, not as evidence of novelty; same paper alone or same compound alone was not used as duplicate evidence.

## WT-Mutant Pair Audit
- `assay_method_flag` `missing_both`: 858 pairs.
- `assay_method_flag` `recorded_agreement`: 58 pairs.
- `assay_method_flag` `recorded_disagreement`: 1 pairs.
- `atp_condition` `missing_both`: 911 pairs.
- `atp_condition` `missing_one_arm`: 6 pairs.
- `data_validity` `missing_both`: 900 pairs.
- `data_validity` `missing_one_arm`: 17 pairs.
- `relation` `missing_both`: 12 pairs.
- `relation` `missing_one_arm`: 22 pairs.
- `relation` `recorded_agreement`: 693 pairs.
- `relation` `recorded_disagreement`: 190 pairs.
- `standard_units` `missing_both`: 12 pairs.
- `standard_units` `missing_one_arm`: 22 pairs.
- `standard_units` `recorded_agreement`: 883 pairs.
- Recorded agreement is only a field-level observation. Matching recorded fields do not prove full experimental comparability, and missing ATP on both arms is reported as missing, not a match.

## Kinetic Anchors
- `kinetic_measurement`: 39 rows.
- `mechanism_experiment_condition`: 1 rows.
- `potency_assay_condition`: 4 rows.
- Candidate condition links to activity records: 0 rows, limited to mapped paper/document plus genotype plus assay-method evidence.
- Kinetic parameters and mechanism-experiment conditions were not broadcast onto activity records; unresolved links remain in `unresolved_joins.tsv`.

## Unresolved Joins
- Total unresolved join/audit notes: 122.
- `activity_overlap`: 77.
- `kinetic_anchor_linking`: 44.
- `pair_arm_metadata`: 1.

## Output Files
- `input_checksums_initial.tsv`
- `input_checksums_final.tsv`
- `input_checksum_verification.tsv`
- `input_schema_counts.tsv`
- `working_final_activities.tsv`
- `working_matched_pairs.tsv`
- `working_kinetic_anchors.tsv`
- `data_table_inventory.tsv`
- `field_inventory.tsv`
- `existing_document_id_inventory.tsv`
- `document_overlap.tsv`
- `compound_overlap.tsv`
- `record_exact_matches.tsv`
- `record_partial_ambiguous_matches.tsv`
- `matched_pair_arm_audit.tsv`
- `matched_pair_condition_status_by_pair.tsv`
- `matched_pair_condition_status.tsv`
- `kinetic_anchor_index.tsv`
- `kinetic_anchor_candidate_links.tsv`
- `unresolved_joins.tsv`
- `SUMMARY.md`
