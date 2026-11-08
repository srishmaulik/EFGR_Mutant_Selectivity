# Audit Report

Training-ready verified primary set: NO
RDKit available: NO

## STEP 0 - Schema Check
Pairs file: Data/00-egfr_capstone_data_package_v2/egfr_chembl37_wt_mutant_pairs_v3c.csv
Pairs rows: 2351
Pairs columns (27): molecule_chembl_id, molecule_pref_name, document_chembl_id, document_year, standard_type, genotype, robichaux_class, class_source, mut_pchembl, ref_pchembl, delta_pchembl, ref_is_explicit_wt, mut_assay, ref_assay, mut_atp_nM, ref_atp_nM, mut_activity_id, ref_activity_id, covalent_warhead, covalent_name_flag, doc_verified_atp_nM, doc_atp_source, doc_atp_uniformity, atp_arm_scope, endpoint_origin, atp_annotated_screen_status, screen_status_note
Labeled file: Data/00-egfr_capstone_data_package_v2/egfr_chembl37_labeled.csv.gz
Labeled rows: 55115
Labeled columns (29): activity_id, source, molecule_chembl_id, molecule_pref_name, canonical_smiles, standard_type, standard_relation, standard_value, standard_units, pchembl_value, assay_chembl_id, assay_type, bao_label, assay_confidence_score, assay_description, assay_variant_mutation, genotype, genotype_source, robichaux_class, class_source, atp_conc_nM, atp_raw, document_chembl_id, document_journal, document_year, data_validity_comment, potential_duplicate, covalent_warhead, covalent_name_flag
RDKit import failed: ModuleNotFoundError: No module named 'rdkit'
RDKit is needed to verify SMILES parsing. SMILES parse checks were skipped and outputs are NOT training-ready.

## STEP 1 - Per-Arm Activity Metadata
Labeled activity_id values appearing more than once: 0
mut arms failing to match activity_id: 0
mut molecule_chembl_id content mismatches: 0
mut assay_chembl_id content mismatches: 0
ref arms failing to match activity_id: 0
ref molecule_chembl_id content mismatches: 0
ref assay_chembl_id content mismatches: 0

## STEP 2 - Arm Consistency
mut arm standard_type counts: IC50: 1812; Kd: 366; Ki: 173
ref arm standard_type counts: IC50: 1812; Kd: 366; Ki: 173
Rows failing per-arm IC50 endpoint check: 539
Unit combinations found:
- nM / nM: 2351
Rows failing unit compatibility: 0
Rows with source-classified context_conflict: 1
Rows with context uncertainty or missing context: 2351

## STEP 3 - Verify Target
Rows with non-numeric or non-finite pChEMBL/delta values: 0
Rows with delta mismatch beyond 1e-6: 0

## STEP 4 - Label Exactness
Exact-label rows (= on both arms): 2351
Non-exact/censored candidate rows: 0
Relation combinations:
- = / =: 2351

## STEP 5 - SMILES
Rows where mut/ref joined canonical_smiles disagree: 0
Molecules with >1 distinct non-empty canonical_smiles in labeled file: 0
Rows with empty canonical_smiles after join: 0
RDKit unavailable: applied non-empty SMILES check only; parse verification skipped.

## STEP 6 - Duplicates
Semantically identical duplicate rows dropped from primary eligibility: 0
Rows with identical activity IDs but differing values/metadata: 0
Suspected duplicate groups on molecule/genotype/document with >1 row (kept and flagged): 54
Cross-paper molecule+genotype pairs: 160
Cross-paper span distribution: {2: 112, 3: 21, 4: 9, 5: 2, 6: 3, 7: 1, 8: 2, 10: 2, 12: 1, 13: 3, 14: 1, 15: 2, 41: 1}

## STEP 7 - Primary Set and Split
ref_is_explicit_wt raw value counts: True: 1523; False: 828
Primary rows: 1317
Primary unique compounds: 761
Primary unique genotypes: 13
Primary unique documents: 110
Primary robichaux_class distribution: T790M-like-3S: 749; Classical-Like: 260; T790M-like-3R: 224; : 67; PACC: 13; C797S-only: 4
Actual split sizes:
- test: 70 rows, 13 papers
- train: 1176 rows, 84 papers
- val: 71 rows, 13 papers
Primary file is an unverified candidate set because RDKit was missing; do not treat as verified training-ready output.

## STEP 8 - Outputs
- modeling_pairs_primary.csv
- candidates_censored.csv
- quarantine.csv
- smiles_conflicts.tsv
- split_assignment.csv
- prep_script.py
- input_hashes.tsv
- audit_report.md
Quarantine records written: 1574
Censored candidate rows written: 0
SMILES conflict molecules written: 0

## Unknowns Left Unresolved
- 2351 rows have missing or uncertain context recorded in context_uncertainty/context_notes

## Assumptions Made
- Context conflicts are excluded only for explicit source-classified species/organism, target construct/domain, or readout-type incompatibility; missing or unclear context is flagged as uncertainty, not auto-excluded.
