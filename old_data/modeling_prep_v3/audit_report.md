# Follow-up EGFR Prep Audit - modeling_prep_v3

## Environment and RDKit
Interpreter used for v3 verification: `/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv/bin/python`
Environment path/name: repo-local `.venv` at `/Users/srishmaulik/EFGR_Mutant_Selectivity/.venv`
RDKit version: `2026.09.1`
Environment discovery before install:
- Repo-root `environment.yml`: not found
- Repo-root `environment.yaml`: not found
- Repo-root `requirements.txt`: not found
- Repo-root `pyproject.toml`: not found
- Repo-root `.venv/` or `venv/`: not found before install; `.venv/` was created for this task
- `python3` resolved to `/Users/srishmaulik/anaconda3/bin/python3` before `.venv` creation, which is base conda and was not mutated
- v2 audit report on disk does not record the interpreter path; prior v2 execution used `python3`, and the current shell resolves that to base conda
- Conda environments observed:
```text
# conda environments:
#
                         /Users/srishmaulik/Srish-Plasmo/.conda
base                  *  /Users/srishmaulik/anaconda3
bowtie_env               /Users/srishmaulik/anaconda3/envs/bowtie_env
cdd203-hw1               /Users/srishmaulik/anaconda3/envs/cdd203-hw1
radicl_env               /Users/srishmaulik/anaconda3/envs/radicl_env
```
Install command used project-local interpreter only: `.venv/bin/python -m pip install pandas rdkit`.
Verification command: `.venv/bin/python -c "import rdkit; print(rdkit.__version__)"` returned `2026.09.1`.

## Provenance and Script Safety
Pairs SHA-256: `564510085ea8b0647b5660ba8d8e4258f005e7fbc217b9b4867acda92874a7e7`
Labeled SHA-256: `c71062aa4b3514672333f82859189b669474a55b38657a8b0a3a0ec982a1e1b7`
Saved scripts run in this folder: `prep_script.py`, `followup_audit.py`.
The saved v2 prep script existed and was read fully before copying. Write targets found in that script:
- `input_hashes.tsv` via `OUT = Path(__file__).resolve().parent`
- `modeling_pairs_primary.csv` via `OUT = Path(__file__).resolve().parent`
- `candidates_censored.csv` via `OUT = Path(__file__).resolve().parent`
- `quarantine.csv` via `OUT = Path(__file__).resolve().parent`
- `smiles_conflicts.tsv` via `OUT = Path(__file__).resolve().parent`
- `split_assignment.csv` via `OUT = Path(__file__).resolve().parent`
- `audit_report.md` via `OUT = Path(__file__).resolve().parent`
No hardcoded `modeling_prep_v2/`, `modeling_prep_v1/`, or other existing output path was found in write calls. The copied script was run from `modeling_prep_v3/prep_script.py`, so writes landed inside `modeling_prep_v3/`.
No contradictions found against the stated v2 background numbers on disk.

## SMILES Parse Verification and Coverage
Pair mut-arm SMILES parsed: 2351 / 2351; failures: 0
Pair ref-arm SMILES parsed: 2351 / 2351; failures: 0
Per-arm SMILES disagreements: 0
Labeled rows used in pair joins: 3757 / 55115 (6.82%); parse failures among used labeled rows: 0
All non-empty labeled-file SMILES parse failures checked for context: 0 / 55009
Parse failures inside candidate set: 0
Parse failures outside candidate set: 0
Parse-failure row IDs: none

## Training-Ready Checklist
1. Primary/candidate set validated (SMILES parse, exact IC50 labels, finite deltas): PASS
2. Quarantine accounting reconciled: PASS
3. Split integrity at paper and molecule+genotype pair-group level: PASS

## Quarantine Accounting
Total quarantine records: 1574
Unique quarantined pair rows: 1034
Candidate rows: 1317
Unique quarantined + candidates: 2351 / 2351
Per-reason quarantine record counts:
- primary_set_requirement_failed: 1034
- per_arm_endpoint_not_ic50: 539
- context_conflict: 1

## Split Checks
- test: 70 rows (5.32%), 13 papers
- train: 1176 rows (89.29%), 84 papers
- val: 71 rows (5.39%), 13 papers
Connected document/molecule+genotype split clusters: 26
Largest cluster row sizes explain the skew from the 80/10/10 target because clusters are indivisible and assigned whole by the copied script's greedy row-deficit splitter:
- split=train; rows=1176; papers=84; pair_nodes=990
- split=val; rows=30; papers=1; pair_nodes=30
- split=test; rows=15; papers=1; pair_nodes=15
- split=test; rows=11; papers=1; pair_nodes=11
- split=test; rows=11; papers=1; pair_nodes=11
- split=val; rows=10; papers=2; pair_nodes=7
- split=test; rows=9; papers=1; pair_nodes=9
- split=val; rows=9; papers=1; pair_nodes=9
- split=test; rows=7; papers=1; pair_nodes=7
- split=val; rows=6; papers=1; pair_nodes=6
Paper leakage count: 0
Molecule+genotype pair-group leakage count: 0
Compound overlap across splits: 7 molecules
Compound overlap across splits with different genotypes: 7 molecules; treated as allowed known chemistry, not paper/pair leakage
Raw activity IDs appearing in more than one split by arm-role: 0
Per-split genotype coverage:
- test: C797S: 3; C797S+Ex19del+T790M: 1; C797S+L858R+T790M: 4; Ex19del: 3; L858R: 12; L858R+T790M: 41; L861Q: 1; T790M: 5
- train: C797S+Ex19del+T790M: 55; C797S+L858R: 13; C797S+L858R+T790M: 157; C797S+T790M: 30; Ex19del: 34; Ex19del+T790M: 7; L858R: 193; L858R+T790M: 591; L861Q: 13; T790M: 83
- val: C797S: 1; C797S+L858R+T790M: 7; C797S+T790M: 6; Ex20ins: 1; L858M+T790M: 30; L858R: 4; L858R+T790M: 11; T790M: 11
Per-split robichaux_class coverage:
- test: C797S-only: 3; Classical-Like: 16; T790M-like-3R: 5; T790M-like-3S: 46
- train: <blank>: 30; Classical-Like: 240; PACC: 13; T790M-like-3R: 212; T790M-like-3S: 681
- val: <blank>: 37; C797S-only: 1; Classical-Like: 4; T790M-like-3R: 7; T790M-like-3S: 22

## Cross-Paper Groups
All-row cross-paper molecule+genotype groups: 160
All-row cross-paper span distribution: {2: 112, 3: 21, 4: 9, 5: 2, 6: 3, 7: 1, 8: 2, 10: 2, 12: 1, 13: 3, 14: 1, 15: 2, 41: 1}
Candidate cross-paper groups: 69
Candidate cross-paper groups spanning >1 split: 0

## Context Flags
Original copied-script rules:
- Look for paired organism/source fields named `target_organism`, `assay_organism`, `organism`, or `target_tax_id` after mut/ref labeling; mismatch is conflict, one-sided missing is uncertainty.
- Build arm context text from joined fields whose column names contain assay/target/description/organism/species/cell/tissue/confidence.
- Detect readout as cellular, biochemical, binding, or unknown using regex terms; known-but-different readout is conflict, any unknown readout is uncertainty.
- Detect construct as extracellular, kinase_domain, full_length, or unknown using regex terms; known-but-different construct is conflict, any unknown construct is uncertainty.
- If either pair-level `mut_atp_nM` or `ref_atp_nM` is empty, append `missing_pair_atp_context` uncertainty.
Rows context-uncertain by original rules: 2351
Rows context-conflict by original rules: 1
Per-rule context note counts:
- uncertain_target_construct:unknown vs unknown: 2029
- missing_pair_atp_context: 1843
- uncertain_readout_type:unknown vs unknown: 1289
- uncertain_readout_type:biochemical vs unknown: 122
- uncertain_readout_type:cellular vs unknown: 10
- uncertain_target_construct:unknown vs kinase_domain: 5
- uncertain_readout_type:unknown vs biochemical: 2
- readout_type_mismatch:biochemical vs binding: 1
Unknown-field classification:
- `mut_atp_nM` blank rows: 1817 / 2351
- `ref_atp_nM` blank rows: 1837 / 2351
- `mut_atp_nM` or `ref_atp_nM` blank rows: 1843 / 2351
- mut readout unknown rows: 1291 / 2351
- ref readout unknown rows: 1421 / 2351
- mut construct unknown rows: 2034 / 2351
- ref construct unknown rows: 2029 / 2351
Evidence of broad rules: no single context note accounts for all 2,351 rows, but the combined uncertainty flag reaches every row. Construct/domain detection is unknown for most rows (`unknown vs unknown` on 2,029 rows, plus 5 one-sided construct-unknown rows). ATP context is missing in at least one arm for 1,843 rows. Readout type is fully or partly unknown for 1,423 rows. These are unknowns, not invalid rows. Proposed future fix: split uncertainty flags by source field family and avoid a single all-purpose `context_uncertainty` gate; keep original flags unchanged here.
Full context-conflict row details:
- _row_id=1417; molecule_chembl_id=CHEMBL4457447; genotype=L858R+T790M; document_chembl_id=CHEMBL4387720; mut_activity_id=19187634; ref_activity_id=19187538; mut_lab_assay_description=Inhibition of human partial length EGFR L858R/T790M mutant (R669 to V1011 residues) expressed in mammalian expression system by competition binding assay based KinomeScan assay; ref_lab_assay_description=Binding affinity to human partial length wild type EGFR (R669 to V1011 residues) expressed in bacterial expression system by kinomescan assay; mut_readout_detected=biochemical; ref_readout_detected=binding; context_notes_recalc=readout_type_mismatch:biochemical vs binding; uncertain_target_construct:unknown vs unknown; missing_pair_atp_context

## Endpoints and Labels
Endpoint mix across all 2351 rows by mut arm: {'IC50': 1812, 'Kd': 366, 'Ki': 173}
Endpoint mix across all 2351 rows by ref arm: {'IC50': 1812, 'Kd': 366, 'Ki': 173}
Non-IC50 rows across all rows: 539
Non-IC50 rows in candidate set: 0
Quarantine reasons carried by non-IC50 rows:
- per_arm_endpoint_not_ic50: 539
- primary_set_requirement_failed: 539
- context_conflict: 1
Candidate exact-label check: True
Candidate IC50 endpoint check: True
Candidate finite pChEMBL/delta check: True
Candidate stored delta = mut - ref within 1e-6: True
Non-exact/censored rows written: 0

## Classes
Candidate robichaux_class counts as-is: T790M-like-3S: 749; Classical-Like: 260; T790M-like-3R: 224; <blank>: 67; PACC: 13; C797S-only: 4
Missing/blank class rows and C797S-only rows were preserved as their own categories; no filling, reassignment, or biological reinterpretation was performed.

## ref_is_explicit_wt
All-row raw values: True: 1523; False: 828
Candidate raw values: True: 1317
Candidates parsed as true: 1317 / 1317

## Unknowns Left Unresolved
- All 2,351 rows retain at least one context uncertainty from the copied-script rules; uncertainty means unknown, not invalid.
- Construct/domain context is unknown for most rows under the regex-based detector.
- At least one pair-level ATP field is blank for 1,843 rows; ATP was not used as a filter.
- No shared raw activity IDs across splits were observed; if future reruns find any, they should be treated as potential train/test dependence needing a project decision.
- The split remains structurally grouped and skewed (~89/5/5) because document/molecule+genotype clusters are indivisible under the copied splitting rule.

## Supplemental Detail Files
- `compound_overlap_across_splits.tsv`
- `context_conflict_rows.tsv`
- `pair_group_split_leakage.tsv`
- `shared_activity_ids_across_splits.tsv`
- `split_components.tsv`
