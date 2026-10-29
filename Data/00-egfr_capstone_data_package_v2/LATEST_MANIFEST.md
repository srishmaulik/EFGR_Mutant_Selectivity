# LATEST manifest - EGFR capstone data package (updated 2026-10-15 ~03:00 PDT)
This file always points at the newest versions in this folder. Older _v1 files in the folder are stale; ignore them.

- egfr_chembl37_wt_mutant_pairs_v2.csv (2,351 candidate pairs; adds doc_verified_atp_nM, doc_atp_source, doc_atp_uniformity, atp_arm_scope)
- egfr_chembl37_labeled.csv.gz (55,115 labeled ChEMBL_37 CHEMBL203 activity rows)
- egfr_literature_kinetic_tables_v3.csv (391 rows: Zhao2024, Melis2026 incl SuppS1, Beyett2022, Yun2008 relayed)
- doc_atp_mining_v3.csv (per-document ATP/assay-condition findings and route)
- README_DATA_PACKAGE_v2.md (data dictionary; caveats incl. tiers and nominal-ATP wording)
- FEASIBILITY_REPORT_v4.md
- robichaux_mutation_classes.csv, robichaux_fig2_long.csv
- Melis2026_Supplementary_DataSheet1.pdf
- egfr_capstone_data_package.zip (STALE first checkpoint zip - will be rebuilt at closeout)

## Verified ATP-armed enzyme-IC50 pairs: 37 (of 2,351)
- 30 from CHEMBL4382192 (ADP-Glo 5 uM ATP, uniform WT/T790M/double, explicit in text)
- 6 from CHEMBL5150044 (KinEASE 100 uM ATP, uniform-method inference)
- 1 from CHEMBL5705906 (brigatinib, 10 uM ATP, WT + triple)
Plus: 1 Ki pair (CHEMBL4024702, 1 uM, inferred), 1 covalent IC50 pair (CHEMBL5661981, 2.3 uM, time-dependent), 6 Kd pairs (CHEMBL5625257, binding assay - ATP not applicable). 7 pairs carry ChEMBL assay-text ATP on one arm. All other pairs: ATP unverified.

## Update 2026-10-15 03:00 PDT
- egfr_literature_kinetic_tables.csv updated in place (394 rows): added 3 Zhou2009 rows (WZ4002 enzyme-assay conditions resolved from Nature 2009 SI; numeric IC50s still unverified - paywalled main text).
- Added zhou2009_nature_SI.pdf (source supplement) and zhou2009_nature_SI_extracted.txt (text extraction) to this folder.

## Update 2026-10-15 04:10 PDT (cloud-browser ACS/AACR mining)
- egfr_chembl37_wt_mutant_pairs_v3.csv (NEWEST pairs): doc-verified ATP for 4 more docs. ATP-armed enzyme pairs now 198 verified (85 CHEMBL2029259 Z-LYTE 10uM + 52 CHEMBL2434822 Z-LYTE 10uM + 24 CHEMBL3351701 Caliper Ki 5uM + 30 CHEMBL4382192 ADP-Glo 5uM + 6 CHEMBL5150044 KinEASE 100uM + 1 CHEMBL5705906 10uM) + 1 covalent time-dependent + 1 inferred Ki.
- doc_atp_mining_v4.csv (NEWEST mining table, 27 rows) - per-doc route/finding/status.
- egfr_literature_kinetic_tables_v4.csv (NEWEST lit table, 401 rows): +7 Lee2013 rows (genotype ATP Km series: WT1.7/T790M2.0/L858R5.3/LR-TM1.3/del2.8/del-TM2.1 uM, Genentech Caliper assay).
- browser_mining_notes.md - verbatim method quotes + paywall/unverified status per doc.
- Source PDFs: jm201591k_si_001.pdf, jm401045n_si_001.pdf (free ACS SI, Z-LYTE protocols).
- Free SAR CSVs recovered: jm7b00316_si_002_SAR.csv, jm7b00515_si_002_SAR.csv, jm3c01165_si_005_SAR.csv (latter has 0.5uM and 1mM ATP columns for triple mutant).
- Still paywalled (real paywall, $48 PPV, no user auth attempted per instructions): CHEMBL4011631, CHEMBL4038351, CHEMBL5380802 (method only), CHEMBL5370655 main text, Lin2019 9b00722 main text.
- Checkpoint zip still STALE; rebuild at closeout with v3 pairs + v4 tables.

## Update 2026-10-15 04:15 PDT (endpoint-specific recount, main's correction)
- egfr_chembl37_wt_mutant_pairs_v3b.csv (NEWEST pairs, supersedes v3): adds endpoint_origin (reported IC50 / Morrison-derived Ki / inferred / covalent-time-dependent) and reversible_competitive_core flags. Armed accounting: 174 reported IC50 + 24 derived Ki + 1 inferred Ki + 1 covalent IC50 = 200; reversible-competitive armed core = 10 reported-IC50 pairs on current warhead flags.
- FEASIBILITY_REPORT_v5.md and README_DATA_PACKAGE_v3.md uploaded with endpoint-split counts.

## Update 2026-10-15 04:20 PDT (screen status relabel per main)
- egfr_chembl37_wt_mutant_pairs_v3c.csv (NEWEST pairs, supersedes v3b): reversible_competitive_core column REPLACED by atp_annotated_screen_status (warhead_flagged_exclude_pending_review / screen_surviving_structure_level_only) + screen_status_note with compound-level evidence. The 10 screen-surviving pairs are candidates, NOT verified reversible-competitive. FEASIBILITY v5 updated in place (same link).

## Update 2026-10-15 04:25 PDT (cell-verified reconciliation)
- pairs v3c (single copy, Drive id 1IL8OG5EK6jTghqfnbnUopV17uQQuXw91; earlier duplicate v3c upload trashed): ceritinib downgraded to structure-level plausible (no EGFR-specific source found); brigatinib carries compound-specific EGFR source (Uchibori 2017 Nat Commun Fig.2, ATP competition). FEASIBILITY v5: literature panel reconciled per table cell (numeric/censored/n.d./absent + mechanism mix); candidate panel counts only.
