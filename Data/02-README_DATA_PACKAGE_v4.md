# EGFR capstone data package - README v4 (FROZEN 2026-10-15)

Start from LATEST_MANIFEST.md. Full analysis: FEASIBILITY_REPORT_v5.md. Per-document provenance: doc_atp_mining_v4.csv. Method quotes: browser_mining_notes.md. Recompute all headline numbers: counts_check.py.

## Exact denominators (frozen)
- 2,351 candidate WT/mutant ChEMBL pairs (curation tier, NOT training-eligible).
- 174 ATP-annotated reported-IC50 candidate pairs (85 CHEMBL2029259 + 52 CHEMBL2434822 @ matched nominal 10 uM ATP same-lab Z'-LYTE; 30 CHEMBL4382192 @5 uM ADP-Glo; 6 CHEMBL5150044 @100 uM KinEASE; 1 CHEMBL5705906 @10 uM).
- 24 Morrison/Cheng-Prusoff-DERIVED Ki pairs (CHEMBL3351701; NOT independent Ki, do NOT re-correct) + 1 reported Ki with inferred ATP + 1 covalent time-dependent IC50. Total annotated: 200.
- 164/174 reported-IC50 pairs warhead-flagged (structure screen, provisional).
- 10 screen-surviving ATP-annotated IC50 candidates: 1 pair with compound-specific EGFR competition source (brigatinib, Uchibori 2017 Nat Commun Fig.2, nature.com/articles/ncomms14768/figures/2); 9 structure-level plausible only (ceritinib NOT EGFR-source-verified).
- Literature candidate panel (cell-verified vs sources): Zhao T2 120 cells (98 numeric, 22 censored >1000 nM, 0 absent); Melis T2 72 cells (55 numeric, 13 censored >10000 nM, 4 n.d. = triple-mutant Km-condition); Beyett T1 30 obs (28 numeric, 1 censored >1000, 1 ~approx) + 5 erlotinib Ki obs. Numeric-numeric WT-anchored literature pairs: 114, across MIXED mechanisms - no training-eligible claim.
- Genotype ATP Km series (per-lab, never merge): Yun WT 5.2/L858R 148/LR-TM 8.4; Zhao WT 6/L858R 79; Melis WT 2.7/L858R 9.8; Lee WT 1.7/L858R 5.3 (uM).

## Files
- egfr_chembl37_labeled.csv.gz (55,115 rows), egfr_chembl37_wt_mutant_pairs_v3c.csv (2,351 pairs), egfr_literature_kinetic_tables_v5.csv (401 rows, relation column separates =/>/~/n.d.), doc_atp_mining_v4.csv, robichaux_*.csv, source SI PDFs (Melis DataSheet1, zhou2009, jm201591k, jm401045n), free SAR CSVs (may duplicate ChEMBL - dedupe on molecule+document).
- Ki and Kd are separate endpoints. Cross-paper comparisons matched-nominal-ATP only. Censored cells keep operator + threshold; unverified fields stay blank/unknown.
