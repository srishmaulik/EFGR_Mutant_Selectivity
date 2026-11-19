# EGFR genotype-annotated candidate records (research files; not merged, not shared, repo untouched)

Files
- egfr_verified_cellular_subset.csv: 100 rows, all CELLULAR (Ba/F3). Exact genotype, compound name, units, endpoint, qualifiers kept.
  - 90 rows: CCR 2015 (DOI 10.1158/1078-0432.CCR-14-2789) Suppl Table S2. 18 genotypes x 5 drugs (WZ4002, neratinib, CL-387,785, afatinib, gefitinib). IC50, nM (printed in the rendered header). Methods (PMC4791951): MTS viability, 72 h, 6 wells/point, >=3 repeats. 14 values are printed ">3300" (bounds, not IC50s).
  - 10 rows: Cancer Res 2010 (DOI 10.1158/0008-5472.CAN-09-3106) Suppl Table 2, GI50 in uM (the rendered heading reads "[uM]"). Only the named drugs PD168393 and BIBW-2992 (afatinib) on explicitly named genotypes A289V, R108K, vIII, L858R, L858R/T790M. Exposure/method not read (paper methods inaccessible). Several values sit at 0.001, which recurs across the table and may be a floor; with no legend the qualifier is unknown and it is not labelled censored. Column mapping checked on the rendered page (PD168393 is first and BIBW-2992 last).
- egfr_provisional_bindkin_leads.csv: 12 rows. PROVISIONAL leads, not verified biochemical training rows. 6 WT + 6 mutant (G719S, L858R, T790M/L858R) EGFR structures from BINDKIN with nM IC50/Kd/Ki, ligand SMILES from RCSB, and each PDB's primary citation. The PDB citation is not necessarily where the affinity was measured; BINDKIN compiled affinities from PDBbind/BindingDB/MOAD. Verify the original affinity paper per row before use. Very likely already in ChEMBL/BindingDB.
- egfr_quarantined_rows.csv: 408 rows, reason on each. 76 rows are Suppl Table S3 (units not printed anywhere; nM is likely since WZ4002 Ba/F3 values equal S2, but unconfirmed). 332 rows are GI50 table cells for undefined genotype codes (del1-5, del/T790M, INS 3/4/7, INSH, ERBB2 excluded) or in-house RL compounds with no structure.
- visual_check_S2_S3.png, visual_check_GI50_zoom.png: rendered source pages used to verify extraction.

Limits
- Overlap with the 31k pool is unknown. Nothing here is claimed to be new.
- Cellular and biochemical must stay separate endpoint/context groups. No ATP/Km anywhere.
- S2 and S3 can differ for the same genotype/drug (e.g. afatinib L858R/T790M 1250 vs 487): possibly different assays or exposure, keep both with provenance.
- Not read: Cancer Res 2010 methods. bioRxiv, ACS and Zenodo leads were inaccessible.
