Build a cohort audit pack in this repo (EGFR_Mutant_Selectivity). Reporting only: no training, no model fitting, no learned features, no downloads, no merging.

First read the READMEs in Data/00-egfr_capstone_data_package_v2 and Data/01-egfr_new_data_2026-10-16 and follow their schemas. Treat everything under Data/ as read-only. Write only to analysis/. Record SHA-256 checksums of Data/ before and after, and confirm they are unchanged.

Inputs: analysis/pairs_analysis_ready.csv and analysis/provenance_manifest.csv from the previous run.

Produce three outputs:

1. analysis/warhead_review.csv: one row per pair flagged warhead_flagged_exclude_pending_review (expected 165 in total; 164 of them are in the reported-IC50 tier). Keep endpoint tiers separate: carry endpoint origin on every row and never mix flagged rows across tiers. Columns: compound id and name, genotype, carried robichaux_class, carried class_source, the package's own warhead flag and reason fields verbatim, endpoint origin, ATP annotation fields, and source doc id. The flag is a structural alert, not confirmed covalency and not an assay artifact: do not decide whether any compound is an intended covalent inhibitor, and do not restore any row. If the package carries mechanism or covalent annotation columns, copy them verbatim; if it does not, say so in the summary. Also write analysis/warhead_summary.md with counts by flag reason, by endpoint tier, and by mutation class.

2. analysis/class_cohort_matrix.md: for the 2,351 pairs, cross-tab carried robichaux_class against endpoint origin tier, explicit WT reference (true/false), doc_atp_uniformity tier, and screen status, reproducing the frozen denominators exactly (2,351 / 174 / 24 / 1 / 1 / 200 / 164 / 10). Then audit class-label provenance without changing anything: counts by class_source (robichaux77, rule_extension, blank), and a three-way breakdown of carried label versus the exact catalog join (join agrees, join disagrees, catalog silent). List the rows with a blank carried class (75 rows) with their genotypes, so I can label or confirm them myself.

3. analysis/cohort_review_notes.md: a short summary of where each mutation class has usable coverage and where it has none, stated as counts only. No recommendations about what to include or exclude, and no eligibility or approval columns anywhere.

Afterward, run the package's counts_check.py unchanged and confirm the frozen denominators still pass. Print the checksum comparison.

If a needed column does not exist or a README contradicts this brief, stop and report instead of guessing.

