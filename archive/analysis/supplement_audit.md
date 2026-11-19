# Supplement Audit

No supplement rows were merged into the frozen pair table.

| File | Shape | Endpoint | README overlap status | Checks before adding |
|---|---:|---|---|---|
| `README_new_data_2026-10-16.md` | n/a | documentation | not a data table | Use as source of truth for endpoint, overlap, and caveats before any supplement integration. |
| `cross2014_supp_table1.csv` | 51 rows x 11 columns | enzyme apparent IC50; cellular pEGFR IC50; viability IC50 | partly overlapping: AZ compounds/selected genotypes exist in frozen under aliases; Cross 2014 source itself is absent | Verify ATP concentration from primary methods, reconcile aliases and genotypes, preserve censored <1 nM rows, and separate enzyme/cellular/viability endpoints. |
| `cross2014_supp_table1.pdf` | n/a | source PDF for Cross 2014 supplement table | supports the overlapping CSV above | Use only for source verification; do not merge without extracting endpoint-specific rows and ATP-method provenance. |
| `jia2016_eai045_atp_x_genotype.csv` | 19 rows x 7 columns | enzyme IC50 across ATP concentrations | new relative to frozen EAI045 single-ATP Zhao rows | Treat EAI045 as an allosteric ATP-noncompetitive mechanism control and account for conditions optimized at each ATP level. |
| `pubchem_ncgc_matched_panel.csv` | 103 rows x 12 columns | enzyme AC50 dose-response panel | mostly new by structure; gefitinib/erlotinib/staurosporine overlap frozen in different assays | Deduplicate exact source rows, preserve Inactive/Inconclusive outcomes separately from numeric AC50, and reconcile PubChem CIDs to ChEMBL structures. |
| `robichaux2018_exon20_panel.csv` | 24 rows x 12 columns | Ba/F3 viability IC50 aggregate exon20ins panel | new source; some compound/genotype combinations exist in frozen, but Robichaux 2018 is absent | Keep as viability, not enzyme potency; check per-variant figure values if needed because the table has N=6 exon20ins averages. |
| `robichaux2018_natmed_si.pdf` | n/a | source PDF for Robichaux 2018 supplement | supports the new viability CSV above | Use only for source verification; avoid treating aggregate exon20ins averages as per-mutation enzyme measurements. |
| `yasuda2013_km_ki_panel.csv` | 4 rows x 10 columns | Km[ATP] and reported gefitinib Ki enzyme kinetics | new; no gefitinib Ki rows exist in frozen data | Keep this lab's Km/Ki series separate; confirm Ki derivation/fit before comparing with direct Ki or IC50-derived Ki. |
