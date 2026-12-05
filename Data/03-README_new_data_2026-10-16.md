# Additional EGFR data vs frozen package v2 - 2026-10-16 (v2, full-package dedupe)
Dedupe against ALL 18 frozen package files (pairs v3c, labeled raw 55,115 ChEMBL
rows, lit tables v5, robichaux_fig2_long/classes). Per-record status, not blanket
source claims.

## VERIFIED NEW - 5 sources

### 1. cross2014_supp_table1.csv (51 rows) - NEW
Cross et al. 2014, Cancer Discov (AZD9291/osimertinib preclinical), Supplementary
Table 1. Retrieved via AACR article page -> figshare collection 6546653
(https://ndownloader.figshare.com/files/39995408) after PMC /bin was bot-walled.
- S1A (24 rows): ENZYME apparent IC50 nM, matched panel: 6 compounds (AZD9291,
  AZ5104, AZ7550, dacomitinib, afatinib, gefitinib) x 4 recombinant genotypes
  (L858R/T790M, L858R, L861Q, WT), Millipore filter-binding radiometric assay.
  Censored <1 nM rows preserved. ATP concentration NOT stated in supplement:
  flagged unverified, not guessed.
- S1D (15 rows): cellular pEGFR IC50 geomeans + 95% CI, 5 cell lines incl 2 WT.
- S1E (12 rows): viability IC50 geomeans + CI, 4 lines incl 2 WT.
Dedupe (CORRECTED 14:26 PDT - an earlier name-only check claimed "zero AZ5104/
AZ7550/AZD9291 raw rows"; that was wrong): aliases resolved by structure via
ChEMBL - AZD9291 = osimertinib = CHEMBL3353410 (synonym-listed, identical
canonical SMILES, InChIKey DUYJMQONPNNFPI-UHFFFAOYSA-N), AZ5104 =
CHEMBL3353411, AZ7550 = CHEMBL3353412. Frozen raw activities DO contain all
three: osimertinib 440 rows, AZ5104 6 rows, AZ7550 21 rows (incl. the
AZD9291-program J Med Chem 2014 doc CHEMBL3351341). No Cross 2014 Cancer
Discov document in frozen, so these rows are independent measurements of
compounds already present under other names, NOT new compounds. Per-row
frozen_overlap_status in the CSV now reflects the alias-verified result:
enzyme L858R/T790M and WT rows for all three AZ compounds EXIST in frozen;
L861Q for all three and L858R for AZ5104/AZ7550 do not; cellular rows'
cell-line genotype labels are not literally labeled in frozen (compound
present under alias).

### 2. robichaux2018_exon20_panel.csv (24 rows) - NEW
Robichaux et al. 2018, Nat Med (poziotinib), Suppl Table 1. Retrieved from
static-content.springer.com (direct fetch, no wall):
https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-018-0007-9/MediaObjects/41591_2018_7_MOESM1_ESM.pdf
- Ba/F3 viability IC50 (72h) averaged across 6 EGFR exon20ins cell lines x 10 TKIs
  (erlotinib 3310, gefitinib >10000, afatinib 39.9, dacomitinib 61.1, neratinib
  135, osimertinib 103, rociletinib 850, ibrutinib 143, olmutinib 204,
  nazartinib 198 nM) + L858R and L858R/T790M comparator rows. HER2 exon20 rows
  included, flagged out of EGFR scope.
Dedupe: frozen pairs have poziotinib only from 2019/2023 docs; lit CSV poziotinib
is Zhao2024. Robichaux 2018 not captured. Caveat: per-variant values are in
main-text figures only; this table is the N=6 average.

### 3. yasuda2013_km_ki_panel.csv (4 genotypes) - NEW (doc-agent cross-verified)
Yasuda 2013 Sci Transl Med (PMC3954775) main-text Table 1. Same-assay enzyme
kinetics (kinase domain 696-1022, triplicate): measured Km[ATP], reported
Ki[gefitinib]; WT/L858R/D770_N771insNPG/A763_Y764insFQEA. First exon-20 Km values
in package; no gefitinib Ki rows exist in frozen data; distinct assay from
Yun2008/Lee2013/Melis2026 (different numbers). NOTE per doc-agent check: paper
says "measured Ki" but exact fit not confirmed - not established as direct
binding or as derived-from-IC50. Yasuda Sup Fig 4 (gefitinib curves across ATP x
4 genotypes) sits in blocked PMC .doc supplements - not retrieved.

### 4. jia2016_eai045_atp_x_genotype.csv (19 rows) - NEW (doc-agent cross-verified)
Jia 2016 Nature (PMC4929832) Table 1 + Ext Data 4. EAI045 enzyme IC50 at
1/10/100/1000 uM ATP x WT/L858R/T790M/L858R+T790M (HTRF, EGFR 696-1022, 12-point
curves in duplicate, conditions optimized at EACH ATP level - not
same-everything-but-ATP). Frozen package has EAI045 only at single 1mM ATP
(Zhao2024); cross-source values consistent (L858R@1mM 9 vs 9.3 nM). ALLOSTERIC
ATP-noncompetitive: mechanism control, not competitive-core evidence.

### 5. pubchem_ncgc_matched_panel.csv (103 rows) - NEW, structure-verified
PubChem AIDs 1726/1727/1729/1731 (NCGC LANCE/HTRF): 26 compounds x 4 genotypes,
AC50 uM dose-response. STRUCTURE-LEVEL dedupe: all 26 CIDs mapped by InChIKey to
ChEMBL entries; 23 have ZERO EGFR activities in frozen raw 55k rows. Only
gefitinib/erlotinib/staurosporine have frozen EGFR rows (different assays;
flagged OVERLAP per row). Exact reconciliation (verified 14:26 PDT): 26 CIDs x
4 genotypes = 104 potential cells; 6 cells absent from the source AID data
(CID 460748 and CID 653297 are tested WT-only, missing L858R, T790M and
T790M/L858R), leaving 98 distinct CID x genotype cells; the file has 103 rows
because the source AIDs contain 5 exact duplicate rows (same AID, CID,
genotype, outcome; all Inactive: CID 9549284 duplicated in all four assays,
CID 460747 duplicated in AID 1731). Distinct cells per assay: 24 + 24 + 24 +
26 = 98. activity_outcome categories are mutually exclusive per row: 66
Inactive (none carry numeric AC50; censoring preserved as outcome label, NOT
numeric training labels), 23 Active (all numeric), 14 Inconclusive (all 14
carry a numeric AC50 curve fit). Numeric AC50 total = 37 = 23 Active + 14
Inconclusive (numeric overlaps the Inconclusive category; do not sum 37+66+14
= 117). 8 CIDs are Active in 2+ genotypes.
Sources: https://pubchem.ncbi.nlm.nih.gov/bioassay/1726 (and /1727, /1729, /1731).

## RETRACTED
robichaux2021_baf3_logratio.csv = duplicate of frozen robichaux_fig2_long.csv
(4,108/4,108 values identical; 50 residual cells are whitespace-only empties in
the source xlsx). Adds only a median column. Do not cite as new.

## Assessed, not delivered
- PubChem overall: 4,571 EGFR assays; 2,084 mutant-flavored are ChEMBL mirrors,
  71 BindingDB mirrors; only the NCGC set non-duplicative.
- Still blocked (PMC /bin reCAPTCHA wall confirmed in cloud browser too;
  Europe PMC OA subset doesn't cover): Yasuda 2013 SI .doc (Sup Fig 4 multi-ATP
  gefitinib curves), PMC7392201 osimertinib-resistance SI xlsx. Cross 2014 was
  recovered via figshare instead; Robichaux 2018 via springer static.
- BindingDB entry pages: deprioritized (PubChem mirrors; bulk/SOAP known-failed).

## Bottom line
Net new: 1 enzyme-level matched mutant-vs-WT panel for 6 compounds incl.
osimertinib metabolites (Cross S1A), 1 exon-20 aggregate TKI panel
(Robichaux 2018), the first exon-20 Km values (Yasuda), 1 multi-ATP allosteric
control grid (Jia), 1 small matched enzyme panel (PubChem NCGC). This adds
mechanistically useful margin data but does not change the headline
reversible-competitive-core eligibility concern.

## Canonical Drive links (uploaded 2026-10-16 ~14:24 PDT)

Folder: https://drive.google.com/drive/folders/1V2oJMH3VeTo50QqtFff1U8SeZKiRM0jH

- Full package ZIP and latest README: see the folder link above.
- cross2014_supp_table1.csv: https://drive.google.com/file/d/1qAApkzttGTP0jVSH3VKEtO1LZ8NUw1pE/view
- robichaux2018_exon20_panel.csv: https://drive.google.com/file/d/1d9_gsapSuwcfCnygXCk5LL9nzAgWHrAR/view
- yasuda2013_km_ki_panel.csv: https://drive.google.com/file/d/1xEdctN9qgGraq7-Z3raLavLAxSRLHkWT/view
- jia2016_eai045_atp_x_genotype.csv: https://drive.google.com/file/d/13KqJRlb4A2IkahaEEFmz5KGRKi7I2slm/view
- pubchem_ncgc_matched_panel.csv: https://drive.google.com/file/d/1dQFlrB62evqYVotu_wUjrTtvotcCnLGl/view
- Source PDF cross2014_supp_table1.pdf (figshare file 39995408): https://drive.google.com/file/d/1QGzXm5rS7ztfV6UD3BVcE74yFLTd5C4Q/view
- Source PDF robichaux2018_natmed_si.pdf (static-content.springer.com 41591_2018_7_MOESM1_ESM.pdf): https://drive.google.com/file/d/1DgUxzykvYlLX6N0ew431SoOrheGcc9or/view

## Still blocked / not retried
- Yasuda 2013 supplementary .doc: PMC /bin route is reCAPTCHA-walled for both curl and cloud browser. No alternate AAAS route attempted (low value vs time).
- PMC7392201 supplementary xlsx: same wall.
- Robichaux 2021 (PMC8481125) 4,108 drug-mutation log10 IC50 panel: downloaded and verified byte-identical to frozen package (retracted as a new source; not in package ZIP).
