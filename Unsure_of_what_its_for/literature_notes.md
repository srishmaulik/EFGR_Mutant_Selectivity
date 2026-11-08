# EGFR primary-literature source notes

Two groups below: (A) the five package-flagged documents and what was recovered from each, and (B) the three kinetic-anchor papers whose numeric tables were extracted. Machine-readable values are in kinetic_anchors.tsv (44 rows). Supporting PDFs delivered separately: chang2012_si.pdf, pteridinone2013_si.pdf, macrocycle2022_si.pdf.

## A. The five flagged package documents

### CHEMBL2029259 - Chang 2012, J Med Chem 55(6):2711
https://pubs.acs.org/doi/10.1021/jm201591k
- Assay conditions: RECOVERED from the free Supporting Information (attached). Z'-LYTE FRET; Invitrogen constructs EGFR WT (PV3872), T790M (PV4803), L858R (PV4128), L858R/T790M (PV4879), L861Q (PV3873); 40 uM ATP working solution -> 10 uM final ATP in the 10 uL reaction; 4 uM Tyr4 peptide; 1.5 h RT.
- Mechanism: NOT recovered. The paper's in-text per-compound irreversibility claims are in the paywalled main text; the SI does not discuss covalency. Series-level irreversibility is supported only by the successor paper's title (J Med Chem 2013, 10.1021/jm4012388) and 2 of 22 acrylamide-verified structures.

### CHEMBL2434822 - pteridin-7(8H)-one 2013, J Med Chem (10.1021/jm401045n)
https://pubs.acs.org/doi/10.1021/jm401045n
- Assay conditions: RECOVERED from the free Supporting Information (attached). Same Z'-LYTE format: Invitrogen constructs EGFR WT (PV3872), L858R (PV4128), T790M/L858R (PV4879); 40 uM ATP working solution -> 10 uM final ATP; IC50 curves for WZ4002, 3q, 3x against WT, L858R, T790M/L858R. The SI also contains KINOMEscan phage-binding selectivity methods.
- Mechanism: series stated "irreversible inhibitors" in the title (observed). Per-compound confirmation remains in the paywalled main text.

### CHEMBL4382192 - Jang 2017, Eur J Med Chem (dual ALK/EGFR)
- Assay conditions: RECOVERED from the full-text methods (section 4.2.1 Enzymatic assays). EGFR potency assays: Promega ADP-Glo Kinase assay (cat V4507, V5325, V9261), 5 uM ATP, 5 ng EGFR enzyme, 0.2 ug/uL poly G:T (4:1) substrate, 40 mM TrisHCl, 10 mM MgCl2, 0.1 ug/uL BSA, 384-well, 30 min RT, then ADP-Glo 40 min + Kinase Detection Reagent 30 min; compound dilutions 50 uM to 0.5 pM with osimertinib as positive control. ALK: Z'-Lyte with ATP at the apparent Km. (Note: osimertinib here is a control compound, not a study test compound.)
- Mechanism: series design intent and lead 7c mechanism CONFIRMED from full-text quotes ("reversible ATP-competitive inhibitor with respect to ALK... irreversible, covalent inhibitor of the T790M mutant of EGFR"; meta-acrylamide bonding Cys797). This is series/lead-level evidence, not per-compound confirmation for all 12 test compounds (4 of 12 structures acrylamide-verified; per-compound washout/SI data unextracted).

### CHEMBL5150044 - macrocycle 2022, J Med Chem (10.1021/acs.jmedchem.2c01041)
https://pubs.acs.org/doi/10.1021/acs.jmedchem.2c01041
- Assay conditions: NOT recovered. The free Supporting Information (attached, 16 MB) contains KINOMEscan selectivity profiles (442 kinases) and western blot data only; the biochemical IC50 assay protocol is in the paywalled main text.
- Mechanism: the package rows here are macrocyclic quinazolines with an osimertinib control; covalency for the series is not established from what was retrieved.

### CHEMBL5661981 - AST1306/allitinib 2011, PLoS One 6(8):e21487
https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0021487
- Assay conditions: RECOVERED. Potency assays (from Text S1, 'Tyrosine kinase assays'): ELISA in 96-well plates precoated with 20 ug/mL poly(Glu,Tyr)4:1; 80 uL of 5 uM ATP in kinase reaction buffer (50 mM HEPES pH 7.4, 20 mM MgCl2, 0.1 mM MnCl2, 0.2 mM Na3VO4, 1 mM DTT) plus 10 uL compound in 1% DMSO plus 10 uL enzyme; baculovirus-expressed Ni-NTA-purified kinase domains, EGFR T790M/L858R sourced from Cell Signaling Technology; 60 min at 37 C; PY99 anti-phosphotyrosine detection; read at 490 nm. Separately, the MECHANISM experiment (rapid-dilution irreversibility test, main text): 800 nM EGFR (1800 nM ErbB2) preincubated 30 min at RT with 100x IC50 compound, diluted 100-fold into substrate peptide (5-FAM-EEPLYWSFPAKKK-CONH2, 1.5 uM) plus ATP (2.3 uM for EGFR, 15 uM for ErbB2), read on a Caliper EZ Reader mobility-shift assay. The two ATP figures belong to different experiments: ~4 uM final in the potency ELISA vs 2.3/15 uM in the dilution mechanism test.
- Mechanism: CONFIRMED at full-text level - irreversible EGFR/ErbB2 inhibitor by the dilution method (lapatinib as slowly-reversible control), with docking placing the Michael acceptor 4.4 A from Cys797 (Cys805 in ErbB2).

## B. Kinetic-anchor papers (tables extracted verbatim)

### Carey 2006, Cancer Res 66(16):8163 - free full text
https://aacrjournals.org/cancerres/article/66/16/8163/525901/
Table 1 (steady-state ELISA kinase assay, poly(Glu:Tyr) substrate, PY20 detection): Km(ATP) / Ki(erlotinib) - WT 5.0 uM / 17.5 nM; L858R 10.9 / 6.25; Del(746-750) 129.0 / 3.3; L861Q 1.1 / 48.7. Erlotinib IC50 was also measured across ATP concentrations up to 100 uM (Fig 1D).

### Yun 2007, Cancer Cell 11(3):217 - tables open to guests; article body subscription
https://www.cell.com/cancer-cell/fulltext/S1535-6108(07)00028-1
Table 2: Km(ATP) WT 6.9+/-0.9, G719S 94.7+/-1.8, L858R 31.5+/-1.7 uM (footnote a: ATP parameters used synthesized peptide RAHEEIYHFFFAKKK as phosphoacceptor); Km(peptide) WT 949+/-66, G719S 1037+/-81, L858R 443+/-41 uM (footnote b: poly-Glu4Tyr varied substrate); kcat values alongside. Table 3: Kd gefitinib WT 53.5 / G719S 123.6 / L858R 2.6 nM; Kd AEE788 WT 10.9 / G719S 11.3 / L858R 1.7 nM. Methods body was not directly read; Yun 2008 (same lab) describes its own ATP/NADH-coupled kinetic assay and fluorescence-quenching binding assay as "as described" in this paper - that cross-reference is noted on the affected rows rather than asserted as fact.
Unblocks: a G719-class enzyme-level Km(ATP) anchor plus matched Kd for two inhibitors across WT/G719S/L858R.

### Yun 2008, PNAS 105(6):2070 - free full text
https://www.pnas.org/doi/10.1073/pnas.0709662105
Table 2: Km(ATP) WT 5.2+/-0.2, T790M 5.9+/-0.1, L858R 148+/-4, L858R/T790M 8.4+/-0.3 uM, with kcat 0.026 / 0.137 / 1.484 / 0.456 s-1. Full buffer conditions in kinetic_anchors.tsv. Table 1: Kd gefitinib WT 35.3 / T790M 4.6 / L858R 2.4 / L858R+T790M 10.9 nM; AEE788 WT 5.3 / T790M 27.6 / L858R 1.1 / L858R+T790M 18.6 nM. Inhibition assays run at fixed 10 uM vs 1 mM ATP with 1.25 mM ENAEYLRVA peptide, 10 mM MgCl2.
Note: Yun 2008 reports L858R Km(ATP) = 148 uM where Yun 2007 reports 31.5 uM, under different stated conditions. Both rows are kept as published; the reason for the difference is not asserted here.

## Full text not available on the routes used here, with what each item would unblock
The items below could not be read with the access available in this pass. Each needs a route carrying the appropriate subscription or institutional access; the URL and the specific missing evidence are given.
1. Chang 2012 main text (https://pubs.acs.org/doi/10.1021/jm201591k) - in-text per-compound irreversibility claims for the 22 compounds.
2. Pteridinone 2013 main text (https://pubs.acs.org/doi/10.1021/jm401045n) - per-compound irreversibility detail beyond the title-level claim.
3. Macrocycle 2022 main text (https://pubs.acs.org/doi/10.1021/acs.jmedchem.2c01041) - the biochemical IC50 assay protocol and any mechanism statements.
4. Zhang 2013 main-text table (https://www.sciencedirect.com/science/article/pii/S0968089613008298) - final per-assay-arm closure of the ChEMBL "T790M/L858M" vs the paper's "T790M/L858R" discrepancy (abstract and keywords both read L858R; remap remains proposed-only). This article has no supplementary files.
All other targeted content has been read and extracted, including the Jang 2017 methods and the AST1306 Text S1.
