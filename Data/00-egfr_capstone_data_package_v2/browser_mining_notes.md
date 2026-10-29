# Browser mining notes 2026-10-15 (cloud browser, config-c)

## Lee 2013 Cancer Discovery 3(2):168-181 (10.1158/2159-8290.CD-12-0357) - free full text via AACR
Ki Value Assessment (In Vitro Inhibitory Enzyme Kinetic Assays), verbatim from Methods:
EGFR proteins from Invitrogen or Carna Biosciences. Constructs: WT (aa668-1210), T790M (aa668-1210), L858R (aa668-1210), L858R/T790M (aa668-1210), delE746_A750 (aa669-745,751-1210), delE746_A750/T790M (aa669-745,751-1210). Enzyme conc: WT 0.006, T790M 0.017, L858R 0.016, L858R/T790M 0.0092, delE746_A750 0.004, delE746_A750/T790M 0.0046 uM. Inhibitor preincubated 30 min in 50 mM HEPES pH 7.5, 10 mM MgCl2, 4 mM MnCl2, 0.01% Brij-35, 1 mM DTT; then 5 uM ATP + 1 uM Fl-EEPLYWSFPAKKK-CONH2 peptide (Caliper); 30 min (60 min for T790M); EDTA 80 mM stop; mobility-shift chip, LabChip 3000. Morrison equation fit. Ki = Morrison_Ki/(1+[ATP]/Km) for competitive inhibitors. ATP Km (uM): WT 1.7, T790M 2.0, L858R 5.3, L858R/T790M 1.3, delE746_A750 2.8, delE746_A750/T790M 2.1.

## jm501578n (CHEMBL3351701, Genentech WT-sparing, gold OA full text)
"Enzymatic assays - Experiments were carried out as previously described. (31)"; ref 31 = Lee 2013 above. Its 24 ChEMBL Ki pairs: 5 uM ATP, Caliper format, genotype Km from Lee 2013.

## 2c01434 (CHEMBL5380802, furanopyrimidine follow-up, gold OA full text) - methods excerpt:
coring poses were retrieved and analyzed.

EGFRWT and EGFRL858R/T790M Enzyme Inhibition Assays

Kinase-Glo Plus Luminescent Kinase Assay (Promega) was used to test the inhibition potential of the newly synthesized compounds for GST-EGFR (G696-G1022) wild-type and L858R/T790M double-mutant recombinant proteins. Detailed methodology for carrying out the enzyme inhibition assay could be found in our previous publication. (28)

Cell Proliferation Assay and Western Blot Analysis

A431 (wild-type EGFR overexpressing) and H1975 (double-mutant overexpressing) cells were exposed to test compounds for 96 h and the cell proliferation was determined by the MTS method. Western blot analysis was performedy synthesized compounds for GST-EGFR (G696-G1022) wild-type and L858R/T790M double-mutant recombinant proteins. Detailed methodology for carrying out the enzyme inhibition assay could be found in our previous publication. (28)

Cell Proliferation Assay and Western Blot Analysis

A431 (wild-type EGFR overexpressing) and H1975 (double-mutant overexpressing) cells were exposed to test compounds for 96 h and the cell proliferation was determined by the MTS method. Western blot analysis was performed by exposing the cells (A431 and H1975) to the test compound for 1 h. Drug-treated cells were lysed and subjected to western blot analysis. Refer to our previous publication for detailed methods of ce

Detailed enzyme-assay ATP concentration deferred to its ref (28) = Lin 2019 J Med Chem 62:10108-10123 (10.1021/acs.jmedchem.9b00722). That main text is paywalled (browser confirmed real paywall, $48 PPV) and its SI is chemistry-only => ATP for CHEMBL5380802's 45 IC50 pairs remains UNVERIFIED (method family: Promega Kinase-Glo Plus, GST-EGFR G696-G1022, both arms).

## Z'-LYTE papers (Ding lab, Guangzhou)
jm201591k_si_001.pdf and jm401045n_si_001.pdf (both free ACS SI, fetched via browser) carry the identical Invitrogen Z'-LYTE FRET protocol: 40 uM ATP stock in 1.33x kinase buffer, 2.5 uL into 10 uL reaction = 10 uM final ATP; kinase/peptide mix with 4 uM Tyr4 peptide (2 uM final); 1.5 h RT kinase reaction + 1 h development; EnVision reader. Arms: jm201591k WT/T790M/L858R/L858R-T790M/L861Q; jm401045n WT/L858R/L858R-T790M.

## 3c01165 (CHEMBL5370655, 4th-gen C797S, paywalled main text)
Free SI CSV (jm3c01165_si_005) header: "EGFR L858R/T790M/C797S IC50(nM) (0.5 uM ATP)" and "(1mM ATP)" - triple-mutant arm measured at both ATP concentrations (ATP-shift). Columns for 19del/TM/CS, L858R/T790M, L858R, WT carry no ATP annotation => partial verification only.
