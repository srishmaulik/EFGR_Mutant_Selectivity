# EGFR Compound Resolution Follow-up v2

No training, no Git writes, original outputs unchanged, no adapter released.

## Identity Status
source_name     chembl_id pubchem_cid                                                   smiles                                         canonical_smiles           expected_inchikey         calculated_inchikey  inchikey_match                                                                                                                                                                                                                                                                    source_urls                  retrieval_status                                                                         cache_files rdkit_version                                                                                                                               notes
     WZ4002 CHEMBL1229592    44607530 C=CC(=O)Nc1cccc(Oc2nc(Nc3ccc(N4CCN(C)CC4)cc3OC)ncc2Cl)c1 C=CC(=O)Nc1cccc(Oc2nc(Nc3ccc(N4CCN(C)CC4)cc3OC)ncc2Cl)c1 ITTRLTNMFYIYPA-UHFFFAOYSA-N ITTRLTNMFYIYPA-UHFFFAOYSA-N            True    https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/WZ4002/property/Title%2CCanonicalSMILES%2CIsomericSMILES%2CInChIKey%2CMolecularFormula/JSON;https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key=ITTRLTNMFYIYPA-UHFFFAOYSA-N fetched_http_200;fetched_http_200       evidence/cache/WZ4002_39d8cbc64a84.txt;evidence/cache/WZ4002_40e722fea509.txt     2026.09.1 supplied representation has no disconnected counterion and no specified stereocenters; no salt/stereo/protonation change introduced
 CL-387,785   CHEMBL91867        2776                  CC#CC(=O)Nc1ccc2ncnc(Nc3cccc(Br)c3)c2c1                  CC#CC(=O)Nc1ccc2ncnc(Nc3cccc(Br)c3)c2c1 BTYYWOYVBXILOJ-UHFFFAOYSA-N BTYYWOYVBXILOJ-UHFFFAOYSA-N            True https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/CL-387785/property/Title%2CCanonicalSMILES%2CIsomericSMILES%2CInChIKey%2CMolecularFormula/JSON;https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key=BTYYWOYVBXILOJ-UHFFFAOYSA-N fetched_http_200;fetched_http_200 evidence/cache/CL-387785_46d6e924befa.txt;evidence/cache/CL-387785_fa46459fc902.txt     2026.09.1 supplied representation has no disconnected counterion and no specified stereocenters; no salt/stereo/protonation change introduced
   PD168393  CHEMBL285063        4708                   C=CC(=O)Nc1ccc2ncnc(Nc3cccc(Br)c3)c2c1                   C=CC(=O)Nc1ccc2ncnc(Nc3cccc(Br)c3)c2c1 HTUBKQUPEREOGA-UHFFFAOYSA-N HTUBKQUPEREOGA-UHFFFAOYSA-N            True  https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/PD168393/property/Title%2CCanonicalSMILES%2CIsomericSMILES%2CInChIKey%2CMolecularFormula/JSON;https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key=HTUBKQUPEREOGA-UHFFFAOYSA-N fetched_http_200;fetched_http_200   evidence/cache/PD168393_a67e7fa6b381.txt;evidence/cache/PD168393_c6768033b1e0.txt     2026.09.1 supplied representation has no disconnected counterion and no specified stereocenters; no salt/stereo/protonation change introduced

## Affected Rows
Unique affected source records: 41
compound
WZ4002        18
CL-387,785    18
PD168393       5

## Gate Outcomes
{'adapter_promotion_blocked_by_policy_pending_task_genotype_review': 41, 'task_membership:UNVERIFIED': 37, 'genotype_mapping:UNVERIFIED': 29, 'endpoint_scope:DECISION_POINT': 5, 'bound_status:FAIL': 4}

## Fingerprint Cache
source_name         compound_key                   status  shape                  source
     WZ4002 CHEMBL:CHEMBL1229592 generated_isolated_cache   2048 verified_structures.csv
 CL-387,785   CHEMBL:CHEMBL91867 generated_isolated_cache   2048 verified_structures.csv
   PD168393  CHEMBL:CHEMBL285063 generated_isolated_cache   2048 verified_structures.csv

## Genotype Mapping Concerns
Deletion-background rows and vIII remain pending_genotype_mapping_review/unverified. A289V and R108K are preserved literally as point-mutation strings but GI50 remains a separate endpoint decision point. No global frozen-pool corruption is claimed.

## Protected Hashes
See reports/hash_snapshot_before.csv and reports/hash_snapshot_after.csv; tests/test_results.csv records comparison.

## Decision
All rows remain proposals. The previous S2_055 adapter remains on hold pending task-genotype review.
