#!/usr/bin/env python3
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdFingerprintGenerator
    RDKIT_AVAILABLE = True
except Exception:
    Chem = None
    rdBase = None
    rdFingerprintGenerator = None
    RDKIT_AVAILABLE = False

PROJECT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
OLD = PROJECT / "Data/integration/egfr_candidates_20261109"
PREP = PROJECT / "modeling_prep_mtl_20261108_204359"
EXP = PROJECT / "experiment1_setup"
EVAL = PROJECT / "eval_config_experiment1"

STRUCTURES = [
    {
        "source_name": "WZ4002", "chembl_id": "CHEMBL1229592", "pubchem_cid": "44607530",
        "expected_inchikey": "ITTRLTNMFYIYPA-UHFFFAOYSA-N",
        "smiles": "C=CC(=O)Nc1cccc(Oc2nc(Nc3ccc(N4CCN(C)CC4)cc3OC)ncc2Cl)c1",
        "urls": [
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/WZ4002/property/Title%2CCanonicalSMILES%2CIsomericSMILES%2CInChIKey%2CMolecularFormula/JSON",
            "https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key=ITTRLTNMFYIYPA-UHFFFAOYSA-N",
        ],
    },
    {
        "source_name": "CL-387,785", "chembl_id": "CHEMBL91867", "pubchem_cid": "2776",
        "expected_inchikey": "BTYYWOYVBXILOJ-UHFFFAOYSA-N",
        "smiles": "CC#CC(=O)Nc1ccc2ncnc(Nc3cccc(Br)c3)c2c1",
        "urls": [
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/CL-387785/property/Title%2CCanonicalSMILES%2CIsomericSMILES%2CInChIKey%2CMolecularFormula/JSON",
            "https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key=BTYYWOYVBXILOJ-UHFFFAOYSA-N",
        ],
    },
    {
        "source_name": "PD168393", "chembl_id": "CHEMBL285063", "pubchem_cid": "4708",
        "expected_inchikey": "HTUBKQUPEREOGA-UHFFFAOYSA-N",
        "smiles": "C=CC(=O)Nc1ccc2ncnc(Nc3cccc(Br)c3)c2c1",
        "urls": [
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/PD168393/property/Title%2CCanonicalSMILES%2CIsomericSMILES%2CInChIKey%2CMolecularFormula/JSON",
            "https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key=HTUBKQUPEREOGA-UHFFFAOYSA-N",
        ],
    },
]

def clean(x):
    if pd.isna(x): return ""
    return str(x).strip()

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def snapshot(label):
    paths = []
    for base in [OLD, PREP, EXP, EVAL]:
        if base.exists():
            paths.extend([p for p in base.rglob("*") if p.is_file()])
    rows = []
    for p in sorted(paths):
        rows.append({"snapshot": label, "path": str(p.relative_to(PROJECT)), "sha256": sha256(p)})
    out = pd.DataFrame(rows)
    out.to_csv(BASE / "reports" / f"hash_snapshot_{label}.csv", index=False)
    return out

def canonicalize(smiles):
    if not RDKIT_AVAILABLE:
        return "", "", "rdkit_unavailable"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", "", "parse_failed"
    return Chem.MolToSmiles(mol, isomericSmiles=True), Chem.MolToInchiKey(mol), "ok"

def fetch_url(url, label):
    safe = hashlib.sha1(url.encode()).hexdigest()[:12]
    out = BASE / "evidence/cache" / f"{label}_{safe}.txt"
    meta = {"url": url, "retrieval_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": "not_attempted", "cache_file": str(out.relative_to(BASE))}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "local-egfr-audit/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
            out.write_bytes(data)
            meta["status"] = f"fetched_http_{resp.status}"
    except Exception as e:
        out.write_text(f"FETCH_FAILED\n{url}\n{e}\n")
        meta["status"] = f"fetch_failed:{type(e).__name__}"
    return meta

def verify_structures():
    rows = []
    for s in STRUCTURES:
        can, ik, status = canonicalize(s["smiles"])
        metas = [fetch_url(u, s["source_name"].replace(",", "").replace(" ", "_")) for u in s["urls"]]
        ok = status == "ok" and ik == s["expected_inchikey"]
        rows.append({
            "source_name": s["source_name"], "chembl_id": s["chembl_id"], "pubchem_cid": s["pubchem_cid"],
            "smiles": s["smiles"], "canonical_smiles": can, "expected_inchikey": s["expected_inchikey"],
            "calculated_inchikey": ik, "inchikey_match": ok, "source_urls": ";".join(s["urls"]),
            "retrieval_status": ";".join(m["status"] for m in metas),
            "cache_files": ";".join(m["cache_file"] for m in metas),
            "rdkit_version": rdBase.rdkitVersion if RDKIT_AVAILABLE else "unavailable",
            "notes": "supplied representation has no disconnected counterion and no specified stereocenters; no salt/stereo/protonation change introduced",
        })
    df = pd.DataFrame(rows)
    df.to_csv(BASE / "verified_structures.csv", index=False)
    return df

def load_tables():
    return {
        "excluded": pd.read_csv(OLD / "staging/excluded_training_candidates.csv", dtype=str).fillna(""),
        "gi50": pd.read_csv(OLD / "staging/gi50_decision_point.csv", dtype=str).fillna(""),
        "overlap": pd.read_csv(OLD / "overlap/overlap_report.csv", dtype=str).fillna(""),
        "resolved_old": pd.read_csv(OLD / "resolved/resolved_compounds.csv", dtype=str).fillna(""),
        "task_manifest": pd.read_csv(PREP / "task_manifest.csv", dtype=str).fillna(""),
        "old_compounds": pd.read_csv(EXP / "reports/old_holdout_protection_compounds.csv", dtype=str).fillna(""),
        "old_docs": pd.read_csv(EXP / "reports/old_holdout_protection_docs.csv", dtype=str).fillna(""),
    }

def build_affected(structures, tables):
    struct_by_name = {r["source_name"]: r for _, r in structures.iterrows()}
    aliases = {"WZ4002": "WZ4002", "CL-387,785": "CL-387,785", "PD168393": "PD168393"}
    affected_parts = []
    ex = tables["excluded"]
    mask = ex["exclusion_reason"].str.contains("compound_unresolved", na=False) & ex["compound"].isin(["WZ4002", "CL-387,785"])
    affected_parts.append(ex.loc[mask].assign(source_staging_file="excluded_training_candidates.csv"))
    gi = tables["gi50"]
    affected_parts.append(gi.loc[gi["compound"].eq("PD168393")].assign(source_staging_file="gi50_decision_point.csv"))
    aff = pd.concat(affected_parts, ignore_index=True, sort=False).drop_duplicates("record_id", keep="first")
    rows = []
    for _, r in aff.iterrows():
        st = struct_by_name.get(clean(r["compound"]), {})
        rows.append({**r.to_dict(), "resolved_chembl_id": st.get("chembl_id", ""), "resolved_pubchem_cid": st.get("pubchem_cid", ""), "resolved_canonical_smiles": st.get("canonical_smiles", ""), "resolved_inchikey": st.get("calculated_inchikey", ""), "source_record_identity": clean(r.get("record_id"))})
    out = pd.DataFrame(rows)
    out.to_csv(BASE / "affected_rows.csv", index=False)
    return out

def proposals(affected, structures, tables):
    task_keys = set(tables["task_manifest"]["task_key"])
    heldout = set(tables["old_compounds"]["id_value"])
    old_docs = set(tables["old_docs"]["document_id"])
    struct_by_name = {r["source_name"]: r for _, r in structures.iterrows()}
    rows = []
    for _, r in affected.iterrows():
        st = struct_by_name.get(clean(r["compound"]), {})
        compound_key = "CHEMBL:" + st.get("chembl_id", "") if st.get("chembl_id") else ""
        source_geno = clean(r.get("genotype_as_source"))
        genotype_mapping_status = "unverified"
        if source_geno in {"L858R", "L844V", "L718Q", "C797S", "T790M", "L858R/T790M", "T790M/L858R", "A289V", "R108K"}:
            genotype_mapping_status = "literal_point_mutation_preserved"
        if "Δ" in source_geno or "E746" in source_geno or "vIII" in source_geno:
            genotype_mapping_status = "pending_genotype_mapping_review"
        endpoint = clean(r.get("endpoint"))
        assay_format = "cellular"
        genotype_label = source_geno.replace("/", "+")
        task_key = f"MUTANT|{genotype_label}|{endpoint}|{assay_format}" if genotype_label != "WT" else f"WT|WT|{endpoint}|{assay_format}"
        exact_positive = clean(r.get("qualifier_as_printed")) == "" and endpoint.upper() in {"IC50", "GI50"}
        pactivity = ""
        if exact_positive:
            try:
                value = float(r.get("value_numeric"))
                units = clean(r.get("units"))
                if units == "nM": molar = value * 1e-9
                elif units == "uM": molar = value * 1e-6
                else: molar = math.nan
                if molar > 0: pactivity = -math.log10(molar)
            except Exception:
                pass
        gates = {
            "structure_identity": "PASS" if st.get("inchikey_match") else "FAIL",
            "source_record_absence": "PASS" if clean(r.get("overlap_classification")) == "verified_absent_from_current_pool" else "UNVERIFIED",
            "compound_holdout": "FAIL" if compound_key in heldout else "PASS",
            "document_holdout": "FAIL" if clean(r.get("source_paper_doi")) in old_docs else "PASS",
            "genotype_mapping": "UNVERIFIED" if genotype_mapping_status != "literal_point_mutation_preserved" else "PASS",
            "endpoint_scope": "PASS" if endpoint == "IC50" else "DECISION_POINT",
            "bound_status": "FAIL" if clean(r.get("qualifier_as_printed")).startswith(">") else "PASS",
            "task_membership": "PASS" if task_key in task_keys else "UNVERIFIED",
        }
        blocked = []
        for k, v in gates.items():
            if v != "PASS": blocked.append(f"{k}:{v}")
        blocked.append("adapter_promotion_blocked_by_policy_pending_task_genotype_review")
        rows.append({
            "record_id": r.get("record_id", ""), "compound": r.get("compound", ""), "source_paper_doi": r.get("source_paper_doi", ""),
            "source_table": r.get("source_table", ""), "genotype_as_source": source_geno, "endpoint": endpoint,
            "value_raw": r.get("value_raw", ""), "value_numeric": r.get("value_numeric", ""), "qualifier_as_printed": r.get("qualifier_as_printed", ""), "units": r.get("units", ""),
            "assay_context": r.get("assay_context", ""), "resolved_chembl_id": st.get("chembl_id", ""),
            "resolved_pubchem_cid": st.get("pubchem_cid", ""), "canonical_smiles": st.get("canonical_smiles", ""),
            "expected_inchikey": st.get("expected_inchikey", ""), "calculated_inchikey": st.get("calculated_inchikey", ""),
            "compound_key_proposal": compound_key, "proposed_task_key": task_key, "pActivity_if_exact_concentration": pactivity,
            **{f"gate_{k}": v for k, v in gates.items()}, "blocked_reasons": ";".join(blocked),
            "proposal_status": "proposal_only_no_adapter_release",
        })
    out = pd.DataFrame(rows)
    out.to_csv(BASE / "candidate_proposals.csv", index=False)
    return out

def fingerprint_cache(structures, proposals):
    config = json.loads((OLD / "fingerprints/fingerprint_config.json").read_text()) if (OLD / "fingerprints/fingerprint_config.json").exists() else {}
    rows = []
    fps = []
    if not RDKIT_AVAILABLE or not config.get("verified"):
        pd.DataFrame(columns=["source_name", "compound_key", "status", "shape", "source"]).to_csv(BASE / "fingerprints/fingerprint_cache_manifest.csv", index=False)
        return
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    for _, st in structures.iterrows():
        key = "CHEMBL:" + st["chembl_id"]
        mol = Chem.MolFromSmiles(st["canonical_smiles"])
        if mol is None:
            rows.append({"source_name": st["source_name"], "compound_key": key, "status": "parse_failed", "shape": "", "source": ""}); continue
        arr = np.asarray(fpgen.GetFingerprintAsNumPy(mol), dtype=np.int8)
        rows.append({"source_name": st["source_name"], "compound_key": key, "status": "generated_isolated_cache", "shape": f"{arr.shape[0]}", "source": "verified_structures.csv"})
        fps.append(arr)
    X = np.vstack(fps).astype(np.int8) if fps else np.zeros((0, 2048), dtype=np.int8)
    np.savez_compressed(BASE / "fingerprints/resolved_compound_fingerprints.npz", X=X)
    pd.DataFrame(rows).to_csv(BASE / "fingerprints/fingerprint_cache_manifest.csv", index=False)

def tests(structures, affected, props):
    results = []
    def add(check, ok, detail=""):
        results.append({"check": check, "result": "PASS" if ok else "FAIL", "detail": detail})
    add("inchikey_matches", bool(structures["inchikey_match"].all()))
    add("source_record_dedup", affected["record_id"].is_unique, f"rows={len(affected)} unique={affected['record_id'].nunique()}")
    add("all_genotype_components_preserved", not props["genotype_as_source"].fillna("").eq("").any())
    add("gi50_not_in_ic50", not ((props["endpoint"].eq("GI50")) & props["proposed_task_key"].str.contains("IC50", na=False)).any())
    add("no_adapter_promotion", props["proposal_status"].eq("proposal_only_no_adapter_release").all())
    before = pd.read_csv(BASE / "reports/hash_snapshot_before.csv")
    after = snapshot("after")
    merged = before.merge(after, on="path", suffixes=("_before", "_after"))
    add("protected_hashes_unchanged", bool((merged["sha256_before"] == merged["sha256_after"]).all()), f"checked={len(merged)}")
    pd.DataFrame(results).to_csv(BASE / "tests/test_results.csv", index=False)
    if not all(r["result"] == "PASS" for r in results): raise SystemExit(2)

def summary(structures, affected, props):
    overlap_counts = props["gate_source_record_absence"].value_counts().to_dict()
    gate_counts = props["blocked_reasons"].str.get_dummies(sep=";").sum().sort_values(ascending=False).to_dict() if len(props) else {}
    fpman = pd.read_csv(BASE / "fingerprints/fingerprint_cache_manifest.csv") if (BASE / "fingerprints/fingerprint_cache_manifest.csv").exists() else pd.DataFrame()
    lines = [
        "# EGFR Compound Resolution Follow-up v2", "",
        "No training, no Git writes, original outputs unchanged, no adapter released.", "",
        "## Identity Status", structures.to_string(index=False), "",
        "## Affected Rows", f"Unique affected source records: {len(affected)}", affected["compound"].value_counts().to_string(), "",
        "## Gate Outcomes", str(gate_counts), "",
        "## Fingerprint Cache", fpman.to_string(index=False) if len(fpman) else "No fingerprints cached.", "",
        "## Genotype Mapping Concerns", "Deletion-background rows and vIII remain pending_genotype_mapping_review/unverified. A289V and R108K are preserved literally as point-mutation strings but GI50 remains a separate endpoint decision point. No global frozen-pool corruption is claimed.", "",
        "## Protected Hashes", "See reports/hash_snapshot_before.csv and reports/hash_snapshot_after.csv; tests/test_results.csv records comparison.", "",
        "## Decision", "All rows remain proposals. The previous S2_055 adapter remains on hold pending task-genotype review."
    ]
    (BASE / "SUMMARY.md").write_text("\n".join(lines) + "\n")

def main():
    snapshot("before")
    structures = verify_structures()
    tables = load_tables()
    affected = build_affected(structures, tables)
    props = proposals(affected, structures, tables)
    fingerprint_cache(structures, props)
    tests(structures, affected, props)
    summary(structures, affected, props)
    print("compound resolution follow-up complete", BASE)

if __name__ == "__main__":
    main()
