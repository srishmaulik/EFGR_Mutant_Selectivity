#!/usr/bin/env python3
import csv
import hashlib
import json
import math
import re
import shutil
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
PREP = PROJECT / "modeling_prep_mtl_20261108_204359"
EXP = PROJECT / "experiment1_setup"
EVAL = PROJECT / "eval_config_experiment1"
SOURCE_DIRS = [PROJECT / "new_data_explore", PROJECT, Path.home() / "Downloads"]

RAW_HASHES = {
    "egfr_verified_cellular_subset": "51a5a82984b0cc57d30e7f4fcc5127f83123d6a16eadbbabe9340a84927704b6",
    "egfr_provisional_bindkin_leads": "7caa5e403d122e838eb2fd64f8abb03ed05583edceb6345a21afc6c6f0855341",
    "egfr_quarantined_rows": "6cc8591b4cdea6cf216808a97880ea8a97cafbabb7cb588c5c6be8525541de39",
}
CANON_HASHES = {
    "egfr_verified_cellular_subset": "e90c89c77c5ef2f6e1d6cddf3465c547273791ce415185bcc138e83e74ca13e4",
    "egfr_provisional_bindkin_leads": "31e09821a0a41761bcb74e2dbb91ddf6b3c17475ea95b80fce386e841a86a89c",
    "egfr_quarantined_rows": "aad62a8ec315f0f66c57b76091165af9a5f9583c71c5fdbb94b7309c62b1b498",
}
CANON_NAMES = {
    "egfr_verified_cellular_subset": "egfr_verified_cellular_subset.csv",
    "egfr_provisional_bindkin_leads": "egfr_provisional_bindkin_leads.csv",
    "egfr_quarantined_rows": "egfr_quarantined_rows.csv",
}
SCHEMAS = {
    "egfr_verified_cellular_subset": ["record_id","source_paper_doi","source_table","genotype_as_source","mutation_status","cell_or_protein_system","compound","compound_identity_basis","endpoint","value_raw","value_numeric","qualifier_as_printed","units","assay_class","assay_context","unit_and_genotype_support","caveats"],
    "egfr_provisional_bindkin_leads": ["record_id","source_paper_doi","source_table","genotype_as_source","mutation_status","cell_or_protein_system","compound","compound_identity_basis","endpoint","value_raw","value_numeric","qualifier_as_printed","units","assay_class","assay_context","unit_and_genotype_support","caveats"],
    "egfr_quarantined_rows": ["source_table","row_label","compound","value_raw","why_quarantined"],
}
ALIASES = {
    "bibw-2992": "afatinib",
    "bibw2992": "afatinib",
    "cl-387,785": "cl-387785",
    "cl-387785": "cl-387785",
}

def clean(x):
    if pd.isna(x): return ""
    return str(x).strip()

def norm_name(x):
    s = clean(x).lower().replace("–", "-").replace("—", "-")
    if "bibw-2992" in s or "bibw2992" in s:
        return "afatinib"
    s = re.sub(r"\s+", " ", s)
    return ALIASES.get(s, s)

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def canonical_csv_hash(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = list(csv.reader(text.splitlines()))
    joined = chr(30).join(chr(31).join(fields) for fields in rows)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest(), len(rows)

def canonicalize_smiles(smi):
    if not RDKIT_AVAILABLE or not clean(smi): return "", "", "rdkit_unavailable_or_missing"
    mol = Chem.MolFromSmiles(clean(smi))
    if mol is None: return "", "", "rdkit_parse_failed"
    return Chem.MolToSmiles(mol, isomericSmiles=True), Chem.MolToInchiKey(mol), ""

def find_package_files():
    found = {}
    readmes = []
    for root in SOURCE_DIRS:
        if not root.exists(): continue
        for p in root.rglob("*"):
            if not p.is_file(): continue
            name = p.name.lower()
            for key in CANON_NAMES:
                if name.startswith(key) and name.endswith(".csv") and key not in found:
                    found[key] = p
            if name.startswith("readme") and name.endswith(".md"):
                try:
                    if "egfr genotype-annotated candidate records" in p.read_text(errors="ignore").lower():
                        readmes.append(p)
                except Exception:
                    pass
    return found, readmes

def hash_snapshot():
    paths = []
    for p in [PREP / "mtl_training_matrices.npz", PREP / "row_manifest.csv", PREP / "task_manifest.csv", PREP / "measurements_ledger.csv", EXP / "splits" / "split_assignments.csv"]:
        if p.exists(): paths.append(p)
    for p in sorted((EXP / "reports").glob("old_holdout_protection_*.csv")) + sorted(EVAL.glob("*")):
        if p.is_file(): paths.append(p)
    rows=[]
    for p in sorted(set(paths)):
        rows.append({"path": str(p.relative_to(PROJECT)), "sha256": sha256(p)})
    return pd.DataFrame(rows)

def verify_and_copy_inputs():
    found, readmes = find_package_files()
    rows=[]
    verified={}
    for key, expected_raw in RAW_HASHES.items():
        p = found.get(key)
        rec={"input_key": key, "source_path": str(p) if p else "", "raw_sha256": "", "canonical_sha256": "", "verification_tier": "missing", "copied_to": "", "header_ok": False, "rows_including_header": 0}
        if p and p.exists():
            raw=sha256(p); rec["raw_sha256"]=raw
            if raw == expected_raw:
                rec["verification_tier"]="tier1_raw"
            else:
                can, n = canonical_csv_hash(p); rec["canonical_sha256"]=can; rec["rows_including_header"]=n
                if can == CANON_HASHES[key]: rec["verification_tier"]="tier2_canonical"
            if rec["verification_tier"] in {"tier1_raw","tier2_canonical"}:
                df=pd.read_csv(p, nrows=0)
                rec["header_ok"] = list(df.columns)==SCHEMAS[key]
                if rec["header_ok"]:
                    dest=BASE/"raw"/CANON_NAMES[key]
                    shutil.copy2(p,dest)
                    rec["copied_to"]=str(dest.relative_to(BASE))
                    verified[key]=dest
        rows.append(rec)
    for rp in readmes:
        dest=BASE/"raw"/"README.md"
        if not dest.exists(): shutil.copy2(rp,dest)
    out=pd.DataFrame(rows)
    out.to_csv(BASE/"reports"/"input_verification.csv", index=False)
    return verified, readmes, out

def build_structure_inventory():
    ledger=pd.read_csv(PREP/"measurements_ledger.csv", dtype=str, low_memory=False)
    chembl=pd.read_csv(PROJECT/"Data/00-egfr_capstone_data_package_v2/egfr_chembl37_labeled.csv", dtype=str, low_memory=False)
    inv=[]
    for _,r in ledger.dropna(subset=["smiles_canonical"]).iterrows():
        inv.append({"name_norm":"", "compound_chembl_id":clean(r.get("compound_chembl_id")), "compound_key":clean(r.get("resolved_compound_id")), "canonical_smiles":clean(r.get("smiles_canonical")), "inchikey":clean(r.get("inchikey")), "evidence":"prepared ledger"})
    for _,r in chembl.iterrows():
        name=clean(r.get("molecule_pref_name"))
        smi=clean(r.get("canonical_smiles"))
        if smi:
            can,ik,err=canonicalize_smiles(smi)
            inv.append({"name_norm":norm_name(name), "compound_chembl_id":clean(r.get("molecule_chembl_id")), "compound_key":"CHEMBL:"+clean(r.get("molecule_chembl_id")) if clean(r.get("molecule_chembl_id")) else "", "canonical_smiles":can or smi, "inchikey":ik, "evidence":"ChEMBL labeled molecule_pref_name"})
    return pd.DataFrame(inv), ledger

def parse_bindkin_smiles(compound):
    m=re.search(r"SMILES\s+(.+)$", clean(compound))
    return m.group(1).strip() if m else ""

def resolve_compounds(verified):
    inv, ledger = build_structure_inventory()
    cellular=pd.read_csv(verified["egfr_verified_cellular_subset"]) if "egfr_verified_cellular_subset" in verified else pd.DataFrame()
    bind=pd.read_csv(verified["egfr_provisional_bindkin_leads"]) if "egfr_provisional_bindkin_leads" in verified else pd.DataFrame()
    needed=sorted(set(cellular.get("compound", pd.Series(dtype=str)).map(clean)) | set(bind.get("compound", pd.Series(dtype=str)).map(clean)))
    rows=[]
    for name in needed:
        n=norm_name(name)
        source=""
        if name in set(bind.get("compound", [])):
            smi=parse_bindkin_smiles(name)
            if smi:
                can,ik,err=canonicalize_smiles(smi)
                compound_key = "IK:"+ik if ik else ("SMILES:"+can if can else "")
                rows.append({"name_as_source":name,"alias_basis":"PDB ligand SMILES in package","matched_inventory_id":"","canonical_smiles":can,"compound_key":compound_key,"status":"resolved" if can else "unresolved","evidence_note":"parsed BINDKIN package SMILES; provisional only"})
                continue
        matches=inv[(inv["name_norm"]==n) & inv["canonical_smiles"].astype(str).ne("")]
        if matches.empty and n=="afatinib": matches=inv[inv["name_norm"].eq("afatinib")]
        if len(matches):
            m=matches.iloc[0]
            rows.append({"name_as_source":name,"alias_basis":"documented alias" if norm_name(name)!=clean(name).lower() else "exact molecule_pref_name","matched_inventory_id":m["compound_chembl_id"],"canonical_smiles":m["canonical_smiles"],"compound_key":m["compound_key"],"status":"resolved","evidence_note":m["evidence"]})
        else:
            rows.append({"name_as_source":name,"alias_basis":"","matched_inventory_id":"","canonical_smiles":"","compound_key":"","status":"unresolved","evidence_note":"no existing inventory name/alias match; no guessing"})
    out=pd.DataFrame(rows)
    out.to_csv(BASE/"resolved"/"resolved_compounds.csv", index=False)
    return out, ledger

def normalize_genotype(g):
    s=clean(g).replace("/","+").replace(",","+")
    if not s: return "", True, "missing"
    if s.upper()=="WT": return "WT", True, "explicit WT"
    if s.lower()=="viii": return s, False, "vIII mapping unverified"
    toks=re.findall(r"[A-Z]\d{2,4}[A-Z]", s)
    if toks and "+".join(toks)==s: return "+".join(toks), True, "explicit point mutation token(s) in source row"
    if toks and all(t in s for t in toks): return "+".join(toks), True, "explicit point mutation token(s) in source row"
    return s, False, "no verified mapping"

def overlap_and_stage(verified, resolved, ledger):
    task_keys=set(pd.read_csv(PREP/"task_manifest.csv")["task_key"])
    old_comp=set(pd.read_csv(EXP/"reports/old_holdout_protection_compounds.csv")["id_value"].astype(str))
    old_docs=set(pd.read_csv(EXP/"reports/old_holdout_protection_docs.csv")["document_id"].astype(str))
    # DOI/doc overlap from ledger.
    doi_docs=set(ledger.get("doi", pd.Series(dtype=str)).dropna().astype(str)) | set(ledger.get("document_key", pd.Series(dtype=str)).dropna().astype(str))
    resmap={r["name_as_source"]:r for _,r in resolved.iterrows()}
    overlap=[]; adapter=[]; censored=[]; newtasks=[]; gi50=[]; bindkin=[]; excluded=[]
    cellular=pd.read_csv(verified["egfr_verified_cellular_subset"]) if "egfr_verified_cellular_subset" in verified else pd.DataFrame()
    for _,r in cellular.iterrows():
        compound=clean(r["compound"]); recid=clean(r["record_id"]); endpoint=clean(r["endpoint"])
        res=resmap.get(compound, {})
        glabel,gok,gnote=normalize_genotype(r["genotype_as_source"])
        source_doc=clean(r["source_paper_doi"])
        # No real provider IDs to match; classify absent if DOI not in current pool docs and source record id absent.
        rec_match=ledger[ledger["source_record_id"].astype(str).eq(recid)]
        if len(rec_match): cls="verified_duplicate"; ev="source_record_id matches current pool"
        elif source_doc not in doi_docs: cls="verified_absent_from_current_pool"; ev="source DOI absent from current pool document/source inventory; no source_record_id match"
        else: cls="notmatched_uncertain"; ev="source DOI represented or traceability incomplete; no measurement-level record identity"
        ov={"record_id":recid,"source_paper_doi":source_doc,"source_table":clean(r["source_table"]),"compound":compound,"endpoint":endpoint,"genotype_as_source":clean(r["genotype_as_source"]),"overlap_classification":cls,"evidence":ev,"genotype_label":glabel,"genotype_verified":gok,"genotype_evidence":gnote,"compound_key":res.get("compound_key", ""),"compound_status":res.get("status", "unresolved")}
        overlap.append(ov)
        qualifier=clean(r["qualifier_as_printed"])
        task_key=f"MUTANT|{glabel}|{endpoint}|cellular" if glabel != "WT" else f"WT|WT|{endpoint}|cellular"
        base={**ov,"value_raw":clean(r["value_raw"]),"value_numeric":clean(r["value_numeric"]),"qualifier_as_printed":qualifier,"units":clean(r["units"]),"assay_class":clean(r["assay_class"]),"assay_context":clean(r["assay_context"]),"caveats":clean(r["caveats"]),"task_key":task_key}
        if endpoint.upper()=="GI50": gi50.append({**base,"decision":"GI50 endpoint decision point; never mixed with IC50"}); continue
        eligible = cls=="verified_absent_from_current_pool" and res.get("status")=="resolved" and gok and res.get("compound_key") not in old_comp and source_doc not in old_docs
        if not eligible:
            reason=[]
            if cls!="verified_absent_from_current_pool": reason.append(cls)
            if res.get("status")!="resolved": reason.append("compound_unresolved")
            if not gok: reason.append("genotype_unverified")
            if res.get("compound_key") in old_comp: reason.append("heldout_compound")
            if source_doc in old_docs: reason.append("heldout_document")
            excluded.append({**base,"exclusion_reason":";".join(reason)}); continue
        if qualifier.startswith(">"):
            censored.append({**base,"decision":"censored_bound_excluded_from_exact_regression"}); continue
        if task_key not in task_keys:
            newtasks.append({**base,"decision":"task key not present in current 135"}); continue
        val_nm=float(r["value_numeric"]); pactivity=-math.log10(val_nm*1e-9)
        adapter.append({**base,"canonical_smiles":res.get("canonical_smiles"),"pActivity":pactivity,"raw_value":clean(r["value_raw"]),"raw_units":clean(r["units"]),"compound_key":res.get("compound_key"),"adapter_status":"optional_training_candidate"})
    if "egfr_provisional_bindkin_leads" in verified:
        bdf=pd.read_csv(verified["egfr_provisional_bindkin_leads"])
        for _,r in bdf.iterrows():
            res=resmap.get(clean(r["compound"]), {})
            cls="notmatched_uncertain"; ev="BINDKIN provisional; original affinity paper unverified"
            bindkin.append({"record_id":clean(r["record_id"]),"compound":clean(r["compound"]),"endpoint":clean(r["endpoint"]),"overlap_classification":cls,"evidence":ev,"compound_key":res.get("compound_key",""),"canonical_smiles":res.get("canonical_smiles","")})
    pd.DataFrame(overlap+bindkin).to_csv(BASE/"overlap"/"overlap_report.csv", index=False)
    pd.DataFrame(adapter).to_csv(BASE/"staging"/"v2_train_adapter.csv", index=False)
    pd.DataFrame(censored).to_csv(BASE/"staging"/"censored_candidates.csv", index=False)
    pd.DataFrame(newtasks).to_csv(BASE/"staging"/"new_task_candidates.csv", index=False)
    pd.DataFrame(gi50).to_csv(BASE/"staging"/"gi50_decision_point.csv", index=False)
    pd.DataFrame(bindkin).to_csv(BASE/"staging"/"bindkin_provisional_audit.csv", index=False)
    pd.DataFrame(excluded).to_csv(BASE/"staging"/"excluded_training_candidates.csv", index=False)
    (BASE/"staging"/"HOW_TO_CONSUME.md").write_text("# Optional v2 adapter\n\n`v2_train_adapter.csv` is an optional training-time union layer. It does not modify the frozen 31,298-row dataset, split, model architecture, or evaluation scope. Use only after reviewing overlap and staging audits.\n")
    return {"adapter":len(adapter),"censored":len(censored),"newtasks":len(newtasks),"gi50":len(gi50),"bindkin":len(bindkin),"excluded":len(excluded)}, pd.DataFrame(adapter)

def fingerprints(adapter, resolved):
    config={"verified":True,"algorithm":"RDKit rdFingerprintGenerator.GetMorganGenerator","radius":2,"fpSize":2048,"chirality":"default False (not specified)","type":"bit fingerprint GetFingerprintAsNumPy","preprocessing":"Chem.MolFromSmiles on canonical/isomeric SMILES; no salt stripping/neutralization in verified code","rdkit_version":rdBase.rdkitVersion if RDKIT_AVAILABLE else "unavailable"}
    (BASE/"fingerprints"/"fingerprint_config.json").write_text(json.dumps(config,indent=2,sort_keys=True))
    if not RDKIT_AVAILABLE or adapter.empty:
        pd.DataFrame(columns=["compound_key","status"]).to_csv(BASE/"fingerprints"/"fingerprint_manifest.csv", index=False)
        return {"reused":0,"new":0,"skipped":0}
    row_manifest=pd.read_csv(PREP/"row_manifest.csv")
    existing=set(row_manifest["resolved_compound_id"].astype(str))
    compounds=adapter[["compound_key","canonical_smiles"]].drop_duplicates().sort_values("compound_key")
    fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps=[]; manifest=[]; reused=0; new=0; skipped=0
    for _,r in compounds.iterrows():
        key=clean(r["compound_key"])
        if key in existing:
            manifest.append({"compound_key":key,"status":"reused_existing_row_level_fingerprint","fingerprint_row":""}); reused+=1; continue
        mol=Chem.MolFromSmiles(clean(r["canonical_smiles"]))
        if mol is None:
            manifest.append({"compound_key":key,"status":"skipped_parse_failed","fingerprint_row":""}); skipped+=1; continue
        arr=np.asarray(fpgen.GetFingerprintAsNumPy(mol), dtype=np.int8)
        manifest.append({"compound_key":key,"status":"new_appended","fingerprint_row":len(fps)}); fps.append(arr); new+=1
    if fps: np.savez_compressed(BASE/"fingerprints"/"appended_fingerprints.npz", X=np.vstack(fps).astype(np.int8))
    else: np.savez_compressed(BASE/"fingerprints"/"appended_fingerprints.npz", X=np.zeros((0,2048), dtype=np.int8))
    pd.DataFrame(manifest).to_csv(BASE/"fingerprints"/"fingerprint_manifest.csv", index=False)
    if not adapter.empty: adapter[["record_id","compound_key"]].to_csv(BASE/"fingerprints"/"row_to_compound_manifest.csv", index=False)
    return {"reused":reused,"new":new,"skipped":skipped}

def summary(verification, res_counts, stage_counts, fp_counts):
    def table(df):
        if df is None or df.empty: return "No rows."
        cols=list(df.columns)
        lines=["| "+" | ".join(cols)+" |", "| "+" | ".join(["---"]*len(cols))+" |"]
        for _,r in df.iterrows():
            lines.append("| "+" | ".join(str(r.get(c,"")).replace("|","\\|") for c in cols)+" |")
        return "\n".join(lines)
    ov=pd.read_csv(BASE/"overlap"/"overlap_report.csv") if (BASE/"overlap"/"overlap_report.csv").exists() else pd.DataFrame()
    ov_counts=ov["overlap_classification"].value_counts().to_dict() if len(ov) else {}
    lines=["# EGFR Candidate Integration Summary", "", "## Phase 0 Inventory", "Latest prep: modeling_prep_mtl_20261108_204359; Experiment setup: experiment1_setup; Eval config: eval_config_experiment1.", "Fingerprint config: Morgan bit fingerprint via RDKit rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), GetFingerprintAsNumPy; no salt/neutralization preprocessing found in verified code.", "", "## Input Verification", table(verification), "", "## Overlap Counts", str(ov_counts), "", "## Staging Counts", str(stage_counts), "", "## Fingerprints", str(fp_counts), "", "## Blockers", "Adapter rows require verified_absent + resolved compound + verified genotype + no heldout + existing task. Rows failing any gate are staged, not forced in.", "", "## Decision Points", "GI50 support; new tasks; censored-value use; BINDKIN original affinity-paper verification.", "", "Frozen experiment unchanged; adapter is optional training-time input only."]
    (BASE/"reports"/"SUMMARY.md").write_text("\n".join(lines)+"\n")

def main():
    before=hash_snapshot(); before.to_csv(BASE/"reports"/"hash_snapshot_before.csv", index=False)
    verified, readmes, ver=verify_and_copy_inputs()
    resolved, ledger=resolve_compounds(verified)
    stage_counts, adapter = overlap_and_stage(verified, resolved, ledger)
    fp_counts=fingerprints(adapter, resolved)
    after=hash_snapshot(); after.to_csv(BASE/"reports"/"hash_snapshot_after.csv", index=False)
    summary(ver, {}, stage_counts, fp_counts)
    print("integration complete", json.dumps({"stage_counts":stage_counts,"fp_counts":fp_counts}, sort_keys=True))

if __name__ == "__main__":
    main()
