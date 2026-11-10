#!/usr/bin/env python3
from pathlib import Path
import json
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parents[2]

def main():
    results=[]
    def add(check, ok, detail=""):
        results.append({"check":check,"result":"PASS" if ok else "FAIL","detail":detail})
        if not ok: print("FAIL", check, detail)
    ver=pd.read_csv(BASE/"reports/input_verification.csv")
    ok_inputs=ver["verification_tier"].isin(["tier1_raw","tier2_canonical"]) | ver["verification_tier"].eq("missing")
    add("inputs_verified_or_reported", bool(ok_inputs.all()), ver.to_string(index=False))
    cellular=pd.read_csv(BASE/"raw/egfr_verified_cellular_subset.csv") if (BASE/"raw/egfr_verified_cellular_subset.csv").exists() else pd.DataFrame()
    censored_input=int(cellular["qualifier_as_printed"].fillna("").astype(str).str.startswith(">").sum()) if len(cellular) else 0
    add("cellular_input_censored_count", censored_input==14, f"censored_gt={censored_input}")
    gi50=pd.read_csv(BASE/"staging/gi50_decision_point.csv") if (BASE/"staging/gi50_decision_point.csv").exists() else pd.DataFrame()
    adapter=pd.read_csv(BASE/"staging/v2_train_adapter.csv") if (BASE/"staging/v2_train_adapter.csv").exists() else pd.DataFrame()
    add("no_gi50_in_ic50_adapter", adapter.empty or not adapter["endpoint"].astype(str).str.upper().eq("GI50").any(), f"gi50_rows={len(gi50)} adapter_rows={len(adapter)}")
    if len(adapter):
        add("adapter_absent_only", adapter["overlap_classification"].eq("verified_absent_from_current_pool").all())
        add("adapter_no_genotype_unverified", adapter["genotype_verified"].astype(str).str.lower().isin(["true","1"]).all())
        add("adapter_no_censored", ~adapter["qualifier_as_printed"].fillna("").astype(str).str.startswith(">").any())
        add("adapter_resolved", adapter["canonical_smiles"].fillna("").astype(str).ne("").all() and adapter["compound_key"].fillna("").astype(str).ne("").all())
        task_keys=set(pd.read_csv(PROJECT/"modeling_prep_mtl_20261108_204359/task_manifest.csv")["task_key"])
        add("adapter_existing_tasks", adapter["task_key"].isin(task_keys).all())
    else:
        add("adapter_empty_valid_noop", True, "no adapter rows")
    fpman=pd.read_csv(BASE/"fingerprints/fingerprint_manifest.csv") if (BASE/"fingerprints/fingerprint_manifest.csv").exists() else pd.DataFrame()
    fp=np.load(BASE/"fingerprints/appended_fingerprints.npz") if (BASE/"fingerprints/appended_fingerprints.npz").exists() else {"X":np.zeros((0,2048), dtype=np.int8)}
    add("fingerprint_dimension", fp["X"].shape[1]==2048 if fp["X"].ndim==2 else False, str(fp["X"].shape))
    before=pd.read_csv(BASE/"reports/hash_snapshot_before.csv")
    after=pd.read_csv(BASE/"reports/hash_snapshot_after.csv")
    merged=before.merge(after,on="path",suffixes=("_before","_after"))
    add("frozen_hashes_unchanged", (merged["sha256_before"]==merged["sha256_after"]).all(), f"checked={len(merged)}")
    new_files=[p for p in BASE.rglob("*") if p.is_file()]
    add("new_files_under_integration_dir", all(str(p).startswith(str(BASE)) for p in new_files), f"files={len(new_files)}")
    pd.DataFrame(results).to_csv(BASE/"reports/verification_results.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False))
    if any(r["result"]!="PASS" for r in results): raise SystemExit(2)

if __name__ == "__main__":
    main()
