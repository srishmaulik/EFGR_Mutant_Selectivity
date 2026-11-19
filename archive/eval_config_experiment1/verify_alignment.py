#!/usr/bin/env python3
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
PREP = PROJECT / "modeling_prep_mtl_20261108_204359"
EXP = PROJECT / "experiment1_setup"
OUT = Path(__file__).resolve().parent
AMBIG = "MUTANT|AMBIGUOUS_PANEL|IC50|biochemical"


def clean(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def write_table(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def passfail(name, ok, detail):
    return {"check": name, "result": "PASS" if ok else "FAIL", "detail": detail}


def main():
    rows = []
    arr = np.load(PREP / "mtl_training_matrices.npz", allow_pickle=True)
    X, Y, M = arr["X"], arr["Y"], arr["M"]
    task_keys = [str(x) for x in arr["task_keys"]]
    row_manifest = pd.read_csv(PREP / "row_manifest.csv")
    split = pd.read_csv(EXP / "splits" / "split_assignments.csv")
    retained = pd.read_csv(EXP / "reports" / "audit_retained_rows.csv")
    retained_tasks = pd.read_csv(EXP / "reports" / "retained_task_manifest.csv")
    amb_idx = task_keys.index(AMBIG) if AMBIG in task_keys else None
    keep_rows = M[:, amb_idx] == 0
    keep_cols = np.ones(len(task_keys), dtype=bool); keep_cols[amb_idx] = False
    retained_positions = np.flatnonzero(keep_rows)
    original_to_retained = {int(orig): int(pos) for pos, orig in enumerate(retained_positions)}
    retained_to_original = {v: k for k, v in original_to_retained.items()}
    rows.append(passfail("original_array_shape", X.shape == (31801, 2048) and Y.shape == (31801, 136) and M.shape == (31801, 136), f"X={X.shape}; Y={Y.shape}; M={M.shape}"))
    rows.append(passfail("retained_shape_after_drop", X[keep_rows].shape == (31298, 2048) and Y[keep_rows][:, keep_cols].shape == (31298, 135), f"retained_X={X[keep_rows].shape}; retained_Y={Y[keep_rows][:, keep_cols].shape}; dropped_rows={(~keep_rows).sum()}"))
    dropped_manifest = row_manifest.loc[~keep_rows, "task_key"].value_counts().to_dict()
    rows.append(passfail("ambiguous_drop_exact", dropped_manifest == {AMBIG: 503}, f"dropped={dropped_manifest}"))
    rows.append(passfail("bijection_roundtrip", len(original_to_retained) == len(retained_to_original) == len(retained) and all(retained_to_original[original_to_retained[o]] == o for o in list(original_to_retained)[:100]), f"mapping_size={len(original_to_retained)} retained_rows={len(retained)}"))
    # split assignments use original array indices; trace first 5 deterministic real rows.
    traces = []
    merged = split.merge(row_manifest[["array_row_index", "measurement_key", "task_key", "pActivity"]], on=["array_row_index", "task_key"], how="left")
    for _, r in merged.head(5).iterrows():
        orig = int(r["array_row_index"])
        traces.append({"original_array_row_index": orig, "retained_position": original_to_retained.get(orig), "split": r["split"], "task_key": r["task_key"], "measurement_key": r["measurement_key"]})
    rows.append(passfail("split_bijection_trace", all(t["retained_position"] is not None for t in traces), json.dumps(traces)))
    # Mask label agreement.
    y_ret = Y[keep_rows][:, keep_cols]
    m_ret = M[keep_rows][:, keep_cols]
    obs = m_ret.astype(bool)
    rows.append(passfail("mask_observed_no_nan", not np.isnan(y_ret[obs]).any() and np.all(m_ret.sum(axis=1) == 1), f"observed={int(obs.sum())}; rows={m_ret.shape[0]}"))
    # Task order.
    derived_task_order = [task_keys[i] for i, keep in enumerate(keep_cols) if keep]
    manifest_order = retained_tasks.sort_values("new_task_idx")["task_key"].tolist()
    rows.append(passfail("task_order_matches_manifest", derived_task_order == manifest_order, f"derived={len(derived_task_order)} manifest={len(manifest_order)} schema={list(retained_tasks.columns)}"))
    # Loss code inspection.
    model_code = (EXP / "code" / "model_mtl_mlp.py").read_text()
    has_where = "torch.where" in model_code
    bad_ym = re.search(r"Y\s*\*\s*M|M\s*\*\s*Y", model_code) is not None
    per_task = "per_task_normalized" in model_code and "task_losses.mean" in model_code
    compound_weighting_doc = "compound weights" in model_code.lower()
    rows.append(passfail("masked_loss_nan_safe", has_where and not bad_ym and per_task, f"torch.where={has_where}; Y_times_M_pattern={bad_ym}; per_task_normalized={per_task}; compound_weighting_comment={compound_weighting_doc}"))
    write_table(OUT / "alignment_checks.csv", rows)
    write_table(OUT / "row_trace_examples.csv", traces)
    np.savez_compressed(OUT / "index_map.npz", original_array_row_index=retained_positions, retained_position=np.arange(len(retained_positions)))
    print(pd.DataFrame(rows).to_string(index=False))
    if any(r["result"] != "PASS" for r in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
