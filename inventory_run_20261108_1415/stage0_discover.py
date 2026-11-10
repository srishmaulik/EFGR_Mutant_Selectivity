#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd


POOL_COLUMNS = {
    "activity_id", "molecule_chembl_id", "canonical_smiles", "standard_type",
    "standard_relation", "standard_value", "standard_units", "pchembl_value",
    "genotype", "genotype_source", "ctx", "assay_chembl_id", "assay_type",
    "bao_label", "assay_description", "document_chembl_id", "paper_split_status",
    "mol_in_vt", "potential_duplicate", "data_validity_comment", "tier",
}


def relpath(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def safe_read_csv(path: Path, nrows=None, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, nrows=nrows, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, nrows=nrows, encoding="latin1", **kwargs)


def safe_read_for_discovery(path: Path, root: Path) -> pd.DataFrame:
    header = safe_read_csv(path, nrows=0)
    rel = relpath(path, root)
    if rel == "modeling_prep_v3/modeling_pairs_primary.csv" or any("delta" in c.lower() or c.lower() == "target" for c in header.columns):
        safe_cols = [c for c in header.columns if "delta" not in c.lower() and "target" not in c.lower()]
        return safe_read_csv(path, usecols=safe_cols)
    return safe_read_csv(path)


def norm_series_values(series: pd.Series) -> set[str]:
    return {str(x).strip() for x in series.dropna().unique() if str(x).strip()}


def classify_csv(path: Path, root: Path, df: pd.DataFrame) -> tuple[str, str]:
    cols = set(df.columns)
    rel = relpath(path, root)
    if rel == "modeling_prep_v3/modeling_pairs_primary.csv":
        return "ORIGINAL_PAIRS", "required original pair file"
    if POOL_COLUMNS.issubset(cols):
        stypes = {x.upper() for x in norm_series_values(df["standard_type"])}
        rels = norm_series_values(df["standard_relation"])
        ctxs = {x.lower() for x in norm_series_values(df["ctx"])}
        genotypes = norm_series_values(df["genotype"])
        all_unlabeled = bool(genotypes) and all(g.upper() == "UNLABELED" for g in genotypes)
        has_labeled = any(g.upper() != "UNLABELED" for g in genotypes)
        exact = bool(rels) and rels == {"="}
        censored = any(r in {"<", ">", "<=", ">="} for r in rels)
        biochemical = any("biochem" in c for c in ctxs)
        cellular = any("cell" in c for c in ctxs)
        if stypes == {"IC50"} and exact and biochemical and has_labeled and not all_unlabeled:
            return "POOL_A", "IC50 exact biochemical labeled genotype"
        if stypes == {"IC50"} and exact and cellular and has_labeled and not all_unlabeled:
            return "POOL_B", "IC50 exact cellular labeled genotype"
        if stypes == {"IC50"} and censored and biochemical and has_labeled and not all_unlabeled:
            return "POOL_C", "IC50 censored biochemical labeled genotype"
        if stypes == {"KI"} and exact:
            return "POOL_D", "Ki exact labeled genotype"
        if stypes == {"KD"} and exact:
            return "POOL_E", "Kd exact labeled genotype"
        if stypes == {"IC50"} and exact and biochemical and all_unlabeled:
            return "POOL_F", "IC50 exact biochemical genotype unlabeled"
        return "POOL_SCHEMA_UNRESOLVED", "pool schema present but values do not uniquely match A-F"
    low_cols = {c.lower() for c in cols}
    if {"split", "canonical_smiles"}.issubset(low_cols):
        return "PAIR_TABLE_OTHER", "pair-like table, not required original"
    if any("reason" in c.lower() for c in cols) and any("pair" in c.lower() or "combo" in c.lower() for c in cols):
        return "CROSS_CHECK_PAIRS", "excluded/skipped pair cross-check table"
    if "instinct_expansion" in path.parts and (
        "activity_id" in low_cols
        or {"ref_activity_id", "mut_activity_id"} & low_cols
        or ({"identity_value_status", "evidence_detail"}.issubset(low_cols))
        or ({"row_level_status", "evidence_excerpt"}.issubset(low_cols))
    ):
        return "TIERB_AUDIT", "tierB audit evidence table"
    return "CSV_OTHER", "not a catalogue source"


def script_notes(path: Path) -> str:
    if not path.exists():
        return f"MISSING: {path.name}\n"
    text = path.read_text(errors="replace")
    lines = [f"## {path.name}", "", "Read only. It was not executed or imported.", ""]
    if path.name == "fingerprint.py":
        lines.append("Actual observed convention: reads `modeling_prep_v3/modeling_pairs_primary.csv`; uses train and val rows only; builds Morgan fingerprints with `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)`; stores arrays as `np.int8`; writes `fingerprint_matrix.npy` and `fingerprint_matrix_val.npy` in the current working directory.")
    elif path.name == "one_hot_encoder.py":
        lines.append("Actual observed convention: reads `modeling_prep_v3/modeling_pairs_primary.csv`; fits `OneHotEncoder(sparse_output=False, handle_unknown=\"ignore\")` on train genotypes only; transforms val genotypes, so unseen genotypes become all-zero rows; combines fingerprints with one-hot genotypes; writes `train_genotype_onehot.npy`, `val_genotype_onehot.npy`, `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy` in the current working directory.")
    elif path.name == "baseline.py":
        lines.append("Actual observed convention: reads `modeling_prep_v3/modeling_pairs_primary.csv`; computes train-mean `delta_pchembl`; scores validation MAE/RMSE only; writes `baseline_results.txt` in the current working directory.")
    lines.extend(["", "Key write statements found:"])
    for i, line in enumerate(text.splitlines(), start=1):
        if re.search(r"\b(np\.save|open\(|to_csv\(|to_parquet\(|write\()", line):
            lines.append(f"- line {i}: `{line.strip()}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    root = Path(args.project_root).resolve()
    run = Path(args.run_dir).resolve()
    audit = run / "audit"
    report = run / "report"
    audit.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)

    env_note = "existing .venv used read-only; rdkit, numpy, and pandas import successfully; no packages installed"
    csv_paths = []
    for base in root.iterdir():
        if base == run or base.name.startswith("inventory_run_") or base.name == ".git":
            continue
        if base.is_dir():
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [d for d in dirnames if not d.startswith("inventory_run_") and d != ".git"]
                for fn in filenames:
                    if fn.lower().endswith(".csv"):
                        csv_paths.append(Path(dirpath) / fn)
        elif base.is_file() and base.suffix.lower() == ".csv":
            csv_paths.append(base)

    rows = []
    original_path = root / "modeling_prep_v3" / "modeling_pairs_primary.csv"
    original_ok = False
    original_counts = {}
    for path in sorted(csv_paths):
        try:
            df = safe_read_for_discovery(path, root)
            classification, reason = classify_csv(path, root, df)
            nrows = len(df)
            cols = ";".join(df.columns)
            if classification == "ORIGINAL_PAIRS":
                if "split" not in df.columns:
                    raise RuntimeError("original pair file has no split column")
                original_counts = {str(k): int(v) for k, v in df["split"].value_counts(dropna=False).to_dict().items()}
                original_ok = nrows == 1317 and original_counts.get("train") == 1176 and original_counts.get("val") == 71 and original_counts.get("test") == 70
            rows.append({
                "path": relpath(path, root),
                "classification": classification,
                "classification_reason": reason,
                "rows": nrows,
                "columns": cols,
            })
        except Exception as exc:
            rows.append({
                "path": relpath(path, root),
                "classification": "CSV_READ_ERROR",
                "classification_reason": repr(exc),
                "rows": "",
                "columns": "",
            })

    inv = pd.DataFrame(rows)
    inv.to_csv(audit / "file_inventory.csv", index=False)

    pool_counts = {cls: int((inv["classification"] == cls).sum()) for cls in ["POOL_A", "POOL_B", "POOL_C", "POOL_D", "POOL_E", "POOL_F"]}
    pool_paths = {cls: inv.loc[inv["classification"] == cls, "path"].tolist() for cls in pool_counts}
    unresolved = inv[inv["classification"].isin(["POOL_SCHEMA_UNRESOLVED", "CSV_READ_ERROR"])]

    zip_paths = []
    for path in root.rglob("*.zip"):
        if run not in path.parents and ".git" not in path.parts:
            zip_paths.append(relpath(path, root))

    summary = {
        "project_root": str(root),
        "run_dir": str(run),
        "environment": env_note,
        "data_folder_candidates": [p.name for p in root.iterdir() if p.is_dir() and p.name.lower() == "data"],
        "original_pairs_path": relpath(original_path, root),
        "original_pairs_ok": original_ok,
        "original_split_counts": original_counts,
        "pool_counts": pool_counts,
        "pool_paths": pool_paths,
        "unresolved_pool_like_files": unresolved["path"].tolist(),
        "tierb_audit_paths": inv.loc[inv["classification"] == "TIERB_AUDIT", "path"].tolist(),
        "pubchem_zip_paths": zip_paths,
        "cross_check_pair_paths": inv.loc[inv["classification"] == "CROSS_CHECK_PAIRS", "path"].tolist(),
    }
    (audit / "phase0_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))

    notes = ["# Existing Pipeline Notes", "", env_note, "", "The existing scripts were read as text only. They were never executed, imported, modified, moved, or deleted.", ""]
    for name in ["fingerprint.py", "one_hot_encoder.py", "baseline.py"]:
        notes.append(script_notes(root / name))
    (report / "existing_pipeline_notes.md").write_text("\n".join(notes))

    print("Phase 0 file classification")
    print(inv.groupby("classification", dropna=False)["rows"].agg(["count", "sum"]).reset_index().to_string(index=False))
    print("Original split counts:", original_counts)
    print("Pool path counts:", pool_counts)
    if not original_ok:
        print("STOP: original pair file is missing or split counts disagree with 1176/71/70", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
