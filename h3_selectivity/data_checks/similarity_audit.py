from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, add_class, eligible_ic50, ensure_out, load_all, quantile_summary, table, write_report


def tanimoto_bits(a: set[int], b: set[int]) -> float:
    union = len(a | b)
    return 1.0 if union == 0 else len(a & b) / union


def settings_from_existing() -> tuple[int, int, str]:
    script = ROOT / "modeling_prep_mtl_20261108_204359 2/compute_fingerprints.py"
    if script.exists():
        text = script.read_text(errors="replace")
        radius = re.search(r"FP_RADIUS\s*=\s*(\d+)", text)
        nbits = re.search(r"FP_NBITS\s*=\s*(\d+)", text)
        if radius and nbits:
            return int(radius.group(1)), int(nbits.group(1)), str(script)
    return 2, 2048, "default fallback; existing settings not found"


def summarize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, sub in [("overall", scores)] + [(str(k), v) for k, v in scores.groupby("class", dropna=False)]:
        q = quantile_summary(sub["max_tanimoto_to_train"])
        rows.append({
            "group": label,
            "n_compounds": len(sub),
            **q,
            "share_ge_0.7": float((sub["max_tanimoto_to_train"] >= 0.7).mean()) if len(sub) else np.nan,
            "share_ge_0.9": float((sub["max_tanimoto_to_train"] >= 0.9).mean()) if len(sub) else np.nan,
            "share_eq_1.0": float((sub["max_tanimoto_to_train"] == 1.0).mean()) if len(sub) else np.nan,
        })
    return pd.DataFrame(rows)


def max_to_train(target: pd.DataFrame, train_bits: dict[str, set[int]]) -> pd.DataFrame:
    rows = []
    train_values = list(train_bits.values())
    for _, r in target.iterrows():
        bits = r["bits"]
        score = max((tanimoto_bits(bits, b) for b in train_values), default=np.nan)
        rows.append({"resolved_compound_id": r["resolved_compound_id"], "class": r["class"], "max_tanimoto_to_train": score})
    return pd.DataFrame(rows)


def main() -> None:
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        from rdkit.Chem import AllChem
        RDLogger.DisableLog("rdApp.*")
        rdkit_status = "available"
    except Exception as e:
        lines = ["H3 similarity audit", f"SKIPPED: RDKit not importable: {type(e).__name__}: {e}"]
        write_report(ensure_out() / "similarity_audit_report.txt", lines)
        return
    radius, nbits, settings_source = settings_from_existing()
    data, split, cmap, pairs = load_all()
    e = add_class(eligible_ic50(data), cmap).merge(split, on="document_key", how="left", validate="m:1")
    e = e[e["split"].notna()].copy()
    smiles = e.groupby("resolved_compound_id")["smiles_canonical"].agg(lambda s: sorted(set(str(x) for x in s.dropna() if str(x).strip()))).reset_index()
    multi_smiles = int(smiles["smiles_canonical"].map(len).gt(1).sum())
    rows, failures = [], []
    for _, r in smiles.iterrows():
        smi = r["smiles_canonical"][0] if r["smiles_canonical"] else ""
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            failures.append((r["resolved_compound_id"], smi)); continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
        rows.append({"resolved_compound_id": r["resolved_compound_id"], "bits": set(fp.GetOnBits())})
    fps = pd.DataFrame(rows)
    classes = e.groupby("resolved_compound_id")["class"].agg(lambda s: ";".join(sorted(set(str(x) for x in s.fillna("") if str(x).strip())))).reset_index()
    fps = fps.merge(classes, on="resolved_compound_id", how="left")
    split_by_comp = e.groupby("resolved_compound_id")["split"].agg(lambda s: ";".join(sorted(set(s)))).reset_index()
    fps = fps.merge(split_by_comp, on="resolved_compound_id", how="left")
    train_bits = dict(zip(fps[fps["split"].str.contains("train")]["resolved_compound_id"], fps[fps["split"].str.contains("train")]["bits"]))
    val = fps[fps["split"].str.contains("val") & ~fps["split"].str.contains("train")]
    test = fps[fps["split"].str.contains("test") & ~fps["split"].str.contains("train")]
    pair_compounds = set(pairs["resolved_compound_id"])
    test_pairs = test[test["resolved_compound_id"].isin(pair_compounds)]
    val_scores = max_to_train(val, train_bits)
    test_scores = max_to_train(test, train_bits)
    test_pair_scores = max_to_train(test_pairs, train_bits)
    lines = [
        "H3 similarity audit",
        f"rdkit_status={rdkit_status}",
        f"fingerprint_settings radius={radius} nbits={nbits} source={settings_source}",
        f"compounds_fingerprinted={len(fps)} parse_failures={len(failures)} multiple_smiles_compounds={multi_smiles}",
        f"parse_failure_examples={failures[:10]}",
        "",
        "Val compounds max Tanimoto to train:",
    ]
    lines += table(summarize_scores(val_scores), 30)
    lines.append("Test compounds max Tanimoto to train:")
    lines += table(summarize_scores(test_scores), 30)
    lines.append("Test compounds present in delta pairs, max Tanimoto to train:")
    lines += table(summarize_scores(test_pair_scores), 30)
    write_report(ensure_out() / "similarity_audit_report.txt", lines)


if __name__ == "__main__":
    main()
