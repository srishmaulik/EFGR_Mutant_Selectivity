from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "modeling_prep_mtl_20261108_204359 2/measurements_genotype_named.csv"
SPLIT_PATH = ROOT / "h1_real_data/split_assignments.csv"
MAP_PATH = ROOT / "egfr_clean/genotype_to_class.csv"
PAIRS_PATH = ROOT / "h3_selectivity/outputs/delta_pic50_pairs.csv"
OUT_DIR = ROOT / "h3_selectivity/data_checks/outputs"

FLAGS = ["quarantine_hit", "holdout_doc_overlap", "holdout_compound_overlap"]
EXPECTED = {
    "eligible_ic50_rows": 9883,
    "eligible_ic50_docs": 326,
    "eligible_ic50_compounds": 4618,
    "split_docs": 349,
    "pairs": 2365,
    "pair_docs": 122,
}


def ensure_out() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def truthy(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.fillna(False).astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def no_flags(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col in FLAGS:
        if col in df:
            mask &= ~truthy(df[col])
    return mask


def load_all():
    data = pd.read_csv(DATA_PATH, low_memory=False)
    split = pd.read_csv(SPLIT_PATH)
    cmap = pd.read_csv(MAP_PATH, keep_default_na=False)
    pairs = pd.read_csv(PAIRS_PATH, keep_default_na=False)
    return data, split, cmap, pairs


def eligible_ic50(data: pd.DataFrame) -> pd.DataFrame:
    out = data[
        data["endpoint"].eq("IC50")
        & data["primary_status"].eq("eligible")
        & data["genotype_label"].ne("AMBIGUOUS_PANEL")
    ].copy()
    out["pIC50"] = pd.to_numeric(out["pActivity"], errors="coerce")
    return out


def add_class(df: pd.DataFrame, cmap: pd.DataFrame) -> pd.DataFrame:
    return df.merge(cmap[["genotype_label", "class"]], on="genotype_label", how="left", validate="m:1")


def expected_lines(e: pd.DataFrame, split: pd.DataFrame, pairs: pd.DataFrame) -> list[str]:
    vals = {
        "eligible_ic50_rows": len(e),
        "eligible_ic50_docs": e["document_key"].nunique(),
        "eligible_ic50_compounds": e["resolved_compound_id"].nunique(),
        "split_docs": split["document_key"].nunique(),
        "pairs": len(pairs),
        "pair_docs": pairs["document_key"].nunique(),
    }
    lines = ["Expected-number checks (mismatches are reported, not fixed):"]
    for k, exp in EXPECTED.items():
        got = vals[k]
        lines.append(f"  {k}: got={got} expected={exp} status={'OK' if got == exp else 'MISMATCH'}")
    flag_counts = {c: int(truthy(e[c]).sum()) for c in FLAGS if c in e}
    lines.append(f"  exclusion_flags_true_in_ELIGIBLE_IC50={flag_counts}")
    return lines


def write_report(path: Path, lines: list[str]) -> None:
    text = "\n".join(lines[:150]) + "\n"
    path.write_text(text)
    print(text, end="")


def table(df: pd.DataFrame, max_rows: int = 20) -> list[str]:
    if df.empty:
        return ["none"]
    shown = df.head(max_rows)
    lines = shown.to_string(index=False).splitlines()
    if len(df) > max_rows:
        lines.append(f"... {len(df) - max_rows} more rows")
    return lines


def key_list(value: str) -> list[str]:
    if pd.isna(value) or str(value).strip() == "":
        return []
    return [x.strip() for x in str(value).split("|") if x.strip()]


def metrics(actual: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    err = actual - pred
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err * err)))


def quantile_summary(values: pd.Series) -> dict[str, float]:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return {k: np.nan for k in ["min", "q1", "median", "q3", "max"]}
    return {
        "min": float(v.min()),
        "q1": float(v.quantile(0.25)),
        "median": float(v.median()),
        "q3": float(v.quantile(0.75)),
        "max": float(v.max()),
    }


def evenly_spaced_indices(n: int, k: int) -> list[int]:
    if n <= k:
        return list(range(n))
    return sorted(set(round(i * (n - 1) / (k - 1)) for i in range(k)))
