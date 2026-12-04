from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MEAS = ROOT / "modeling_prep_mtl_20261108_204359/measurements_genotype_named.csv"
CLASS = ROOT / "egfr_clean/genotype_to_class.csv"
OUT = ROOT / "egfr_clean/modeling_table.csv"

df = pd.read_csv(MEAS, low_memory=False)

print("raw_rows", len(df))
df = df[df["endpoint"].eq("IC50")]
print("ic50_rows", len(df))

df = df[df["relation"].eq("=")]
print("equal_rows", len(df))
df["value_nM"] = pd.to_numeric(df["value_nM"], errors="coerce")
df = df[df["value_nM"].gt(0)]


print("positive_value_rows", len(df))
df = df[~df["genotype_label"].eq("AMBIGUOUS_PANEL")]
print("after_drop_ambiguous_panel", len(df))
df["pIC50"] = 9 - np.log10(df["value_nM"])

group_cols = ["resolved_compound_id", "genotype_label", "document_key"]
table = df.groupby(group_cols, as_index=False).agg(
    value_nM=("value_nM", "median"), pIC50=("pIC50", "median")
)

smiles = df.groupby(group_cols, as_index=False)["smiles_canonical"].first()
table = table.merge(smiles, on=group_cols, validate="1:1")
class_map = pd.read_csv(CLASS)
table = table.merge(class_map, on="genotype_label", how="left", validate="m:1")


print("post_median_rows", len(table))
print("unique_compounds", table["resolved_compound_id"].nunique())
print("unique_genotypes", table["genotype_label"].nunique())
print("unique_documents", table["document_key"].nunique())

print("missing_class_rows", table["class"].isna().sum())
table.to_csv(OUT, index=False)
print("wrote", OUT)