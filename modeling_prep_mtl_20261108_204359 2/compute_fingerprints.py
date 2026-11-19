"""
Computes Morgan fingerprints for the "eligible" rows of
measurements_genotype_named.csv, and writes a single flat file that
the next modeling step can load directly (no more RDKit needed after
this runs).

Run this yourself in a terminal where RDKit is installed (your
(base) conda environment):

    python3 compute_fingerprints.py

It expects measurements_genotype_named.csv to be in the same folder
as this script. It writes mgn_eligible_fingerprints.npz next to it.

What "eligible" means: primary_status == "eligible" in the source
file (exact IC50/EC50/KD/KI measurements that passed the pipeline's
quality gates). That is the ~10,906-row modeling-ready subset.
"""

import csv
import sys
from pathlib import Path

import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    print(
        "RDKit is not importable from this Python. Make sure you are "
        "running this with the same Python/conda environment where "
        "`pip install rdkit` reported it as already satisfied.",
        file=sys.stderr,
    )
    sys.exit(1)

HERE = Path(__file__).resolve().parent
INPUT_CSV = HERE / "measurements_genotype_named.csv"
OUTPUT_NPZ = HERE / "mgn_eligible_fingerprints.npz"

FP_RADIUS = 2
FP_NBITS = 2048

# Columns carried through as metadata alongside each fingerprint row.
META_COLUMNS = [
    "measurement_key",
    "document_key",
    "compound_chembl_id",
    "inchikey",
    "smiles_canonical",
    "endpoint",
    "assay_format",
    "genotype_label",
    "genotype_status",
    "task_key",
    "value_nM",
    "pActivity",
]


def smiles_to_fingerprint(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=FP_NBITS)
    arr = np.zeros((FP_NBITS,), dtype=np.float32)
    for bit in fp.GetOnBits():
        arr[bit] = 1.0
    return arr


def main() -> None:
    if not INPUT_CSV.exists():
        print(f"Could not find {INPUT_CSV}", file=sys.stderr)
        sys.exit(1)

    fingerprints = []
    meta_rows = {col: [] for col in META_COLUMNS}

    n_total = 0
    n_eligible = 0
    n_failed_smiles = 0
    failed_smiles_examples = []

    with open(INPUT_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_total += 1
            if row.get("primary_status") != "eligible":
                continue
            n_eligible += 1

            smiles = row.get("smiles_canonical", "")
            fp = smiles_to_fingerprint(smiles) if smiles else None
            if fp is None:
                n_failed_smiles += 1
                if len(failed_smiles_examples) < 5:
                    failed_smiles_examples.append(smiles)
                continue

            fingerprints.append(fp)
            for col in META_COLUMNS:
                meta_rows[col].append(row.get(col, ""))

    if not fingerprints:
        print("No fingerprints were computed. Nothing to write.", file=sys.stderr)
        sys.exit(1)

    X = np.stack(fingerprints, axis=0)  # (n_rows, 2048)

    # value_nM / pActivity are numeric; everything else stays as strings.
    def to_float_array(values):
        out = np.full((len(values),), np.nan, dtype=np.float64)
        for i, v in enumerate(values):
            try:
                out[i] = float(v)
            except (TypeError, ValueError):
                pass
        return out

    save_kwargs = {"X": X}
    for col in META_COLUMNS:
        if col in ("value_nM", "pActivity"):
            save_kwargs[col] = to_float_array(meta_rows[col])
        else:
            save_kwargs[col] = np.array(meta_rows[col], dtype=object)

    np.savez_compressed(OUTPUT_NPZ, **save_kwargs)

    print(f"Read {n_total} total rows from {INPUT_CSV.name}")
    print(f"Found {n_eligible} eligible rows")
    print(f"Computed fingerprints for {X.shape[0]} rows (fingerprint dim={X.shape[1]})")
    if n_failed_smiles:
        print(
            f"Skipped {n_failed_smiles} rows whose SMILES RDKit could not parse."
        )
        if failed_smiles_examples:
            print("Examples of unparseable SMILES:")
            for s in failed_smiles_examples:
                print(f"  {s!r}")
    print(f"Wrote {OUTPUT_NPZ.name}")
    print(
        "This file has everything the next step needs: X (fingerprints), "
        "pActivity (the target), genotype_label, task_key, and "
        "document_key (for a document-grouped train/val/test split)."
    )


if __name__ == "__main__":
    main()
