"""
Compute Uni-Mol molecular embeddings for every molecule in H1's eligible set,
as a drop-in replacement for the Morgan-fingerprint features in
mgn_eligible_fingerprints.npz.

WHY THIS FILE IS SEPARATE / RUN LOCALLY:
This needs `unimol_tools` (which needs torch + rdkit + a downloaded pretrained
checkpoint). The cloud sandbox this project has mostly been developed in has
no torch, no rdkit, and no internet access to pip-install anything or fetch
checkpoints -- so this script can't run there. Run it here, on your own
machine, wherever Srish's torch-based H3 code already runs.

SETUP (one time):
    pip install unimol_tools rdkit huggingface_hub

    (unimol_tools will download a pretrained checkpoint from HuggingFace the
    first time you run it -- that needs network access once, then it's
    cached locally.)

USAGE:
    cd h1_real_data
    python featurize_unimol.py

OUTPUT:
    h1_real_data/unimol_embeddings.npz -- same row order / row count / row
    identity (measurement_key) as mgn_eligible_fingerprints.npz, so it's a
    drop-in replacement: 'X' here is the Uni-Mol embedding instead of the
    2048-bit Morgan fingerprint. All the other metadata columns
    (measurement_key, document_key, genotype_label, etc.) are copied over
    unchanged so downstream code that reads those doesn't need to change.

WHAT IT DOES:
    1. Loads mgn_eligible_fingerprints.npz (already in this folder).
    2. Finds the unique molecules (by inchikey) -- there are ~4,875 unique
       molecules behind the 10,906 rows, so we only run Uni-Mol once per
       unique molecule, not once per row, then broadcast back.
    3. Runs Uni-Mol's pretrained encoder on each unique molecule's SMILES to
       get a fixed-length embedding (the 'cls_repr' pooled representation).
    4. Maps those embeddings back onto all 10,906 rows in the original order
       and saves the result.

If a SMILES fails to parse/embed (should be rare -- these already parsed
fine for the Morgan fingerprints), that molecule's embedding is left as all
zeros and its inchikey is printed at the end so you know which ones to
check.
"""
import numpy as np

SRC = "mgn_eligible_fingerprints.npz"
OUT = "unimol_embeddings.npz"


def main():
    d = np.load(SRC, allow_pickle=True)
    inchikeys = d["inchikey"]
    smiles = d["smiles_canonical"]

    # unique molecules, in first-seen order
    seen = {}
    uniq_inchikeys = []
    uniq_smiles = []
    for ik, smi in zip(inchikeys, smiles):
        if ik not in seen:
            seen[ik] = len(uniq_inchikeys)
            uniq_inchikeys.append(ik)
            uniq_smiles.append(smi)
    print(f"{len(uniq_smiles)} unique molecules out of {len(smiles)} rows")

    from unimol_tools import UniMolRepr

    clf = UniMolRepr(data_type="molecule", remove_hs=False)
    result = clf.get_repr(uniq_smiles, return_atomic_reprs=False)
    # unimol_tools 0.1.6's get_repr(..., return_atomic_reprs=False) returns a
    # plain list of per-molecule CLS vectors directly, not a dict with a
    # 'cls_repr' key (that dict shape only comes back when
    # return_atomic_reprs=True, which also includes per-atom reprs we don't
    # need here).
    uniq_embeds = np.asarray(result, dtype=np.float64)
    print("embedding shape per molecule:", uniq_embeds.shape[1:])

    failed = [uniq_inchikeys[i] for i in range(len(uniq_embeds))
              if not np.any(uniq_embeds[i])]

    # broadcast back to full row order
    d_embed = uniq_embeds.shape[1]
    X = np.zeros((len(inchikeys), d_embed), dtype=np.float64)
    for row_i, ik in enumerate(inchikeys):
        X[row_i] = uniq_embeds[seen[ik]]

    save_kwargs = {k: d[k] for k in d.files if k != "X"}
    save_kwargs["X"] = X
    np.savez(OUT, **save_kwargs)
    print(f"saved {OUT}: X shape {X.shape}")
    if failed:
        print(f"WARNING: {len(failed)} molecules failed to embed (left as zeros):")
        for ik in failed:
            print(" ", ik)


if __name__ == "__main__":
    main()
