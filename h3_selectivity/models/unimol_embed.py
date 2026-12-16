"""Builds the cache of frozen Uni-Mol molecule embeddings (needs unimol_tools)."""
import argparse
import importlib.metadata
import json
import sys

import numpy as np

from . import config as cfg, data_h1, features


OUT = cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls.npz"


def molecule_table(include_val=True):
    h1 = data_h1.load()
    rows = h1.rows[h1.rows["split"].isin(["train", "val"] if include_val else ["train"])]
    compounds = h1.compounds[h1.compounds["resolved_compound_id"].isin(rows["resolved_compound_id"])]
    return compounds.sort_values(["ik14", "smiles"]).drop_duplicates("ik14").reset_index(drop=True)


def standardized_smiles(compounds):
    smiles = []
    failed = []
    for ik14, smi in zip(compounds["ik14"], compounds["smiles"]):
        try:
            mol = features.standardize(smi)
            out = features.Chem.MolToSmiles(mol, canonical=True)
            smiles.append(out)
        except Exception as exc:
            failed.append({"ik14": ik14, "smiles": smi, "error": repr(exc)})
            smiles.append("")
    return smiles, failed


def embed_smiles(smiles, batch_size=256):
    try:
        from unimol_tools import UniMolRepr
    except Exception as exc:
        raise RuntimeError("unimol_tools is required to build Uni-Mol embeddings") from exc
    model = UniMolRepr(data_type="molecule", remove_hs=False, use_cuda=False)
    chunks = []
    for start in range(0, len(smiles), batch_size):
        batch = smiles[start:start + batch_size]
        result = model.get_repr(batch)
        cls_repr = result["cls_repr"] if isinstance(result, dict) else result
        arr = np.asarray(cls_repr, dtype=np.float32)
        assert arr.ndim == 2 and arr.shape[0] == len(batch), (arr.shape, len(batch))
        chunks.append(arr)
    emb = np.concatenate(chunks, axis=0)
    return emb, model


def build_cache(force=False, batch_size=256):
    if OUT.exists() and not force:
        print(f"exists: {OUT}")
        return OUT
    compounds = molecule_table()
    smiles, failed = standardized_smiles(compounds)
    if failed:
        raise AssertionError(f"Uni-Mol standardization failures: {failed[:10]}")
    emb, model = embed_smiles(smiles, batch_size=batch_size)
    repeat, _ = embed_smiles(smiles[:5], batch_size=5)
    repeat_ok = bool(np.allclose(emb[:5], repeat))
    assert emb.shape[0] == len(compounds), (emb.shape, len(compounds))
    assert np.isfinite(emb).all(), "non-finite Uni-Mol embedding"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    version = importlib.metadata.version("unimol_tools")
    meta = {
        "unimol_tools_version": version,
        "model_class": type(model).__name__,
        "embedding_size": int(emb.shape[1]),
        "use_cuda": False,
        "remove_hs": False,
        "repeat_first5_allclose": repeat_ok,
    }
    np.savez(OUT, ik14=compounds["ik14"].astype(str).to_numpy(), emb=emb, smiles=np.asarray(smiles, dtype=str),
             unimol_tools_version=np.asarray([version], dtype=str), model_name=np.asarray([type(model).__name__], dtype=str),
             embedding_size=np.asarray([emb.shape[1]]), use_cuda=np.asarray([False]),
             repeat_first5_allclose=np.asarray([repeat_ok]), meta_json=np.asarray([json.dumps(meta)], dtype=str))
    print(f"saved: {OUT}")
    print(meta)
    return OUT


def main():
    print(f"sys.executable: {sys.executable}")
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()
    build_cache(force=args.force, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
