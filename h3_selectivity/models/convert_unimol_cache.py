"""Converts the original Uni-Mol cache to the safe format that loads without pickle."""
import hashlib

import numpy as np

from . import config as cfg


OLD = cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls.npz"
NEW = cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls_safe.npz"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    old = np.load(OLD, allow_pickle=True)
    ik14 = old["ik14"].astype(str)
    smiles = old["smiles"].astype(str)
    emb = old["emb"].astype(np.float32, copy=False)
    np.savez(
        NEW,
        ik14=ik14,
        emb=emb,
        smiles=smiles,
        unimol_tools_version=old["unimol_tools_version"].astype(str),
        model_name=old["model_name"].astype(str),
        embedding_size=np.asarray(old["embedding_size"], dtype=np.int64),
        use_cuda=np.asarray(old["use_cuda"], dtype=bool),
        repeat_first5_allclose=np.asarray(old["repeat_first5_allclose"], dtype=bool),
        meta_json=old["meta_json"].astype(str),
    )

    safe = np.load(NEW, allow_pickle=False)
    assert np.array_equal(emb, old["emb"]), "embedding values changed"
    assert list(ik14) == [str(x) for x in old["ik14"]], "ik14 strings changed"
    assert emb.shape == (4016, 512), emb.shape
    assert np.isfinite(emb).all(), "non-finite embedding"
    print("old_sha256:", sha256_file(OLD))
    print("new_sha256:", sha256_file(NEW))
    print("emb_bytes_sha256:", hashlib.sha256(safe["emb"].tobytes()).hexdigest())
    print("shape:", safe["emb"].shape)
    print("nan_count:", int(np.isnan(safe["emb"]).sum()))
    print("inf_count:", int(np.isinf(safe["emb"]).sum()))
    for key in safe.files:
        print(f"{key}: {safe[key].dtype}")
    print("saved:", NEW)


if __name__ == "__main__":
    main()
