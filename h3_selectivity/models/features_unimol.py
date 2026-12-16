"""Loads cached frozen Uni-Mol molecule embeddings and prepares them as model features."""
import json

import numpy as np

from . import config as cfg


def load_npz(path=None):
    path = path or (cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls.npz")
    data = np.load(path, allow_pickle=False)
    return {"ik14": data["ik14"].astype(str), "emb": data["emb"].astype(np.float32),
            "smiles": data["smiles"].astype(str), "path": path}


def align_embeddings(feats, path=None):
    cache = load_npz(path)
    idx = {k: i for i, k in enumerate(cache["ik14"])}
    missing = [k for k in feats.ids if k not in idx]
    assert not missing, f"Uni-Mol cache missing ik14: {missing[:10]}"
    rows = [idx[k] for k in feats.ids]
    emb = cache["emb"][rows]
    assert emb.shape[0] == len(feats.ids)
    assert np.isfinite(emb).all(), "non-finite aligned Uni-Mol embedding"
    return emb.astype(np.float32)


def fit_scaler(feats, emb, train_ik14):
    rows = [feats.index[k] for k in sorted(set(train_ik14))]
    x = emb[rows]
    std = x.std(axis=0)
    return {"mean": x.mean(axis=0), "std": np.where(std > 0, std, 1.0),
            "clip": cfg.CLIP_Z, "n_train_compounds": len(rows)}


def apply_scaler(emb, scaler):
    z = (emb - scaler["mean"]) / scaler["std"]
    return np.clip(z, -scaler["clip"], scaler["clip"]).astype(np.float32)


def save_scaler(scaler, path):
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in scaler.items()}
    path.write_text(json.dumps(out, indent=2))


def load_scaler(path):
    raw = json.loads(path.read_text())
    raw["mean"] = np.asarray(raw["mean"], dtype=np.float32)
    raw["std"] = np.asarray(raw["std"], dtype=np.float32)
    return raw
