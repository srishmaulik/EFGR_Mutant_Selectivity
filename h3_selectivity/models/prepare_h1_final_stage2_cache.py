"""Stage 2: checks the Uni-Mol cache and extends it to the final test molecules without using test labels."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg, features


SAFE_CACHE = cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls_safe.npz"
H1_TEST_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_test_final_capped_15pct.csv"
H3_TEST_CSV = cfg.OUT_DIR / "h1_embeddings" / "h3_test_unpivoted_exact.csv"
OUT_DIR = cfg.ROOT / "h3_selectivity/outputs/models_run1/h1_final_prep"
NEW_CACHE = OUT_DIR / "unimol_cls_safe_extended_test_label_free.npz"
STAGE2_JSON = OUT_DIR / "stage2_unimol_cache_extension.json"
REPORT_PATH = cfg.ROOT / "h1_cv_and_test.md"
N_RECHECK = 20


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def embed_smiles(smiles, batch_size=128):
    from unimol_tools import UniMolRepr

    model = UniMolRepr(data_type="molecule", remove_hs=False, use_cuda=False)
    chunks = []
    for start in range(0, len(smiles), batch_size):
        batch = list(smiles[start:start + batch_size])
        result = model.get_repr(batch)
        cls_repr = result["cls_repr"] if isinstance(result, dict) else result
        arr = np.asarray(cls_repr, dtype=np.float32)
        assert arr.ndim == 2 and arr.shape[0] == len(batch), (arr.shape, len(batch))
        chunks.append(arr)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), dtype=np.float32)


def read_label_free(path):
    keep = ["split", "resolved_compound_id", "ik14", "smiles"]
    df = pd.read_csv(path, usecols=keep)
    out = df[keep].copy()
    for col in keep:
        out[col] = out[col].astype(str)
    return out.drop_duplicates(["ik14", "smiles"]).reset_index(drop=True)


def standardize_smiles(df):
    rows = []
    failures = []
    for _, row in df.sort_values(["ik14", "smiles"]).iterrows():
        try:
            mol = features.standardize(row["smiles"])
            canonical = features.Chem.MolToSmiles(mol, canonical=True)
            rows.append({"ik14": row["ik14"], "smiles": canonical, "source_smiles": row["smiles"],
                         "resolved_compound_id": row["resolved_compound_id"]})
        except Exception as exc:
            failures.append({"ik14": row["ik14"], "smiles": row["smiles"], "error": repr(exc)})
    if failures:
        raise AssertionError(f"Uni-Mol standardization failures: {failures[:10]}")
    out = pd.DataFrame(rows).sort_values(["ik14", "smiles"]).drop_duplicates("ik14").reset_index(drop=True)
    return out


def append_report(result):
    lines = [
        "",
        "### Final Test Preparation - Stage 2 Uni-Mol Cache",
        "",
        f"- Status: {result['status']}.",
        f"- Rechecked cached molecules: {result['n_rechecked']}.",
        f"- Recheck max absolute difference: `{result['recheck_max_abs_diff']}`.",
        f"- Recheck `np.allclose` default tolerance passed: `{result['recheck_allclose']}`.",
        f"- Original safe cache: `{SAFE_CACHE.relative_to(cfg.ROOT)}`.",
        f"- Original safe cache SHA256: `{result['old_cache_sha256']}`.",
        f"- H1 test unique molecules found label-free: {result['h1_test_unique_ik14']}.",
        f"- H1 test missing from old cache: {result['h1_test_missing_ik14']}.",
        f"- H3 test unique molecules found label-free: {result['h3_test_unique_ik14']}.",
        f"- H3 test missing from old cache: {result['h3_test_missing_ik14']}.",
        f"- Union missing molecules embedded: {result['n_new_embeddings']}.",
    ]
    if result.get("new_cache"):
        lines.extend([
            f"- New extended cache: `{result['new_cache']}`.",
            f"- New extended cache SHA256: `{result['new_cache_sha256']}`.",
            f"- New extended cache shape: `{result['new_cache_shape']}`.",
        ])
    if result.get("stop_reason"):
        lines.append(f"- Stop reason: {result['stop_reason']}.")
    with open(REPORT_PATH, "a") as f:
        f.write("\n".join(lines) + "\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    old = np.load(SAFE_CACHE, allow_pickle=False)
    old_ik14 = old["ik14"].astype(str)
    old_smiles = old["smiles"].astype(str)
    old_emb = old["emb"].astype(np.float32, copy=False)
    old_index = {k: i for i, k in enumerate(old_ik14)}

    check_smiles = old_smiles[:N_RECHECK]
    check_emb = embed_smiles(check_smiles, batch_size=N_RECHECK)
    cached = old_emb[:N_RECHECK]
    max_abs = float(np.max(np.abs(check_emb - cached)))
    allclose = bool(np.allclose(check_emb, cached))

    result = {
        "status": "stopped" if not allclose else "complete",
        "old_cache": str(SAFE_CACHE.relative_to(cfg.ROOT)),
        "old_cache_sha256": sha256_file(SAFE_CACHE),
        "old_cache_shape": list(old_emb.shape),
        "n_rechecked": N_RECHECK,
        "recheck_ik14": old_ik14[:N_RECHECK].tolist(),
        "recheck_max_abs_diff": max_abs,
        "recheck_allclose": allclose,
        "unimol_tools_version": importlib.metadata.version("unimol_tools"),
        "local_weights": ".venv/lib/python3.11/site-packages/unimol_tools/weights/mol_pre_all_h_220816.pt",
    }
    if not allclose:
        result.update({
            "h1_test_unique_ik14": 0,
            "h1_test_missing_ik14": 0,
            "h3_test_unique_ik14": 0,
            "h3_test_missing_ik14": 0,
            "n_new_embeddings": 0,
            "stop_reason": "20 cached molecule re-embedding did not pass np.allclose default tolerance",
        })
        STAGE2_JSON.write_text(json.dumps(result, indent=2))
        append_report(result)
        raise SystemExit(2)

    h1_test = read_label_free(H1_TEST_CSV)
    h3_test = read_label_free(H3_TEST_CSV)
    h1_ik14 = set(h1_test["ik14"].astype(str))
    h3_ik14 = set(h3_test["ik14"].astype(str))
    old_set = set(old_ik14)
    missing_ik14 = (h1_ik14 | h3_ik14) - old_set

    missing_df = pd.concat([h1_test, h3_test], ignore_index=True)
    missing_df = missing_df[missing_df["ik14"].isin(missing_ik14)].reset_index(drop=True)
    missing_df = standardize_smiles(missing_df)
    assert set(missing_df["ik14"]) == missing_ik14, "missing molecule table mismatch"
    new_emb = embed_smiles(missing_df["smiles"].tolist(), batch_size=128)
    assert new_emb.shape[0] == len(missing_df)
    assert new_emb.shape[1] == old_emb.shape[1]
    assert np.isfinite(new_emb).all()

    combined_ik14 = np.concatenate([old_ik14, missing_df["ik14"].astype(str).to_numpy()])
    combined_smiles = np.concatenate([old_smiles, missing_df["smiles"].astype(str).to_numpy()])
    combined_emb = np.concatenate([old_emb, new_emb.astype(np.float32)], axis=0)
    assert len(set(combined_ik14)) == len(combined_ik14)
    assert np.array_equal(combined_emb[:len(old_emb)], old_emb), "old embeddings changed"
    meta = {
        "source_cache": str(SAFE_CACHE.relative_to(cfg.ROOT)),
        "source_cache_sha256": result["old_cache_sha256"],
        "unimol_tools_version": result["unimol_tools_version"],
        "model_class": "UniMolRepr",
        "embedding_size": int(combined_emb.shape[1]),
        "use_cuda": False,
        "remove_hs": False,
        "recheck_n": N_RECHECK,
        "recheck_max_abs_diff": max_abs,
        "recheck_allclose": allclose,
        "label_free_sources": [str(H1_TEST_CSV.relative_to(cfg.ROOT)), str(H3_TEST_CSV.relative_to(cfg.ROOT))],
    }
    np.savez(
        NEW_CACHE,
        ik14=combined_ik14.astype(str),
        emb=combined_emb.astype(np.float32),
        smiles=combined_smiles.astype(str),
        source_cache=np.asarray([str(SAFE_CACHE.relative_to(cfg.ROOT))], dtype=str),
        source_cache_sha256=np.asarray([result["old_cache_sha256"]], dtype=str),
        unimol_tools_version=np.asarray([result["unimol_tools_version"]], dtype=str),
        model_name=np.asarray(["UniMolRepr"], dtype=str),
        embedding_size=np.asarray([combined_emb.shape[1]], dtype=np.int64),
        use_cuda=np.asarray([False]),
        repeat_first20_allclose=np.asarray([allclose]),
        meta_json=np.asarray([json.dumps(meta)], dtype=str),
    )
    new_sha = sha256_file(NEW_CACHE)
    result.update({
        "h1_test_unique_ik14": int(len(h1_ik14)),
        "h1_test_missing_ik14": int(len(h1_ik14 - old_set)),
        "h3_test_unique_ik14": int(len(h3_ik14)),
        "h3_test_missing_ik14": int(len(h3_ik14 - old_set)),
        "n_new_embeddings": int(len(missing_df)),
        "new_cache": str(NEW_CACHE.relative_to(cfg.ROOT)),
        "new_cache_sha256": new_sha,
        "new_cache_shape": list(combined_emb.shape),
        "new_ik14": missing_df["ik14"].astype(str).tolist(),
    })
    STAGE2_JSON.write_text(json.dumps(result, indent=2))
    append_report(result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
