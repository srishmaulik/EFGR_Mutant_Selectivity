"""Prints what unimol_tools returns for a few molecules, to confirm the cls_repr vector shape."""
import sys

import numpy as np


def _describe_result(name, result):
    print(f"{name} type: {type(result).__name__}")
    if isinstance(result, dict):
        print(f"{name} keys: {sorted(result.keys())}")
        if "cls_repr" in result:
            arr = np.asarray(result["cls_repr"])
            print(f"{name} cls_repr array shape: {arr.shape}")
    else:
        try:
            print(f"{name} length: {len(result)}")
        except TypeError:
            print(f"{name} length: <not available>")
        if len(result):
            print(f"{name} element type: {type(result[0]).__name__}")
        arr = np.asarray(result)
        print(f"{name} array shape: {arr.shape}")


def main():
    print(f"sys.executable: {sys.executable}")
    from unimol_tools import UniMolRepr

    model = UniMolRepr(data_type="molecule", remove_hs=False, use_cuda=False)
    smiles = ["CCO", "c1ccccc1"]
    result = model.get_repr(smiles)
    _describe_result("get_repr", result)
    atomic_result = model.get_repr(smiles, return_atomic_reprs=True)
    _describe_result("get_repr_atomic", atomic_result)

    candidate = result["cls_repr"] if isinstance(result, dict) else result
    arr = np.asarray(candidate)
    print(f"candidate one-vector-per-molecule shape: {arr.shape}")


if __name__ == "__main__":
    main()
