#!/usr/bin/env python3
import argparse
import importlib.util
import sys
from pathlib import Path


PROJECT_ROOT = Path("/Users/srishmaulik/EFGR_Mutant_Selectivity")
BASE_SCRIPT = PROJECT_ROOT / "modeling_prep_mtl" / "prepare_mtl_inputs.py"


def canonical_substitutions_project_order(tokens):
    preferred = ["L858R", "T790M", "C797S", "S768I", "G719C", "G719S", "L861Q"]
    preferred_rank = {token: i for i, token in enumerate(preferred)}
    unique = list(dict.fromkeys(tokens))
    return "+".join(sorted(unique, key=lambda tok: (preferred_rank.get(tok, 1000), tok)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("base_prepare_mtl_inputs", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.canonical_substitutions = canonical_substitutions_project_order

    sys.argv = [str(BASE_SCRIPT), "--project-root", args.project_root, "--out-dir", args.out_dir]
    return module.main()


if __name__ == "__main__":
    raise SystemExit(main())
