"""
class_mapper.py - genotype -> Robichaux structural class, for feeding class
information into M3's shared network.

Reuses the Task 1 catalog validator (batch2_curation_tools/task1_catalog_validator)
rather than re-implementing genotype parsing -- that code is already tested
(26 passing tests) and independently cross-checked against the paper's own
screen data. This module only adds: turning a task_key into a genotype
string, and turning a catalog verdict into one of a small fixed set of class
buckets that can be one-hot encoded.

TWO THINGS THIS FILE DOES NOT YET KNOW FOR CERTAIN (flagged, not guessed):

1. How to get a genotype out of a task_key. The only concrete evidence is
   EXCLUDED_TASK = "MUTANT|AMBIGUOUS_PANEL|IC50|biochemical" -- a 4-field
   pipe-delimited string where field[1] is "AMBIGUOUS_PANEL" where a real
   genotype would otherwise go. So the default here splits task_key on "|"
   and takes field[1]. If task_manifest.csv turns out to carry its own
   genotype column instead, pass genotype_column to skip this guess
   entirely and use that column.

2. Whether "C797S-only" and "WT reference" genotypes exist in the real data
   and what string they're spelled as. Robichaux's own catalog (st4_catalog)
   doesn't carry these -- they were mentioned as project-specific buckets.
   This module recognizes a small set of case-insensitive sentinel strings
   for them (see WT_SENTINELS / C797S_SENTINELS below) but these are
   guesses at spelling and should be corrected once real genotype strings
   are seen.

Every other genotype goes through the catalog validator's own grading logic
-- nothing about Robichaux-catalog matching is guessed here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --- locate and import the Task 1 catalog validator -------------------------
# Expected relative location once batch2-curation-tools is merged into main:
#   <repo_root>/batch2_curation_tools/task1_catalog_validator/catalog_validator.py
# This file lives at <repo_root>/m3_class_aware/class_mapper.py, so walk up
# one level and across.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_VALIDATOR_DIR = _REPO_ROOT / "batch2_curation_tools" / "task1_catalog_validator"
if _VALIDATOR_DIR.exists():
    sys.path.insert(0, str(_VALIDATOR_DIR))
try:
    import catalog_validator as _cv
except ImportError as e:
    raise ImportError(
        "Could not import catalog_validator.py. Expected it at "
        f"{_VALIDATOR_DIR}/catalog_validator.py -- that's where it lands once "
        "the batch2-curation-tools branch is merged into main. If it's "
        "somewhere else, add its directory to sys.path before importing "
        "class_mapper."
    ) from e

# Fixed, finite set of class buckets M3 can one-hot encode. Order matters
# (it fixes which one-hot column is which) -- do not reorder once any model
# has been trained, or a saved checkpoint's weights won't line up anymore.
CLASS_BUCKETS = [
    "Classical-Like",
    "PACC",
    "Ex20ins_NearLoop",
    "Ex20ins_FarLoop",
    "T790Mlike_3S",
    "T790Mlike_3R",
    "C797S_only",
    "WT_reference",
    "Other_Unresolved",  # catalog UNKNOWN/AMBIGUOUS, or a class-less paper hit
]

# Guessed sentinel spellings -- see module docstring, point 2.
WT_SENTINELS = {"WT", "WILDTYPE", "WILD-TYPE", "WILD_TYPE", "REFERENCE", "WT_REFERENCE"}
C797S_SENTINELS = {"C797S"}


def genotype_from_task_key(task_key: str) -> str:
    """Default extractor: task_key = 'KIND|GENOTYPE|ASSAY|CLASS' (pipe-delimited,
    4 fields) -- returns field[1]. See module docstring point 1 for the
    evidence this is based on and when to override it."""
    parts = task_key.split("|")
    if len(parts) != 4:
        raise ValueError(
            f"task_key {task_key!r} does not look like 'KIND|GENOTYPE|ASSAY|CLASS' "
            "(expected 4 pipe-delimited fields). Pass an explicit genotype "
            "source instead of relying on the default parser."
        )
    return parts[1]


def classify_genotype(genotype: str, by_key: dict) -> str:
    """genotype string -> one of CLASS_BUCKETS."""
    norm = genotype.strip().upper()
    if norm in WT_SENTINELS:
        return "WT_reference"
    if norm in C797S_SENTINELS:
        return "C797S_only"

    key = _cv.genotype_key(genotype)
    verdict = _cv.grade_genotype(key, claimed_label=None, by_key=by_key)

    if verdict["verdict"] in ("UNKNOWN", "AMBIGUOUS_IN_CATALOG"):
        return "Other_Unresolved"

    paper_class = verdict["verdict_class"]  # the catalog's class for CATALOG_ONLY
    paper_sub = verdict.get("verdict_subdivision", "")
    # verdict_class here is the literal class string (e.g. "Ex20ins"), not a
    # PAPER_CONFIRMED/CONFLICT tag, because claimed_label=None takes the
    # CATALOG_ONLY branch in grade_genotype.
    if paper_class == "Ex20ins":
        if paper_sub == "Near-loop":
            return "Ex20ins_NearLoop"
        if paper_sub == "Far-loop":
            return "Ex20ins_FarLoop"
        return "Other_Unresolved"  # Ex20ins with no subdivision recorded
    if paper_class == "T790M-like":
        if paper_sub == "3S":
            return "T790Mlike_3S"
        if paper_sub == "3R":
            return "T790Mlike_3R"
        return "Other_Unresolved"
    if paper_class in ("Classical-Like", "PACC"):
        return paper_class
    return "Other_Unresolved"


def build_task_class_map(task_keys, catalog_path, genotype_column=None,
                          task_manifest: pd.DataFrame = None) -> dict:
    """
    Returns {task_key: class_bucket} for every task_key given.

    genotype_column: if task_manifest carries its own genotype column
    (instead of relying on the task_key-parsing guess), pass its name here
    plus the task_manifest DataFrame -- this skips genotype_from_task_key
    entirely for tasks it covers.
    """
    _, by_key = _cv.load_catalog(catalog_path)

    genotype_lookup = {}
    if genotype_column is not None:
        if task_manifest is None:
            raise ValueError("genotype_column given but task_manifest is None")
        require_cols = {"task_key", genotype_column}
        missing = require_cols - set(task_manifest.columns)
        if missing:
            raise ValueError(f"task_manifest is missing columns: {missing}")
        genotype_lookup = dict(zip(task_manifest["task_key"], task_manifest[genotype_column]))

    result = {}
    for tk in task_keys:
        genotype = genotype_lookup.get(tk)
        if genotype is None:
            genotype = genotype_from_task_key(tk)
        result[tk] = classify_genotype(genotype, by_key)
    return result


def one_hot_matrix(task_keys, task_class_map: dict) -> np.ndarray:
    """(len(task_keys), len(CLASS_BUCKETS)) one-hot matrix, row order = task_keys order."""
    idx = {b: i for i, b in enumerate(CLASS_BUCKETS)}
    out = np.zeros((len(task_keys), len(CLASS_BUCKETS)), dtype=np.float32)
    for i, tk in enumerate(task_keys):
        bucket = task_class_map[tk]
        out[i, idx[bucket]] = 1.0
    return out
