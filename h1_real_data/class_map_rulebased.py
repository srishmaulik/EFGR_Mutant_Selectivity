"""
Rule-based genotype -> Robichaux class mapping, matching Srish's own data
report and the independent Gemini audit (both land on identical class
counts with this mapping). This replaces class_mapper.py's catalog-exact
approach for H1, per the team's decision to standardize on the rule-based
source.
"""

CLASS_MAP = {
    "WT": "WT",
    "L858R": "Classical-Like",
    "L861Q": "Classical-Like",
    "Ex19del": "Classical-Like",
    "T790M": "T790M-like-3S",
    "L858R+T790M": "T790M-like-3S",
    "Ex19del+T790M": "T790M-like-3S",
    "Ex19del+L858R+T790M": "T790M-like-3S",
    "C797S+L858R+T790M": "T790M-like-3R",
    "C797S+Ex19del+T790M": "T790M-like-3R",
    "C797S+T790M": "T790M-like-3R",
    "G719S": "PACC",
    "S768I": "PACC",
    "C797S+L858R": "PACC",
    "C797S+Ex19del": "PACC",
    "G719C": "PACC",
    "AMBIGUOUS_PANEL": "",
    "Ex20ins": "",
    "Ex20ins+T790M": "",
    "Ex20ins+L858R": "",
    "C797S": "",
    "L858M+T790M": "",
    "Ex19del+L858R": "",
    "L834R": "",
}

CLASS_BUCKETS = ["WT", "Classical-Like", "T790M-like-3S", "T790M-like-3R", "PACC", "Unclassed"]


def classify(genotype_label: str) -> str:
    cls = CLASS_MAP.get(genotype_label, "")
    return cls if cls else "Unclassed"
