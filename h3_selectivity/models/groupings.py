"""Genotype groupings (Robichaux class, exon, random) and the gate order used by the class-gated head."""
import numpy as np

from . import config as cfg

# Exon of each mutation token (exons are the gene segments the mutation sits in).
# THIS IS MY RULE, from memory of EGFR biology: verify it, then write it in DECISIONS.md.
EXON_OF = {"G719S": 18, "G719C": 18, "Ex19del": 19, "S768I": 20, "T790M": 20,
           "C797S": 20, "L858R": 21, "L861Q": 21}
RESISTANCE = {"T790M", "C797S"}   # acquired mutations that sit on top of an activating one


def exon_of_genotype(g):
    if g == "WT":
        return 0
    toks = g.split("+")
    unknown = [t for t in toks if t not in EXON_OF]
    assert not unknown, f"no exon rule for {g}: {unknown}"   # fail loudly, never guess
    primary = [t for t in toks if t not in RESISTANCE]
    # Multi-mutation rule: use the FIRST listed non-resistance mutation; resistance-only -> exon 20.
    return EXON_OF[primary[0]] if primary else 20


def genotype_table(ex, col="mutant_genotype"):
    t = ex[[col, "class"]].drop_duplicates()
    assert t[col].is_unique, "a genotype maps to two classes"
    return t.sort_values(col).reset_index(drop=True)


def _is_h1(t, col):
    return col == "genotype_label" or "WT" in set(t[col].astype(str))


def _class_order(t, col):
    return cfg.H1_CLASS_ORDER if _is_h1(t, col) else cfg.CLASS_ORDER


def _mutation_tokens(genotype):
    if genotype == "WT":
        return []
    return [t for t in str(genotype).split("+") if t]


def token_map(df, col="genotype_label"):
    tokens = sorted({tok for g in df[col].astype(str) for tok in _mutation_tokens(g)})
    return {tok: i for i, tok in enumerate(tokens)}


def genotype_token_vector(genotype, tok_map):
    out = np.zeros(len(tok_map), dtype=np.float32)
    for tok in _mutation_tokens(genotype):
        assert tok in tok_map, f"unmapped mutation token: {tok}"
        out[tok_map[tok]] = 1.0
    return out


def make_grouping(name, ex, seed=0, col="mutant_genotype"):
    """Returns ({genotype: group_id}, n_groups). Only the map changes between Step 2 arms."""
    t = genotype_table(ex, col=col)
    genos = list(t[col])
    h1 = _is_h1(t, col)
    wt = [g for g in genos if g == "WT"]
    muts = [g for g in genos if g != "WT"]
    if name == "singleton":                       # one group per genotype
        ordered = muts + wt if h1 else genos
        mapping = {g: i for i, g in enumerate(ordered)}
    elif name == "class":                         # Robichaux class
        order = _class_order(t, col)
        mapping = {g: order.index(c) for g, c in zip(t[col], t["class"])}
    elif name == "exon":
        assigned = {g: exon_of_genotype(g) for g in genos}
        for g in sorted(assigned):
            print(f"exon {g}: {assigned[g]}")
        exons = sorted(set(assigned.values()))
        mapping = {g: exons.index(assigned[g]) for g in genos}
    elif name == "random":
        # Same group SIZES as the real classes, but random membership. Use 10-20 seeds.
        rng = np.random.default_rng(seed)
        order = cfg.CLASS_ORDER if h1 else cfg.CLASS_ORDER
        sizes = t[t[col].ne("WT")].groupby("class").size().reindex(order).dropna().astype(int).tolist()
        perm = [str(g) for g in rng.permutation(muts)]
        mapping, start = {}, 0
        for k, s in enumerate(sizes):
            for g in perm[start:start + s]:
                mapping[g] = k
            start += s
        if h1 and wt:
            mapping["WT"] = len(sizes)
    elif name == "global":                        # everyone in one group
        if h1:
            mapping = {g: (1 if g == "WT" else 0) for g in genos}
        else:
            mapping = {g: 0 for g in genos}
    else:
        raise ValueError(name)
    return mapping, max(mapping.values()) + 1
