# Coverage Report

Generated from `Data/00-egfr_capstone_data_package_v2/egfr_chembl37_wt_mutant_pairs_v3c.csv`.
The table is organized for review only; no row is marked training-eligible.

## Frozen Denominator Checks

| Check | Actual | Expected | Status |
|---|---:|---:|---|
| candidate pairs | 2351 | 2351 | PASS |
| ATP-annotated reported-IC50 pairs | 174 | 174 | PASS |
| Morrison/Cheng-Prusoff-derived Ki pairs | 24 | 24 | PASS |
| reported Ki with inferred ATP | 1 | 1 | PASS |
| covalent time-dependent row | 1 | 1 | PASS |
| annotated endpoint total | 200 | 200 | PASS |
| warhead-flagged among reported-IC50 | 164 | 164 | PASS |
| screen-surviving ATP-annotated IC50 candidates | 10 | 10 | PASS |

Overall frozen denominator status: PASS.

## Explicit WT Reference

| ref_is_explicit_wt | Count |
|---|---:|
| True | 1523 |
| False | 828 |

## Robichaux Class

| Value | Count |
|---|---:|
| T790M-like-3S | 1220 |
| Classical-Like | 679 |
| T790M-like-3R | 255 |
| PACC | 116 |
| (blank) | 75 |
| C797S-only | 6 |

## Endpoint Origin

| Value | Count |
|---|---:|
| (blank) | 2151 |
| reported IC50 | 174 |
| derived_Ki_Morrison_ChengPrusoff (Lee2013 method: Morrison fit then Ki=Morrison/(1+[ATP]/Km)) - NOT an independent Ki measurement, do not re-correct | 24 |
| reported Ki, ATP inferred from uniform-method inference | 1 |
| reported IC50, covalent irreversible (time-dependent) - excluded from reversible core | 1 |

## ATP Annotation Status

| Value | Count |
|---|---:|
| not ATP-annotated | 2145 |
| ATP-annotated endpoint rows | 200 |
| doc ATP noted, endpoint not in annotated denominator | 6 |

## doc_atp_uniformity

| Value | Count |
|---|---:|
| (blank) | 1950 |
| unverified | 157 |
| explicit_SI_protocol | 137 |
| uniform_method_inferred | 45 |
| partial_SI_header | 29 |
| explicit_chained_method | 24 |
| not_applicable_binding | 9 |

## atp_arm_scope

| Value | Count |
|---|---:|
| (blank) | 2136 |
| all enzyme arms same kit/format (WT PV3872, T790M PV4803, L858R PV4128, L858R/T790M PV4879, L861Q PV3873) | 85 |
| all arms same kit/format (WT, L858R, L858R/T790M) | 52 |
| enzyme_IC50_uniform_verified_5uM_ADP-Glo | 30 |
| per-arm method uniform per Lee2013; genotype Km same paper | 24 |
| binding assay arm, no ATP axis | 9 |
| enzyme_IC50_uniform_verified_100uM_KinEASE | 6 |
| binding_Kd_ATP_NOT_APPLICABLE (doc 1mM ATP applies to its L858R enzyme assay, not these Kd pairs) | 6 |
| Ki_enzyme_derived_1uM_condition_inferred | 1 |
| enzyme_IC50_verified_2.3uM_but_covalent_time_dependent | 1 |
| enzyme_IC50_uniform_verified_10uM | 1 |

## Screen Status

| Value | Count |
|---|---:|
| (blank) | 2176 |
| warhead_flagged_exclude_pending_review | 165 |
| screen_surviving_structure_level_only | 10 |

## Mutation-Class Join Audit

Existing `robichaux_class` and `class_source` columns were carried unchanged, as required.
An exact join of `genotype` to `robichaux_mutation_classes.csv::mutation` matches 936 rows and leaves 1415 rows without an exact class.
This is reported as provenance context rather than used to overwrite curated columns.

| genotype | carried_robichaux_class | exact_join_robichaux_class | carried_class_source |
|---|---|---|---|
| L858R+T790M | T790M-like-3S | (blank) | robichaux77 |
| G719C | PACC | (blank) | rule_extension |
| Ex19del+T790M | T790M-like-3S | (blank) | robichaux77 |
| C797S+L858R+T790M | T790M-like-3R | (blank) | robichaux77 |
| C797S | C797S-only | (blank) | rule_extension |
| C797S+Ex19del+T790M | T790M-like-3R | (blank) | robichaux77 |
| C797S+L858R | PACC | (blank) | robichaux77 |

## counts_check.py Output

`counts_check.py` was run unchanged from the frozen package in an analysis work directory with read-only input copies named as the script expects.

```text
reported IC50 armed: 174 (174 expected)
derived Ki: 24 (24) | inferred Ki: 1 (1) | covalent IC50: 1 (1)
warhead-flagged among reported IC50: 164 (164 expected)
screen-surviving: 10 (10)
Zhao Counter({'numeric': 98, 'censored_or_approx': 22})
Melis Counter({'numeric': 55, 'censored_or_approx': 13, 'nd': 4})
Beyett Counter({'numeric': 28, 'censored_or_approx': 2})
numeric-numeric WT-anchored literature pairs: 114 (114 expected)
```
