# Class Cohort Matrix

All counts are reporting-only from `analysis/pairs_analysis_ready.csv`; carried class labels are not changed.

## Frozen Denominators

| Denominator | Actual | Expected | Status |
|---|---:|---:|---|
| candidate pairs | 2351 | 2351 | PASS |
| ATP-annotated reported-IC50 pairs | 174 | 174 | PASS |
| Morrison/Cheng-Prusoff-derived Ki pairs | 24 | 24 | PASS |
| reported Ki with inferred ATP | 1 | 1 | PASS |
| covalent time-dependent row | 1 | 1 | PASS |
| annotated endpoint total | 200 | 200 | PASS |
| warhead-flagged among reported-IC50 | 164 | 164 | PASS |
| screen-surviving ATP-annotated IC50 candidates | 10 | 10 | PASS |

## Carried Class x Endpoint Origin Tier

|                |   (blank) |   derived_Ki_Morrison_ChengPrusoff (Lee2013 method: Morrison fit then Ki=Morrison/(1+[ATP]/Km)) - NOT an independent Ki measurement, do not re-correct |   reported IC50 |   reported IC50, covalent irreversible (time-dependent) - excluded from reversible core |   reported Ki, ATP inferred from uniform-method inference |   Total |
|:---------------|----------:|-------------------------------------------------------------------------------------------------------------------------------------------------------:|----------------:|----------------------------------------------------------------------------------------:|----------------------------------------------------------:|--------:|
| (blank)        |        75 |                                                                                                                                                      0 |               0 |                                                                                       0 |                                                         0 |      75 |
| C797S-only     |         6 |                                                                                                                                                      0 |               0 |                                                                                       0 |                                                         0 |       6 |
| Classical-Like |       604 |                                                                                                                                                      2 |              73 |                                                                                       0 |                                                         0 |     679 |
| PACC           |       116 |                                                                                                                                                      0 |               0 |                                                                                       0 |                                                         0 |     116 |
| T790M-like-3R  |       254 |                                                                                                                                                      0 |               1 |                                                                                       0 |                                                         0 |     255 |
| T790M-like-3S  |      1096 |                                                                                                                                                     22 |             100 |                                                                                       1 |                                                         1 |    1220 |
| Total          |      2151 |                                                                                                                                                     24 |             174 |                                                                                       1 |                                                         1 |    2351 |

## Carried Class x Explicit WT Reference

|                |   False |   True |   Total |
|:---------------|--------:|-------:|--------:|
| (blank)        |       6 |     69 |      75 |
| C797S-only     |       2 |      4 |       6 |
| Classical-Like |     359 |    320 |     679 |
| PACC           |      99 |     17 |     116 |
| T790M-like-3R  |       5 |    250 |     255 |
| T790M-like-3S  |     357 |    863 |    1220 |
| Total          |     828 |   1523 |    2351 |

## Carried Class x doc_atp_uniformity Tier

|                |   (blank) |   explicit_SI_protocol |   explicit_chained_method |   not_applicable_binding |   partial_SI_header |   uniform_method_inferred |   unverified |   Total |
|:---------------|----------:|-----------------------:|--------------------------:|-------------------------:|--------------------:|--------------------------:|-------------:|--------:|
| (blank)        |        75 |                      0 |                         0 |                        0 |                   0 |                         0 |            0 |      75 |
| C797S-only     |         6 |                      0 |                         0 |                        0 |                   0 |                         0 |            0 |       6 |
| Classical-Like |       531 |                     69 |                         2 |                        5 |                   6 |                        10 |           56 |     679 |
| PACC           |       116 |                      0 |                         0 |                        0 |                   0 |                         0 |            0 |     116 |
| T790M-like-3R  |       234 |                      0 |                         0 |                        0 |                  17 |                         1 |            3 |     255 |
| T790M-like-3S  |       988 |                     68 |                        22 |                        4 |                   6 |                        34 |           98 |    1220 |
| Total          |      1950 |                    137 |                        24 |                        9 |                  29 |                        45 |          157 |    2351 |

## Carried Class x Screen Status

|                |   (blank) |   screen_surviving_structure_level_only |   warhead_flagged_exclude_pending_review |   Total |
|:---------------|----------:|----------------------------------------:|-----------------------------------------:|--------:|
| (blank)        |        75 |                                       0 |                                        0 |      75 |
| C797S-only     |         6 |                                       0 |                                        0 |       6 |
| Classical-Like |       606 |                                       4 |                                       69 |     679 |
| PACC           |       116 |                                       0 |                                        0 |     116 |
| T790M-like-3R  |       254 |                                       1 |                                        0 |     255 |
| T790M-like-3S  |      1119 |                                       5 |                                       96 |    1220 |
| Total          |      2176 |                                      10 |                                      165 |    2351 |

## Class Source Counts

| class_source | count |
| --- | ---: |
| robichaux77 | 2218 |
| (blank) | 75 |
| rule_extension | 58 |

## Exact Catalog Join Audit

| Catalog join status | Count |
|---|---:|
| join agrees | 936 |
| join disagrees | 0 |
| catalog silent | 1415 |

### Join Status By Carried Class

| carried_robichaux_class   |   catalog silent |   join agrees |
|:--------------------------|-----------------:|--------------:|
| (blank)                   |               75 |             0 |
| C797S-only                |                6 |             0 |
| Classical-Like            |                0 |           679 |
| PACC                      |               65 |            51 |
| T790M-like-3R             |              255 |             0 |
| T790M-like-3S             |             1014 |           206 |

## Blank Carried Class Rows

| pair_row_id   | molecule_chembl_id   | molecule_pref_name   | genotype    | class_source   | endpoint_origin   | document_chembl_id   |
|:--------------|:---------------------|:---------------------|:------------|:---------------|:------------------|:---------------------|
| pair_001735   | CHEMBL3353410        | OSIMERTINIB          | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001839   | CHEMBL3353410        | OSIMERTINIB          | C797S+T790M |                |                   | CHEMBL5154883        |
| pair_001528   | CHEMBL3545311        | BRIGATINIB           | C797S+T790M |                |                   | CHEMBL4622942        |
| pair_001758   | CHEMBL3545311        | BRIGATINIB           | C797S+T790M |                |                   | CHEMBL5113487        |
| pair_001842   | CHEMBL3545311        | BRIGATINIB           | C797S+T790M |                |                   | CHEMBL5154883        |
| pair_001233   | CHEMBL4094959        |                      | C797S+T790M |                |                   | CHEMBL4184160        |
| pair_001870   | CHEMBL4094959        |                      | C797S+T790M |                |                   | CHEMBL5241118        |
| pair_001235   | CHEMBL4095447        |                      | C797S+T790M |                |                   | CHEMBL4184160        |
| pair_001869   | CHEMBL4095447        |                      | C797S+T790M |                |                   | CHEMBL5241118        |
| pair_001525   | CHEMBL4645434        |                      | C797S+T790M |                |                   | CHEMBL4622942        |
| pair_001733   | CHEMBL5070579        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001709   | CHEMBL5071181        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001711   | CHEMBL5080676        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001717   | CHEMBL5082074        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001715   | CHEMBL5083034        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001719   | CHEMBL5084983        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001723   | CHEMBL5085816        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001731   | CHEMBL5087994        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001713   | CHEMBL5088907        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001721   | CHEMBL5089161        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001727   | CHEMBL5089912        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001725   | CHEMBL5093402        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001729   | CHEMBL5093794        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001707   | CHEMBL5094406        |                      | C797S+T790M |                |                   | CHEMBL5046228        |
| pair_001824   | CHEMBL5172251        |                      | C797S+T790M |                |                   | CHEMBL5154883        |
| pair_001818   | CHEMBL5176897        |                      | C797S+T790M |                |                   | CHEMBL5154883        |
| pair_001762   | CHEMBL5179357        |                      | C797S+T790M |                |                   | CHEMBL5113487        |
| pair_001827   | CHEMBL5180778        |                      | C797S+T790M |                |                   | CHEMBL5154883        |
| pair_001760   | CHEMBL5180894        |                      | C797S+T790M |                |                   | CHEMBL5113487        |
| pair_001821   | CHEMBL5185864        |                      | C797S+T790M |                |                   | CHEMBL5154883        |
| pair_001836   | CHEMBL5185922        |                      | C797S+T790M |                |                   | CHEMBL5154883        |
| pair_001764   | CHEMBL5203385        |                      | C797S+T790M |                |                   | CHEMBL5113487        |
| pair_001830   | CHEMBL5206683        |                      | C797S+T790M |                |                   | CHEMBL5154883        |
| pair_001833   | CHEMBL5209545        |                      | C797S+T790M |                |                   | CHEMBL5154883        |
| pair_002342   | CHEMBL6162078        |                      | C797S+T790M |                |                   | CHEMBL6114963        |
| pair_002344   | CHEMBL6162078        |                      | C797S+T790M |                |                   | CHEMBL6114963        |
| pair_001477   | CHEMBL3353410        | OSIMERTINIB          | Ex20ins     |                |                   | CHEMBL4414600        |
| pair_001478   | CHEMBL3545154        | POZIOTINIB           | Ex20ins     |                |                   | CHEMBL4414600        |
| pair_001467   | CHEMBL4514452        |                      | Ex20ins     |                |                   | CHEMBL4414600        |
| pair_001474   | CHEMBL4521381        |                      | Ex20ins     |                |                   | CHEMBL4414600        |
| pair_001459   | CHEMBL4534719        |                      | Ex20ins     |                |                   | CHEMBL4414600        |
| pair_001464   | CHEMBL4559807        |                      | Ex20ins     |                |                   | CHEMBL4414600        |
| pair_002038   | CHEMBL4650281        | CLN-081              | Ex20ins     |                |                   | CHEMBL5365460        |
| pair_002036   | CHEMBL939            | GEFITINIB            | Ex20ins     |                |                   | CHEMBL5365460        |
| pair_002037   | CHEMBL939            | GEFITINIB            | Ex20ins     |                |                   | CHEMBL5365460        |
| pair_000522   | CHEMBL1173655        | AFATINIB             | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000532   | CHEMBL3092297        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000531   | CHEMBL3092298        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000530   | CHEMBL3092299        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000529   | CHEMBL3092300        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000528   | CHEMBL3092301        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000527   | CHEMBL3092302        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000526   | CHEMBL3092303        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000525   | CHEMBL3092304        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000524   | CHEMBL3092305        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000548   | CHEMBL3092306        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000547   | CHEMBL3092307        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000546   | CHEMBL3092308        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000545   | CHEMBL3092309        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000544   | CHEMBL3092310        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000543   | CHEMBL3092311        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000542   | CHEMBL3092312        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000541   | CHEMBL3092313        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000540   | CHEMBL3092314        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000539   | CHEMBL3092315        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000538   | CHEMBL3092316        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000537   | CHEMBL3092317        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000536   | CHEMBL3092318        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000535   | CHEMBL3092319        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000534   | CHEMBL3092320        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000533   | CHEMBL3092321        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000551   | CHEMBL3092322        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000550   | CHEMBL3092323        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000549   | CHEMBL3092324        |                      | L858M+T790M |                |                   | CHEMBL3091333        |
| pair_000523   | CHEMBL553            | ERLOTINIB            | L858M+T790M |                |                   | CHEMBL3091333        |
