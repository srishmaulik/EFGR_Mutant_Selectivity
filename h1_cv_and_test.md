# H1 Fixed-Configuration Cross-Validation and Test

## Cross-validation

- Source rows: `h3_selectivity/outputs/models/h1_embeddings/h1_train_final.csv` only.
- Uni-Mol cache: `h3_selectivity/outputs/models/h1_embeddings/unimol/unimol_cls_safe.npz` only.
- Outer folds: 5, grouped by `document_key`, seed 0.
- Inner early-stopping split: about 15% of fold-training papers, seed base 1.
- Ensemble seeds: 10-19.
- Blend: fixed 50/50 U10/M06. No tuning or blend selection from CV results.

### Fixed Configurations
| config | encoder | lr | scheduler | loss | encoder_wd | batch | patience | max_epochs | init |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | unimol | 0.001000 | plateau | huber | 0.010000 | 64 | 30 | 300 | he_normal |
| M06 | morgan | 0.000300 | none | mse | 0.001000 | 64 | 50 | 400 | he_normal |

### Fold Counts
| fold | papers | rows | class_Classical-Like | class_T790M-like-3S | class_T790M-like-3R | class_PACC | class_WT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 30 | 1334 | 297 | 563 | 222 | 27 | 225 |
| 1 | 31 | 1334 | 118 | 369 | 236 | 373 | 238 |
| 2 | 32 | 1334 | 124 | 586 | 284 | 127 | 213 |
| 3 | 33 | 1334 | 266 | 562 | 215 | 14 | 277 |
| 4 | 33 | 1334 | 206 | 547 | 302 | 89 | 190 |

### Paper-to-Fold Table
| document_key | fold | rows | class_Classical-Like | class_T790M-like-3S | class_T790M-like-3R | class_PACC | class_WT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10.7270/Q28D022Z | 0 | 493 | 168 | 154 | 171 | 0 | 0 |
| 10.7270/Q2HH6N3X | 0 | 17 | 0 | 17 | 0 | 0 | 0 |
| 10.7270/Q2NS0SNG | 0 | 52 | 26 | 26 | 0 | 0 | 0 |
| 10.7270/Q2NV9MM2 | 0 | 6 | 0 | 6 | 0 | 0 | 0 |
| 10.7270/Q2T158CJ | 0 | 39 | 17 | 22 | 0 | 0 | 0 |
| CHEMBL2434822 | 0 | 80 | 27 | 27 | 0 | 0 | 26 |
| CHEMBL3098085 | 0 | 11 | 0 | 0 | 0 | 0 | 11 |
| CHEMBL3425413 | 0 | 42 | 17 | 19 | 0 | 0 | 6 |
| CHEMBL3853296 | 0 | 19 | 0 | 0 | 0 | 0 | 19 |
| CHEMBL3886202 | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| CHEMBL3886832 | 0 | 2 | 0 | 2 | 0 | 0 | 0 |
| CHEMBL4177590 | 0 | 70 | 35 | 34 | 0 | 0 | 1 |
| CHEMBL4257480 | 0 | 44 | 0 | 22 | 0 | 0 | 22 |
| CHEMBL4342406 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| CHEMBL4371069 | 0 | 13 | 0 | 13 | 0 | 0 | 0 |
| CHEMBL4382192 | 0 | 45 | 0 | 30 | 0 | 0 | 15 |
| CHEMBL4706705 | 0 | 20 | 0 | 10 | 0 | 0 | 10 |
| CHEMBL5096180 | 0 | 8 | 1 | 5 | 2 | 0 | 0 |
| CHEMBL5113538 | 0 | 65 | 3 | 3 | 29 | 27 | 3 |
| CHEMBL5137051 | 0 | 24 | 0 | 12 | 5 | 0 | 7 |
| CHEMBL5137066 | 0 | 56 | 2 | 28 | 2 | 0 | 24 |
| CHEMBL5214883 | 0 | 6 | 0 | 3 | 0 | 0 | 3 |
| CHEMBL5260822 | 0 | 61 | 0 | 38 | 0 | 0 | 23 |
| CHEMBL5506057 | 0 | 29 | 0 | 0 | 0 | 0 | 29 |
| CHEMBL5537206 | 0 | 4 | 0 | 3 | 0 | 0 | 1 |
| CHEMBL5576081 | 0 | 48 | 0 | 23 | 5 | 0 | 20 |
| CHEMBL5579839 | 0 | 15 | 0 | 4 | 8 | 0 | 3 |
| CHEMBL5726454 | 0 | 3 | 1 | 2 | 0 | 0 | 0 |
| CHEMBL5728717 | 0 | 58 | 0 | 58 | 0 | 0 | 0 |
| CHEMBL6071170 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| 10.7270/Q2377F74 | 1 | 99 | 0 | 0 | 99 | 0 | 0 |
| 10.7270/Q2G73JX7 | 1 | 86 | 0 | 86 | 0 | 0 | 0 |
| 10.7270/Q2HQ44N6 | 1 | 373 | 0 | 0 | 0 | 373 | 0 |
| 10.7270/Q2NG4W69 | 1 | 58 | 0 | 0 | 58 | 0 | 0 |
| CHEMBL2029259 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| CHEMBL2380214 | 1 | 39 | 13 | 13 | 0 | 0 | 13 |
| CHEMBL2424560 | 1 | 56 | 19 | 21 | 0 | 0 | 16 |
| CHEMBL2424588 | 1 | 14 | 0 | 0 | 0 | 0 | 14 |
| CHEMBL3233010 | 1 | 68 | 0 | 31 | 0 | 0 | 37 |
| CHEMBL3813636 | 1 | 48 | 18 | 6 | 0 | 0 | 24 |
| CHEMBL4007434 | 1 | 52 | 17 | 18 | 0 | 0 | 17 |
| CHEMBL4038351 | 1 | 70 | 25 | 21 | 0 | 0 | 24 |
| CHEMBL4270595 | 1 | 6 | 3 | 3 | 0 | 0 | 0 |
| CHEMBL4354875 | 1 | 3 | 0 | 2 | 1 | 0 | 0 |
| CHEMBL4387720 | 1 | 30 | 19 | 0 | 0 | 0 | 11 |
| CHEMBL4616600 | 1 | 10 | 0 | 5 | 0 | 0 | 5 |
| CHEMBL4732150 | 1 | 4 | 0 | 2 | 0 | 0 | 2 |
| CHEMBL5223114 | 1 | 26 | 0 | 22 | 4 | 0 | 0 |
| CHEMBL5233227 | 1 | 2 | 0 | 2 | 0 | 0 | 0 |
| CHEMBL5325448 | 1 | 43 | 0 | 0 | 37 | 0 | 6 |
| CHEMBL5344457 | 1 | 6 | 0 | 0 | 6 | 0 | 0 |
| CHEMBL5506008 | 1 | 16 | 0 | 0 | 0 | 0 | 16 |
| CHEMBL5518156 | 1 | 2 | 2 | 0 | 0 | 0 | 0 |
| CHEMBL5661983 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| CHEMBL5725453 | 1 | 21 | 0 | 21 | 0 | 0 | 0 |
| CHEMBL5726279 | 1 | 20 | 0 | 20 | 0 | 0 | 0 |
| CHEMBL5726734 | 1 | 11 | 0 | 11 | 0 | 0 | 0 |
| CHEMBL5726993 | 1 | 18 | 0 | 18 | 0 | 0 | 0 |
| CHEMBL5727319 | 1 | 45 | 0 | 45 | 0 | 0 | 0 |
| CHEMBL6121053 | 1 | 44 | 0 | 0 | 0 | 0 | 44 |
| CHEMBL6127132 | 1 | 62 | 0 | 22 | 31 | 0 | 9 |
| 10.7270/Q20V8G4V | 2 | 56 | 0 | 56 | 0 | 0 | 0 |
| 10.7270/Q21C2065 | 2 | 2 | 0 | 2 | 0 | 0 | 0 |
| 10.7270/Q2FF3XPD | 2 | 92 | 39 | 7 | 38 | 8 | 0 |
| 10.7270/Q2FQ9ZQ9 | 2 | 20 | 0 | 20 | 0 | 0 | 0 |
| 10.7270/Q2NS0Z1G | 2 | 204 | 17 | 88 | 99 | 0 | 0 |
| 10.7270/Q2S46X3X | 2 | 52 | 0 | 14 | 24 | 14 | 0 |
| 10.7270/Q2WW7P7Q | 2 | 105 | 0 | 0 | 0 | 105 | 0 |
| 10.7270/Q2Z03DF7 | 2 | 60 | 0 | 0 | 60 | 0 | 0 |
| CHEMBL2424521 | 2 | 8 | 0 | 0 | 0 | 0 | 8 |
| CHEMBL2440024 | 2 | 7 | 0 | 3 | 0 | 0 | 4 |
| CHEMBL3217539 | 2 | 64 | 26 | 25 | 0 | 0 | 13 |
| CHEMBL3603765 | 2 | 70 | 28 | 27 | 0 | 0 | 15 |
| CHEMBL3638445 | 2 | 16 | 0 | 16 | 0 | 0 | 0 |
| CHEMBL3751728 | 2 | 43 | 0 | 24 | 0 | 0 | 19 |
| CHEMBL3758169 | 2 | 3 | 0 | 3 | 0 | 0 | 0 |
| CHEMBL3763063 | 2 | 26 | 0 | 13 | 0 | 0 | 13 |
| CHEMBL3881529 | 2 | 34 | 0 | 34 | 0 | 0 | 0 |
| CHEMBL3886183 | 2 | 22 | 0 | 22 | 0 | 0 | 0 |
| CHEMBL4033795 | 2 | 54 | 0 | 0 | 0 | 0 | 54 |
| CHEMBL4043197 | 2 | 6 | 0 | 0 | 0 | 0 | 6 |
| CHEMBL4196024 | 2 | 47 | 11 | 11 | 14 | 0 | 11 |
| CHEMBL4765361 | 2 | 2 | 1 | 1 | 0 | 0 | 0 |
| CHEMBL5036341 | 2 | 5 | 0 | 0 | 0 | 0 | 5 |
| CHEMBL5143505 | 2 | 69 | 1 | 8 | 49 | 0 | 11 |
| CHEMBL5252526 | 2 | 1 | 1 | 0 | 0 | 0 | 0 |
| CHEMBL5380806 | 2 | 1 | 0 | 1 | 0 | 0 | 0 |
| CHEMBL5725729 | 2 | 18 | 0 | 18 | 0 | 0 | 0 |
| CHEMBL5728674 | 2 | 45 | 0 | 45 | 0 | 0 | 0 |
| CHEMBL5728830 | 2 | 13 | 0 | 0 | 0 | 0 | 13 |
| CHEMBL5728986 | 2 | 41 | 0 | 0 | 0 | 0 | 41 |
| CHEMBL5729139 | 2 | 136 | 0 | 136 | 0 | 0 | 0 |
| CHEMBL6078700 | 2 | 12 | 0 | 12 | 0 | 0 | 0 |
| 10.7270/Q21Z46Q0 | 3 | 11 | 0 | 11 | 0 | 0 | 0 |
| 10.7270/Q23R0R1P | 3 | 62 | 30 | 32 | 0 | 0 | 0 |
| 10.7270/Q26M38VB | 3 | 1 | 0 | 1 | 0 | 0 | 0 |
| 10.7270/Q2GF108D | 3 | 186 | 91 | 95 | 0 | 0 | 0 |
| 10.7270/Q2GT5RF2 | 3 | 3 | 0 | 0 | 3 | 0 | 0 |
| 10.7270/Q2KW5M7B | 3 | 19 | 0 | 0 | 19 | 0 | 0 |
| 10.7270/Q2NC63HJ | 3 | 19 | 19 | 0 | 0 | 0 | 0 |
| CHEMBL3785081 | 3 | 35 | 3 | 20 | 0 | 0 | 12 |
| CHEMBL3804755 | 3 | 60 | 0 | 20 | 0 | 0 | 40 |
| CHEMBL3860038 | 3 | 47 | 16 | 22 | 0 | 0 | 9 |
| CHEMBL3860065 | 3 | 15 | 0 | 11 | 0 | 0 | 4 |
| CHEMBL3997839 | 3 | 10 | 10 | 0 | 0 | 0 | 0 |
| CHEMBL4049460 | 3 | 72 | 20 | 22 | 10 | 0 | 20 |
| CHEMBL4177539 | 3 | 51 | 8 | 27 | 0 | 0 | 16 |
| CHEMBL4219138 | 3 | 44 | 0 | 25 | 0 | 0 | 19 |
| CHEMBL4680227 | 3 | 1 | 0 | 1 | 0 | 0 | 0 |
| CHEMBL4834452 | 3 | 7 | 0 | 0 | 0 | 0 | 7 |
| CHEMBL5046228 | 3 | 57 | 20 | 0 | 21 | 0 | 16 |
| CHEMBL5104233 | 3 | 3 | 0 | 3 | 0 | 0 | 0 |
| CHEMBL5120948 | 3 | 1 | 1 | 0 | 0 | 0 | 0 |
| CHEMBL5154786 | 3 | 27 | 0 | 6 | 0 | 0 | 21 |
| CHEMBL5236631 | 3 | 14 | 0 | 0 | 0 | 0 | 14 |
| CHEMBL5252534 | 3 | 39 | 10 | 20 | 0 | 0 | 9 |
| CHEMBL5257147 | 3 | 45 | 6 | 0 | 11 | 14 | 14 |
| CHEMBL5338765 | 3 | 69 | 14 | 0 | 49 | 0 | 6 |
| CHEMBL5380802 | 3 | 91 | 0 | 46 | 0 | 0 | 45 |
| CHEMBL5385853 | 3 | 5 | 0 | 5 | 0 | 0 | 0 |
| CHEMBL5528037 | 3 | 1 | 1 | 0 | 0 | 0 | 0 |
| CHEMBL5726416 | 3 | 22 | 0 | 22 | 0 | 0 | 0 |
| CHEMBL5727636 | 3 | 152 | 0 | 152 | 0 | 0 | 0 |
| CHEMBL5727702 | 3 | 4 | 0 | 4 | 0 | 0 | 0 |
| CHEMBL6087440 | 3 | 107 | 0 | 2 | 87 | 0 | 18 |
| CHEMBL6092226 | 3 | 54 | 17 | 15 | 15 | 0 | 7 |
| 10.7270/Q24Q80J9 | 4 | 5 | 0 | 5 | 0 | 0 | 0 |
| 10.7270/Q2F18WWF | 4 | 162 | 82 | 80 | 0 | 0 | 0 |
| 10.7270/Q2S46XH9 | 4 | 89 | 0 | 5 | 84 | 0 | 0 |
| 10.7270/Q2WS8WCB | 4 | 18 | 9 | 9 | 0 | 0 | 0 |
| 10.7270/Q2X35305 | 4 | 113 | 34 | 0 | 45 | 34 | 0 |
| 10.7270/Q2Z322V4 | 4 | 55 | 0 | 0 | 0 | 55 | 0 |
| CHEMBL3085739 | 4 | 23 | 1 | 22 | 0 | 0 | 0 |
| CHEMBL3351341 | 4 | 62 | 21 | 21 | 0 | 0 | 20 |
| CHEMBL3632511 | 4 | 10 | 0 | 5 | 0 | 0 | 5 |
| CHEMBL3638579 | 4 | 26 | 0 | 26 | 0 | 0 | 0 |
| CHEMBL3639181 | 4 | 43 | 0 | 43 | 0 | 0 | 0 |
| CHEMBL3734664 | 4 | 2 | 0 | 2 | 0 | 0 | 0 |
| CHEMBL3813644 | 4 | 4 | 0 | 4 | 0 | 0 | 0 |
| CHEMBL3826932 | 4 | 1 | 0 | 1 | 0 | 0 | 0 |
| CHEMBL4000215 | 4 | 42 | 0 | 23 | 0 | 0 | 19 |
| CHEMBL4270493 | 4 | 1 | 1 | 0 | 0 | 0 | 0 |
| CHEMBL4270496 | 4 | 7 | 2 | 5 | 0 | 0 | 0 |
| CHEMBL4382245 | 4 | 17 | 0 | 0 | 0 | 0 | 17 |
| CHEMBL4411272 | 4 | 50 | 0 | 27 | 0 | 0 | 23 |
| CHEMBL4725422 | 4 | 19 | 0 | 0 | 0 | 0 | 19 |
| CHEMBL4828755 | 4 | 13 | 0 | 0 | 10 | 0 | 3 |
| CHEMBL4842379 | 4 | 1 | 1 | 0 | 0 | 0 | 0 |
| CHEMBL5113487 | 4 | 45 | 0 | 0 | 41 | 0 | 4 |
| CHEMBL5150044 | 4 | 61 | 45 | 14 | 0 | 0 | 2 |
| CHEMBL5154883 | 4 | 70 | 0 | 16 | 42 | 0 | 12 |
| CHEMBL5329221 | 4 | 3 | 0 | 0 | 3 | 0 | 0 |
| CHEMBL5356962 | 4 | 33 | 0 | 0 | 23 | 0 | 10 |
| CHEMBL5370655 | 4 | 72 | 6 | 6 | 54 | 0 | 6 |
| CHEMBL5380860 | 4 | 11 | 4 | 5 | 0 | 0 | 2 |
| CHEMBL5705900 | 4 | 2 | 0 | 2 | 0 | 0 | 0 |
| CHEMBL5727085 | 4 | 170 | 0 | 170 | 0 | 0 | 0 |
| CHEMBL5727324 | 4 | 56 | 0 | 56 | 0 | 0 | 0 |
| CHEMBL5728771 | 4 | 48 | 0 | 0 | 0 | 0 | 48 |

### Chosen Epochs
| fold | config | seed | best_epoch | early_stop_epoch | best_inner_mae | seconds | missing_oof |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | U10 | 10 | 11 | 41 | 0.942184 | 5.237824 | 0 |
| 0 | U10 | 11 | 8 | 38 | 0.919414 | 5.894656 | 0 |
| 0 | U10 | 12 | 20 | 50 | 0.973317 | 6.600641 | 0 |
| 0 | U10 | 13 | 28 | 58 | 0.895107 | 8.231317 | 0 |
| 0 | U10 | 14 | 1 | 31 | 0.962396 | 4.224472 | 0 |
| 0 | U10 | 15 | 37 | 67 | 0.959943 | 9.743227 | 0 |
| 0 | U10 | 16 | 20 | 50 | 0.955369 | 6.801152 | 0 |
| 0 | U10 | 17 | 34 | 64 | 0.936405 | 9.043166 | 0 |
| 0 | U10 | 18 | 7 | 37 | 0.956180 | 5.445077 | 0 |
| 0 | U10 | 19 | 37 | 67 | 0.963676 | 10.063530 | 0 |
| 0 | M06 | 10 | 53 | 103 | 0.826416 | 31.090519 | 0 |
| 0 | M06 | 11 | 148 | 198 | 0.810380 | 57.959038 | 0 |
| 0 | M06 | 12 | 33 | 83 | 0.910783 | 23.550163 | 0 |
| 0 | M06 | 13 | 12 | 62 | 0.909098 | 17.134609 | 0 |
| 0 | M06 | 14 | 10 | 60 | 0.808833 | 17.262188 | 0 |
| 0 | M06 | 15 | 26 | 76 | 0.866116 | 22.082767 | 0 |
| 0 | M06 | 16 | 28 | 78 | 0.831299 | 22.228660 | 0 |
| 0 | M06 | 17 | 31 | 81 | 0.831623 | 24.474118 | 0 |
| 0 | M06 | 18 | 35 | 85 | 0.796881 | 25.330919 | 0 |
| 0 | M06 | 19 | 34 | 84 | 0.857514 | 24.901804 | 0 |
| 1 | U10 | 10 | 54 | 84 | 0.786014 | 12.125552 | 0 |
| 1 | U10 | 11 | 46 | 76 | 0.776223 | 9.698403 | 0 |
| 1 | U10 | 12 | 60 | 90 | 0.766236 | 11.068169 | 0 |
| 1 | U10 | 13 | 13 | 43 | 0.753844 | 5.853067 | 0 |
| 1 | U10 | 14 | 88 | 118 | 0.726827 | 15.495795 | 0 |
| 1 | U10 | 15 | 72 | 102 | 0.764356 | 14.703608 | 0 |
| 1 | U10 | 16 | 77 | 107 | 0.748252 | 15.958240 | 0 |
| 1 | U10 | 17 | 57 | 87 | 0.785775 | 12.673221 | 0 |
| 1 | U10 | 18 | 65 | 95 | 0.747387 | 13.422603 | 0 |
| 1 | U10 | 19 | 40 | 70 | 0.739916 | 10.165810 | 0 |
| 1 | M06 | 10 | 96 | 146 | 0.690580 | 40.701686 | 0 |
| 1 | M06 | 11 | 141 | 191 | 0.666984 | 53.898720 | 0 |
| 1 | M06 | 12 | 62 | 112 | 0.721428 | 30.562503 | 0 |
| 1 | M06 | 13 | 115 | 165 | 0.678671 | 40.887287 | 0 |
| 1 | M06 | 14 | 132 | 182 | 0.703883 | 46.393740 | 0 |
| 1 | M06 | 15 | 43 | 93 | 0.689027 | 23.574402 | 0 |
| 1 | M06 | 16 | 35 | 85 | 0.728376 | 23.677365 | 0 |
| 1 | M06 | 17 | 193 | 243 | 0.686213 | 67.916004 | 0 |
| 1 | M06 | 18 | 266 | 316 | 0.656652 | 87.343906 | 0 |
| 1 | M06 | 19 | 114 | 164 | 0.696787 | 45.111563 | 0 |
| 2 | U10 | 10 | 24 | 54 | 0.955451 | 7.572202 | 0 |
| 2 | U10 | 11 | 21 | 51 | 0.927095 | 6.975996 | 0 |
| 2 | U10 | 12 | 32 | 62 | 0.916293 | 9.251581 | 0 |
| 2 | U10 | 13 | 87 | 117 | 0.949947 | 16.716185 | 0 |
| 2 | U10 | 14 | 36 | 66 | 0.955451 | 8.815034 | 0 |
| 2 | U10 | 15 | 19 | 49 | 0.934405 | 7.172691 | 0 |
| 2 | U10 | 16 | 56 | 86 | 0.950913 | 11.700745 | 0 |
| 2 | U10 | 17 | 9 | 39 | 0.952865 | 5.148998 | 0 |
| 2 | U10 | 18 | 15 | 45 | 0.960959 | 6.466003 | 0 |
| 2 | U10 | 19 | 19 | 49 | 0.995862 | 7.038598 | 0 |
| 2 | M06 | 10 | 181 | 231 | 0.799447 | 68.791346 | 0 |
| 2 | M06 | 11 | 67 | 117 | 0.887292 | 33.389805 | 0 |
| 2 | M06 | 12 | 73 | 123 | 0.926913 | 41.412702 | 0 |
| 2 | M06 | 13 | 179 | 229 | 0.858700 | 79.711896 | 0 |
| 2 | M06 | 14 | 150 | 200 | 0.865719 | 76.440019 | 0 |
| 2 | M06 | 15 | 64 | 114 | 0.866760 | 44.100884 | 0 |
| 2 | M06 | 16 | 65 | 115 | 0.933720 | 45.603256 | 0 |
| 2 | M06 | 17 | 78 | 128 | 0.900866 | 46.630009 | 0 |
| 2 | M06 | 18 | 39 | 89 | 0.867298 | 38.242423 | 0 |
| 2 | M06 | 19 | 164 | 214 | 0.885988 | 82.193020 | 0 |
| 3 | U10 | 10 | 6 | 36 | 0.997229 | 8.646695 | 0 |
| 3 | U10 | 11 | 43 | 73 | 1.009068 | 15.169628 | 0 |
| 3 | U10 | 12 | 8 | 38 | 0.946099 | 8.000227 | 0 |
| 3 | U10 | 13 | 7 | 37 | 0.997036 | 8.685486 | 0 |
| 3 | U10 | 14 | 4 | 34 | 1.008502 | 7.565348 | 0 |
| 3 | U10 | 15 | 0 | 30 | 1.000380 | 6.187840 | 0 |
| 3 | U10 | 16 | 14 | 44 | 0.980143 | 9.231255 | 0 |
| 3 | U10 | 17 | 0 | 30 | 0.975700 | 5.870186 | 0 |
| 3 | U10 | 18 | 7 | 37 | 0.982455 | 7.876934 | 0 |
| 3 | U10 | 19 | 3 | 33 | 0.999037 | 6.861406 | 0 |
| 3 | M06 | 10 | 80 | 130 | 0.824086 | 52.531781 | 0 |
| 3 | M06 | 11 | 143 | 193 | 0.836423 | 82.358529 | 0 |
| 3 | M06 | 12 | 4 | 54 | 0.842627 | 22.359194 | 0 |
| 3 | M06 | 13 | 61 | 111 | 0.854198 | 46.293405 | 0 |
| 3 | M06 | 14 | 161 | 211 | 0.905478 | 89.408200 | 0 |
| 3 | M06 | 15 | 165 | 215 | 0.871645 | 84.288760 | 0 |
| 3 | M06 | 16 | 55 | 105 | 0.887233 | 42.252711 | 0 |
| 3 | M06 | 17 | 26 | 76 | 0.918200 | 29.571948 | 0 |
| 3 | M06 | 18 | 8 | 58 | 0.821651 | 22.290844 | 0 |
| 3 | M06 | 19 | 11 | 61 | 0.907098 | 24.495216 | 0 |
| 4 | U10 | 10 | 8 | 38 | 0.895886 | 7.837239 | 55 |
| 4 | U10 | 11 | 3 | 33 | 0.899152 | 6.610385 | 55 |
| 4 | U10 | 12 | 8 | 38 | 0.860728 | 7.886035 | 55 |
| 4 | U10 | 13 | 15 | 45 | 0.866203 | 8.355712 | 55 |
| 4 | U10 | 14 | 6 | 36 | 0.910770 | 7.124975 | 55 |
| 4 | U10 | 15 | 34 | 64 | 0.872064 | 13.562843 | 55 |
| 4 | U10 | 16 | 10 | 40 | 0.879552 | 7.984028 | 55 |
| 4 | U10 | 17 | 10 | 40 | 0.878653 | 8.288068 | 55 |
| 4 | U10 | 18 | 6 | 36 | 0.866707 | 8.604088 | 55 |
| 4 | U10 | 19 | 22 | 52 | 0.890935 | 11.485833 | 55 |
| 4 | M06 | 10 | 75 | 125 | 0.817090 | 48.414025 | 55 |
| 4 | M06 | 11 | 56 | 106 | 0.800740 | 41.405096 | 55 |
| 4 | M06 | 12 | 89 | 139 | 0.828815 | 51.110481 | 55 |
| 4 | M06 | 13 | 40 | 90 | 0.821987 | 32.457167 | 55 |
| 4 | M06 | 14 | 172 | 222 | 0.836531 | 83.049376 | 55 |
| 4 | M06 | 15 | 115 | 165 | 0.795131 | 57.454484 | 55 |
| 4 | M06 | 16 | 68 | 118 | 0.851213 | 46.408913 | 55 |
| 4 | M06 | 17 | 25 | 75 | 0.827890 | 27.337556 | 55 |
| 4 | M06 | 18 | 14 | 64 | 0.807742 | 23.563863 | 55 |
| 4 | M06 | 19 | 22 | 72 | 0.852232 | 27.042786 | 55 |

### Missing Predictions and Exclusions
Rows are excluded only when a genotype is absent from that fold's fit-only genotype map. Counts are per fold/config and identical across seeds.
| fold | config | missing_fit | missing_inner | missing_oof |
| --- | --- | --- | --- | --- |
| 0 | M06 | 0 | 55 | 0 |
| 0 | U10 | 0 | 55 | 0 |
| 1 | M06 | 0 | 0 | 0 |
| 1 | U10 | 0 | 0 | 0 |
| 2 | M06 | 0 | 0 | 0 |
| 2 | U10 | 0 | 0 | 0 |
| 3 | M06 | 0 | 0 | 0 |
| 3 | U10 | 0 | 0 | 0 |
| 4 | M06 | 0 | 14 | 55 |
| 4 | U10 | 0 | 14 | 55 |

### Potency Metrics by Fold
| fold | model | n | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- |
| 0 | train_mean | 1334 | 1.014815 | 1.585712 | NA |
| 0 | train_class_mean | 1334 | 0.993293 | 1.460532 | 0.310718 |
| 0 | U10 | 1334 | 0.916656 | 1.331195 | 0.405164 |
| 0 | M06 | 1334 | 1.016536 | 1.629823 | 0.268286 |
| 0 | blend_U10_M06_w0.5 | 1334 | 0.945142 | 1.399070 | 0.368751 |
| 1 | train_mean | 1334 | 1.084680 | 1.645527 | NA |
| 1 | train_class_mean | 1334 | 0.856749 | 1.157980 | 0.549222 |
| 1 | U10 | 1334 | 0.818588 | 1.055023 | 0.579504 |
| 1 | M06 | 1334 | 0.794780 | 1.041036 | 0.622036 |
| 1 | blend_U10_M06_w0.5 | 1334 | 0.784585 | 0.957497 | 0.657278 |
| 2 | train_mean | 1334 | 1.081082 | 1.712757 | NA |
| 2 | train_class_mean | 1334 | 1.158745 | 1.955163 | 0.024334 |
| 2 | U10 | 1334 | 1.087813 | 2.014778 | 0.187460 |
| 2 | M06 | 1334 | 0.935484 | 1.483738 | 0.427411 |
| 2 | blend_U10_M06_w0.5 | 1334 | 0.992264 | 1.679215 | 0.326632 |
| 3 | train_mean | 1334 | 0.866056 | 1.178419 | NA |
| 3 | train_class_mean | 1334 | 0.844051 | 1.148559 | 0.252700 |
| 3 | U10 | 1334 | 0.748821 | 0.943942 | 0.494198 |
| 3 | M06 | 1334 | 0.703230 | 0.874175 | 0.569296 |
| 3 | blend_U10_M06_w0.5 | 1334 | 0.706502 | 0.864817 | 0.562221 |
| 4 | train_mean | 1334 | 1.185670 | 2.314600 | NA |
| 4 | train_class_mean | 1334 | 1.129417 | 2.078751 | 0.331627 |
| 4 | U10 | 1279 | 0.937639 | 1.618323 | 0.572064 |
| 4 | M06 | 1279 | 0.907446 | 1.588685 | 0.594202 |
| 4 | blend_U10_M06_w0.5 | 1279 | 0.903926 | 1.544905 | 0.619094 |

### Potency Pooled OOF Metrics
| model | n | mae | mse | pearson |
| --- | --- | --- | --- | --- |
| U10 | 6615 | 0.901606 | 1.390776 | 0.417683 |
| M06 | 6615 | 0.871196 | 1.321287 | 0.471615 |
| blend_U10_M06_w0.5 | 6615 | 0.866173 | 1.286974 | 0.478057 |
| train_mean | 6670 | 1.046461 | 1.687403 | -0.152236 |
| train_class_mean | 6670 | 0.996451 | 1.560197 | 0.258929 |

### Fold Variability
SD is across the five outer folds.
| model | mae_mean | mae_sd | mse_mean | mse_sd | pearson_mean | pearson_sd |
| --- | --- | --- | --- | --- | --- | --- |
| train_mean | 1.046461 | 0.117883 | 1.687403 | 0.407792 | NA | NA |
| train_class_mean | 0.996451 | 0.147285 | 1.560197 | 0.437622 | 0.293720 | 0.187922 |
| U10 | 0.901903 | 0.128873 | 1.392652 | 0.435052 | 0.447678 | 0.161659 |
| M06 | 0.871495 | 0.123108 | 1.323492 | 0.343334 | 0.496246 | 0.147867 |
| blend_U10_M06_w0.5 | 0.866484 | 0.118016 | 1.289101 | 0.360450 | 0.506795 | 0.149869 |

### Matched-Pair Selectivity by Fold
| fold | model | wt_mode | n | n_pairs | n_papers | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | train_mean | predicted_wt | 237 | 237 | 14 | 1.232785 | 2.313813 | NA |
| 0 | train_mean | measured_wt | 237 | 237 | 14 | 1.056627 | 1.645047 | 0.370965 |
| 0 | train_class_mean | predicted_wt | 237 | 237 | 14 | 0.915763 | 1.405190 | -0.027140 |
| 0 | train_class_mean | measured_wt | 237 | 237 | 14 | 1.136118 | 1.794088 | 0.360086 |
| 0 | U10 | predicted_wt | 237 | 237 | 14 | 0.832656 | 1.180725 | 0.291876 |
| 0 | U10 | measured_wt | 237 | 237 | 14 | 0.786311 | 1.043828 | 0.571947 |
| 0 | M06 | predicted_wt | 237 | 237 | 14 | 0.843243 | 1.372479 | 0.187655 |
| 0 | M06 | measured_wt | 237 | 237 | 14 | 0.716254 | 0.932465 | 0.654728 |
| 0 | blend_U10_M06_w0.5 | predicted_wt | 237 | 237 | 14 | 0.824690 | 1.221782 | 0.260107 |
| 0 | blend_U10_M06_w0.5 | measured_wt | 237 | 237 | 14 | 0.733261 | 0.933997 | 0.626571 |
| 0 | train_class_delta | class_mean_delta | 237 | 237 | 14 | 0.915763 | 1.405190 | -0.027140 |
| 0 | zero_delta | zero_delta | 237 | 237 | 14 | 1.232785 | 2.313813 | NA |
| 1 | train_mean | predicted_wt | 238 | 238 | 11 | 0.889847 | 1.510041 | NA |
| 1 | train_mean | measured_wt | 238 | 238 | 11 | 0.887439 | 1.219618 | 0.492321 |
| 1 | train_class_mean | predicted_wt | 238 | 238 | 11 | 0.790570 | 1.096128 | 0.330469 |
| 1 | train_class_mean | measured_wt | 238 | 238 | 11 | 0.857897 | 1.130888 | 0.534030 |
| 1 | U10 | predicted_wt | 238 | 238 | 11 | 0.763562 | 0.972707 | 0.460710 |
| 1 | U10 | measured_wt | 238 | 238 | 11 | 0.785576 | 1.032264 | 0.605931 |
| 1 | M06 | predicted_wt | 238 | 238 | 11 | 0.674586 | 0.764410 | 0.633119 |
| 1 | M06 | measured_wt | 238 | 238 | 11 | 0.759808 | 0.883938 | 0.661281 |
| 1 | blend_U10_M06_w0.5 | predicted_wt | 238 | 238 | 11 | 0.706241 | 0.795418 | 0.586461 |
| 1 | blend_U10_M06_w0.5 | measured_wt | 238 | 238 | 11 | 0.746612 | 0.863532 | 0.655664 |
| 1 | train_class_delta | class_mean_delta | 238 | 238 | 11 | 0.790570 | 1.096128 | 0.330469 |
| 1 | zero_delta | zero_delta | 238 | 238 | 11 | 0.889847 | 1.510041 | NA |
| 2 | train_mean | predicted_wt | 156 | 156 | 7 | 0.761996 | 0.999396 | NA |
| 2 | train_mean | measured_wt | 156 | 156 | 7 | 0.811818 | 1.051783 | 0.559986 |
| 2 | train_class_mean | predicted_wt | 156 | 156 | 7 | 1.098852 | 1.792235 | 0.166215 |
| 2 | train_class_mean | measured_wt | 156 | 156 | 7 | 0.835512 | 1.026483 | 0.584585 |
| 2 | U10 | predicted_wt | 156 | 156 | 7 | 1.110330 | 1.838759 | 0.314993 |
| 2 | U10 | measured_wt | 156 | 156 | 7 | 0.760231 | 0.908116 | 0.651091 |
| 2 | M06 | predicted_wt | 156 | 156 | 7 | 1.030612 | 1.519937 | 0.429852 |
| 2 | M06 | measured_wt | 156 | 156 | 7 | 0.719141 | 0.752494 | 0.724368 |
| 2 | blend_U10_M06_w0.5 | predicted_wt | 156 | 156 | 7 | 1.056419 | 1.630133 | 0.392358 |
| 2 | blend_U10_M06_w0.5 | measured_wt | 156 | 156 | 7 | 0.708020 | 0.738751 | 0.714805 |
| 2 | train_class_delta | class_mean_delta | 156 | 156 | 7 | 1.098852 | 1.792235 | 0.166215 |
| 2 | zero_delta | zero_delta | 156 | 156 | 7 | 0.761996 | 0.999396 | NA |
| 3 | train_mean | predicted_wt | 354 | 354 | 15 | 1.157764 | 1.994851 | NA |
| 3 | train_mean | measured_wt | 354 | 354 | 15 | 0.754924 | 0.942053 | 0.708994 |
| 3 | train_class_mean | predicted_wt | 354 | 354 | 15 | 1.031497 | 1.972691 | -0.218601 |
| 3 | train_class_mean | measured_wt | 354 | 354 | 15 | 0.738307 | 0.893433 | 0.707687 |
| 3 | U10 | predicted_wt | 354 | 354 | 15 | 0.939732 | 1.487852 | 0.333121 |
| 3 | U10 | measured_wt | 354 | 354 | 15 | 0.748669 | 0.912987 | 0.742753 |
| 3 | M06 | predicted_wt | 354 | 354 | 15 | 0.857923 | 1.241385 | 0.494164 |
| 3 | M06 | measured_wt | 354 | 354 | 15 | 0.732092 | 0.882456 | 0.769007 |
| 3 | blend_U10_M06_w0.5 | predicted_wt | 354 | 354 | 15 | 0.868117 | 1.301594 | 0.459590 |
| 3 | blend_U10_M06_w0.5 | measured_wt | 354 | 354 | 15 | 0.720851 | 0.857923 | 0.764190 |
| 3 | train_class_delta | class_mean_delta | 354 | 354 | 15 | 1.031497 | 1.972691 | -0.218601 |
| 3 | zero_delta | zero_delta | 354 | 354 | 15 | 1.157764 | 1.994851 | NA |
| 4 | train_mean | predicted_wt | 185 | 185 | 11 | 1.508520 | 2.810718 | NA |
| 4 | train_mean | measured_wt | 185 | 185 | 11 | 1.164937 | 2.277868 | 0.377923 |
| 4 | train_class_mean | predicted_wt | 185 | 185 | 11 | 1.022835 | 1.565006 | -0.294333 |
| 4 | train_class_mean | measured_wt | 185 | 185 | 11 | 1.148254 | 2.176969 | 0.360914 |
| 4 | U10 | predicted_wt | 185 | 185 | 11 | 0.887167 | 1.060410 | 0.582560 |
| 4 | U10 | measured_wt | 185 | 185 | 11 | 1.021411 | 2.088184 | 0.505895 |
| 4 | M06 | predicted_wt | 185 | 185 | 11 | 0.726259 | 0.788582 | 0.638662 |
| 4 | M06 | measured_wt | 185 | 185 | 11 | 1.003172 | 1.969894 | 0.510398 |
| 4 | blend_U10_M06_w0.5 | predicted_wt | 185 | 185 | 11 | 0.763512 | 0.815522 | 0.681152 |
| 4 | blend_U10_M06_w0.5 | measured_wt | 185 | 185 | 11 | 0.991804 | 1.984923 | 0.512769 |
| 4 | train_class_delta | class_mean_delta | 185 | 185 | 11 | 1.022835 | 1.565006 | -0.294333 |
| 4 | zero_delta | zero_delta | 185 | 185 | 11 | 1.508520 | 2.810718 | NA |

### Matched-Pair Selectivity Pooled OOF
| model | wt_mode | n | n_pairs | n_papers | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | predicted_wt | 1170 | 1170 | 58 | 0.896641 | 1.300050 | 0.332299 |
| U10 | measured_wt | 1170 | 1170 | 58 | 0.808469 | 1.148926 | 0.659564 |
| M06 | predicted_wt | 1170 | 1170 | 58 | 0.819862 | 1.136457 | 0.456370 |
| M06 | measured_wt | 1170 | 1170 | 58 | 0.775658 | 1.047504 | 0.692426 |
| blend_U10_M06_w0.5 | predicted_wt | 1170 | 1170 | 58 | 0.834958 | 1.149409 | 0.435008 |
| blend_U10_M06_w0.5 | measured_wt | 1170 | 1170 | 58 | 0.769737 | 1.036785 | 0.687218 |
| train_mean | predicted_wt | 1170 | 1170 | 58 | 1.121154 | 1.957119 | NA |
| train_mean | measured_wt | 1170 | 1170 | 58 | 0.915411 | 1.366765 | 0.572156 |
| train_class_mean | predicted_wt | 1170 | 1170 | 58 | 0.966655 | 1.590903 | -0.175042 |
| train_class_mean | measured_wt | 1170 | 1170 | 58 | 0.920997 | 1.344869 | 0.566887 |
| zero_delta | zero_delta | 1170 | 1170 | 58 | 1.121154 | 1.957119 | NA |

### Outputs
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/paper_to_fold.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/U10_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold0/M06_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/U10_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold1/M06_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/U10_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold2/M06_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/U10_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold3/M06_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/U10_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed10_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed10_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed11_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed11_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed12_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed12_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed13_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed13_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed14_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed14_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed15_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed15_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed15_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed16_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed16_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed16_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed17_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed17_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed17_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed18_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed18_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed18_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed19_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed19_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold4/M06_seed19_checkpoint.pt`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/all_seed_oof_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/chosen_epochs.csv`
- `h3_selectivity/outputs/models_run1/h1_cv_part_a/ensemble_oof_predictions.csv`

## Final test: pending

Part B was not run. No validation/test scoring was performed in this run.

### Final Test Preparation - Stage 1 Audit

- Date: 2026-12-02.
- Status: complete; stopped after Stage 1 as requested.
- Original U10 checkpoints: not found.
- Original M06 checkpoints: not found.
- Original U10/M06 saved preprocessing: not found.
- Checkpoint search found only Step1 artifacts, which are not the original U10/M06 ensembles:
- `h3_selectivity/outputs/models/h1_embeddings/step1/step1_best_checkpoint.pt`
- `h3_selectivity/outputs/models/h1_embeddings/step1_backup_before_unimol/step1_best_checkpoint.pt`
- U10/M06 result ledgers are available and will be used to reconstruct fixed configs if approved:
- `h3_selectivity/outputs/models/h1_embeddings/h1_search_v2.csv`
- `h3_selectivity/outputs/models/h1_embeddings/h1_ensemble.csv`
- Existing safe Uni-Mol cache is available and preserved:
- `h3_selectivity/outputs/models/h1_embeddings/unimol/unimol_cls_safe.npz`
- Safe cache SHA256: `6ad2d40a83c4dc8d34f843fead65b854027162881e37af9cc0c2cb217c20b37c`.
- Safe cache shape: `(4016, 512)`.
- Safe cache metadata: `unimol_tools_version=0.1.6`, `UniMolRepr`, `use_cuda=false`, `remove_hs=false`, `repeat_first5_allclose=true`.
- Local Uni-Mol weights file is present at `.venv/lib/python3.11/site-packages/unimol_tools/weights/mol_pre_all_h_220816.pt`.
- Conclusion: retraining will be required unless original U10/M06 checkpoints and preprocessing are supplied before Stage 3.
- Next stage, if approved: re-embed 20 cached molecules first, compare against `unimol_cls_safe.npz`, and stop on unexplained reproducibility differences before writing a new extended cache.

### Final Test Preparation - Stage 2 Uni-Mol Cache

- Status: complete.
- Rechecked cached molecules: 20.
- Recheck max absolute difference: `0.0`.
- Recheck `np.allclose` default tolerance passed: `True`.
- Original safe cache: `h3_selectivity/outputs/models/h1_embeddings/unimol/unimol_cls_safe.npz`.
- Original safe cache SHA256: `6ad2d40a83c4dc8d34f843fead65b854027162881e37af9cc0c2cb217c20b37c`.
- H1 test unique molecules found label-free: 500.
- H1 test missing from old cache: 421.
- H3 test unique molecules found label-free: 172.
- H3 test missing from old cache: 154.
- Union missing molecules embedded: 421.
- New extended cache: `h3_selectivity/outputs/models_run1/h1_final_prep/unimol_cls_safe_extended_test_label_free.npz`.
- New extended cache SHA256: `eaf3fa6e059c068a7ad38e17ddc39be9187cf0dd169ffc0240bbf52b44c31fbe`.
- New extended cache shape: `[4437, 512]`.

### Final Test Preparation - Stage 3 Fixed Ensemble Checkpoints

- Status: complete; stopped before Stage 4 as requested.
- Procedure: reconstructed U10 and M06 from `h1_search_v2.csv` using the original train/validation early-stopping loop from `tune_h1_v2.py`/`tune_h1_ens.py`.
- Seeds: 10-19 for each config; 20 model fits total.
- Test rows were not used for fitting scalers, maps, or models, and no test scoring was run.
- Each checkpoint stores restored best-validation weights, full config, fitted preprocessing, category maps, and reload-verification metadata.

| config | seed | best_epoch | early_stop_epoch | val_mae | val_mse | reload_max_abs_diff | checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | 10 | 39 | 69 | 0.807077 | 1.127979 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed10_best.pt` |
| U10 | 11 | 16 | 46 | 0.830740 | 1.151022 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed11_best.pt` |
| U10 | 12 | 37 | 67 | 0.804906 | 1.108601 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed12_best.pt` |
| U10 | 13 | 20 | 50 | 0.816192 | 1.144977 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed13_best.pt` |
| U10 | 14 | 52 | 82 | 0.824612 | 1.192049 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed14_best.pt` |
| U10 | 15 | 39 | 69 | 0.799788 | 1.095947 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed15_best.pt` |
| U10 | 16 | 33 | 63 | 0.826392 | 1.158010 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed16_best.pt` |
| U10 | 17 | 35 | 65 | 0.846014 | 1.219870 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed17_best.pt` |
| U10 | 18 | 42 | 72 | 0.810726 | 1.170606 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed18_best.pt` |
| U10 | 19 | 26 | 56 | 0.823251 | 1.154730 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed19_best.pt` |
| M06 | 10 | 18 | 68 | 0.802345 | 1.132740 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed10_best.pt` |
| M06 | 11 | 16 | 66 | 0.822193 | 1.172566 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed11_best.pt` |
| M06 | 12 | 36 | 86 | 0.840063 | 1.230294 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed12_best.pt` |
| M06 | 13 | 20 | 70 | 0.803398 | 1.112466 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed13_best.pt` |
| M06 | 14 | 23 | 73 | 0.799453 | 1.136832 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed14_best.pt` |
| M06 | 15 | 6 | 56 | 0.824201 | 1.144867 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed15_best.pt` |
| M06 | 16 | 14 | 64 | 0.816257 | 1.126416 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed16_best.pt` |
| M06 | 17 | 17 | 67 | 0.845121 | 1.212788 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed17_best.pt` |
| M06 | 18 | 27 | 77 | 0.836829 | 1.194430 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed18_best.pt` |
| M06 | 19 | 19 | 69 | 0.819509 | 1.166122 | 0 | `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed19_best.pt` |

### Final Test Preparation - Stage 4 Validation Reproduction

- Status: passed.
- Loaded the 20 saved Stage 3 checkpoints and fitted preprocessing metadata.
- Used the Stage 3 eval-mode validation prediction arrays saved after restoring best-validation weights and verified by checkpoint reload.
- Averaged U10 seeds 10-19, averaged M06 seeds 10-19, then formed the fixed 50/50 blend.
- No retraining, test label reading, or test scoring was performed.

| model | actual_mae | reference_mae | abs_diff_mae | actual_mse | reference_mse | abs_diff_mse | pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | 0.7811712237 | 0.7811712561 | 0.0000000325 | 1.0630050383 | 1.0630050662 | 0.0000000279 | True |
| M06 | 0.7961347479 | 0.7961347449 | 0.0000000031 | 1.1024761246 | 1.1024761203 | 0.0000000043 | True |
| blend_U10_M06_w0.5 | 0.7670378952 | 0.7670379129 | 0.0000000177 | 1.0195799658 | 1.0195799845 | 0.0000000187 | True |

Loaded checkpoints:
- U10 seed 10: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed10_best.pt`; best_epoch=39; early_stop_epoch=69
- U10 seed 11: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed11_best.pt`; best_epoch=16; early_stop_epoch=46
- U10 seed 12: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed12_best.pt`; best_epoch=37; early_stop_epoch=67
- U10 seed 13: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed13_best.pt`; best_epoch=20; early_stop_epoch=50
- U10 seed 14: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed14_best.pt`; best_epoch=52; early_stop_epoch=82
- U10 seed 15: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed15_best.pt`; best_epoch=39; early_stop_epoch=69
- U10 seed 16: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed16_best.pt`; best_epoch=33; early_stop_epoch=63
- U10 seed 17: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed17_best.pt`; best_epoch=35; early_stop_epoch=65
- U10 seed 18: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed18_best.pt`; best_epoch=42; early_stop_epoch=72
- U10 seed 19: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/U10/U10_seed19_best.pt`; best_epoch=26; early_stop_epoch=56
- M06 seed 10: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed10_best.pt`; best_epoch=18; early_stop_epoch=68
- M06 seed 11: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed11_best.pt`; best_epoch=16; early_stop_epoch=66
- M06 seed 12: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed12_best.pt`; best_epoch=36; early_stop_epoch=86
- M06 seed 13: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed13_best.pt`; best_epoch=20; early_stop_epoch=70
- M06 seed 14: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed14_best.pt`; best_epoch=23; early_stop_epoch=73
- M06 seed 15: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed15_best.pt`; best_epoch=6; early_stop_epoch=56
- M06 seed 16: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed16_best.pt`; best_epoch=14; early_stop_epoch=64
- M06 seed 17: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed17_best.pt`; best_epoch=17; early_stop_epoch=67
- M06 seed 18: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed18_best.pt`; best_epoch=27; early_stop_epoch=77
- M06 seed 19: `h3_selectivity/outputs/models_run1/h1_final_prep/stage3_fixed_ensembles/M06/M06_seed19_best.pt`; best_epoch=19; early_stop_epoch=69

## Final Held-Out Test Evaluation

- Status: stopped before scoring.
- Reason: unknown genotype category in the held-out test data is absent from the saved Stage 3 category maps.
- Missing `group_map` genotype: `Ex19del+L858R+T790M`.
- Missing `geno_map` genotype: `Ex19del+L858R+T790M`.
- No fallback category was invented, no rows were dropped, and no test metrics were computed.
- No model weights, preprocessing, blend weights, or settings were changed.
- Superseded by the approved inference-only unknown-genotype class-gate path below.

## Final Held-Out Test Evaluation

- Status: complete; inference only.
- Reused verified Stage 3 checkpoints, saved preprocessing/category maps, and the Stage 2 extended Uni-Mol cache.
- No retraining, tuning, installs, downloads, commits, pushes, or model changes were performed.
- Input-buffer tensors were rebuilt for the approved test molecule universe; learned weights and saved preprocessing/maps were reused.
- Validation unchanged check max absolute difference: `0.0`.
- Unknown-genotype class source: `h1_test_final_capped_15pct.csv class column; 4 rows in document CHEMBL5726142, all T790M-like-3S; not present in train/validation or H3 test`.
- Unknown-genotype affected rows: H1 test `4`, H3 test `0`.

### Counts and Exclusions
| item | expected | scored | missing_predictions | exclusions |
| --- | --- | --- | --- | --- |
| H1 test rows | 734 | 734 | 0 | 0 |
| H3 test exact single rows | 456 | 456 | 0 | 0 |
| H3 test mutant-WT pairs | 196 | 196 | 0 | 0 |

### H1 Test Overall Metrics
| model | n | mae | mse | pearson | mae_boot_lo | mae_boot_hi | rmse_boot_lo | rmse_boot_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | 734 | 0.853111 | 1.200890 | 0.382054 | 0.743117 | 0.973250 | 0.972382 | 1.227257 |
| M06 | 734 | 0.801170 | 1.000091 | 0.482475 | 0.717604 | 0.904101 | 0.900850 | 1.121857 |
| blend_U10_M06_w0.5 | 734 | 0.804889 | 1.037093 | 0.467841 | 0.709329 | 0.917526 | 0.905803 | 1.148448 |
| train_global_mean | 734 | 0.939711 | 1.292182 | NA | 0.862355 | 1.025566 | 1.040565 | 1.247145 |
| train_class_mean | 734 | 1.017738 | 1.581688 | -0.029162 | 0.882592 | 1.162634 | 1.102735 | 1.411814 |

### H1 Test Per-Class Metrics
| stratum | model | n | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- |
| Classical-Like | U10 | 111 | 0.894477 | 1.357966 | 0.345643 |
| Classical-Like | M06 | 111 | 0.842940 | 1.217636 | 0.434866 |
| Classical-Like | blend_U10_M06_w0.5 | 111 | 0.829009 | 1.210177 | 0.462006 |
| Classical-Like | train_global_mean | 111 | 0.980011 | 1.516422 | NA |
| Classical-Like | train_class_mean | 111 | 0.986424 | 1.547174 | NA |
| T790M-like-3S | U10 | 232 | 0.713371 | 0.922280 | 0.420374 |
| T790M-like-3S | M06 | 232 | 0.682983 | 0.759736 | 0.559277 |
| T790M-like-3S | blend_U10_M06_w0.5 | 232 | 0.682280 | 0.785935 | 0.534905 |
| T790M-like-3S | train_global_mean | 232 | 0.834877 | 1.102789 | NA |
| T790M-like-3S | train_class_mean | 232 | 0.841290 | 1.117098 | NA |
| T790M-like-3R | U10 | 129 | 0.717948 | 0.758365 | 0.587439 |
| T790M-like-3R | M06 | 129 | 0.640289 | 0.655316 | 0.673363 |
| T790M-like-3R | blend_U10_M06_w0.5 | 129 | 0.665455 | 0.663306 | 0.666972 |
| T790M-like-3R | train_global_mean | 129 | 0.896379 | 1.161389 | NA |
| T790M-like-3R | train_class_mean | 129 | 1.039574 | 1.504433 | NA |
| PACC | U10 | 0 | NA | NA | NA |
| PACC | M06 | 0 | NA | NA | NA |
| PACC | blend_U10_M06_w0.5 | 0 | NA | NA | NA |
| PACC | train_global_mean | 0 | NA | NA | NA |
| PACC | train_class_mean | 0 | NA | NA | NA |
| WT | U10 | 262 | 1.025875 | 1.598935 | 0.402359 |
| WT | M06 | 262 | 0.967340 | 1.290515 | 0.430358 |
| WT | blend_U10_M06_w0.5 | 262 | 0.971891 | 1.370204 | 0.465878 |
| WT | train_global_mean | 262 | 1.036803 | 1.429285 | NA |
| WT | train_class_mean | 262 | 1.176498 | 2.045742 | NA |

### H1 Test Seen vs Unseen Compound Metrics
| stratum | model | n | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- |
| seen_compound | U10 | 68 | 0.426948 | 0.479538 | 0.668786 |
| seen_compound | M06 | 68 | 0.418451 | 0.377818 | 0.711743 |
| seen_compound | blend_U10_M06_w0.5 | 68 | 0.412114 | 0.413169 | 0.695278 |
| seen_compound | train_global_mean | 68 | 0.733869 | 0.762311 | NA |
| seen_compound | train_class_mean | 68 | 0.805580 | 0.987754 | -0.193309 |
| unseen_compound | U10 | 666 | 0.896623 | 1.274542 | 0.359522 |
| unseen_compound | M06 | 666 | 0.840247 | 1.063627 | 0.466052 |
| unseen_compound | blend_U10_M06_w0.5 | 666 | 0.844992 | 1.100797 | 0.453439 |
| unseen_compound | train_global_mean | 666 | 0.960728 | 1.346283 | NA |
| unseen_compound | train_class_mean | 666 | 1.039400 | 1.642330 | -0.022666 |

### H1 Test Paired Paper Bootstrap Comparisons
| comparison | mae_diff | lo | hi | n_docs |
| --- | --- | --- | --- | --- |
| blend_U10_M06_w0.5 - U10 | -0.048222 | -0.079192 | -0.015421 | 69 |
| blend_U10_M06_w0.5 - M06 | 0.003718 | -0.034275 | 0.039128 | 69 |
| blend_U10_M06_w0.5 - train_class_mean | -0.212850 | -0.306858 | -0.120772 | 69 |
| U10 - train_class_mean | -0.164627 | -0.257759 | -0.075460 | 69 |
| M06 - train_class_mean | -0.216568 | -0.326040 | -0.107315 | 69 |

### H3 Test Matched-Pair Selectivity
| model | wt_mode | n | n_pairs | n_papers | mae | mse | pearson | mae_boot_lo | mae_boot_hi | rmse_boot_lo | rmse_boot_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | predicted_wt | 196 | 196 | 22 | 0.912669 | 1.297699 | 0.453710 | 0.756895 | 1.074760 | 0.957824 | 1.310919 |
| U10 | measured_wt | 196 | 196 | 22 | 0.683117 | 0.740452 | 0.738899 | 0.594732 | 0.780813 | 0.756458 | 0.961850 |
| M06 | predicted_wt | 196 | 196 | 22 | 0.862821 | 1.138889 | 0.504893 | 0.715717 | 1.031108 | 0.889965 | 1.259494 |
| M06 | measured_wt | 196 | 196 | 22 | 0.664402 | 0.682396 | 0.746822 | 0.578472 | 0.768426 | 0.725569 | 0.930912 |
| blend_U10_M06_w0.5 | predicted_wt | 196 | 196 | 22 | 0.877334 | 1.177238 | 0.499205 | 0.732062 | 1.037352 | 0.908330 | 1.261320 |
| blend_U10_M06_w0.5 | measured_wt | 196 | 196 | 22 | 0.647837 | 0.664995 | 0.756327 | 0.566071 | 0.748654 | 0.718146 | 0.915316 |
| train_global_mean | predicted_wt | 196 | 196 | 22 | 1.059396 | 1.629915 | 0.057257 | 0.911524 | 1.244122 | 1.110014 | 1.466020 |
| train_global_mean | measured_wt | 196 | 196 | 22 | 0.794352 | 0.946552 | 0.671552 | 0.674152 | 0.925443 | 0.837897 | 1.109209 |
| train_class_mean | predicted_wt | 196 | 196 | 22 | 0.992185 | 1.639550 | 0.210669 | 0.734127 | 1.261990 | 0.986715 | 1.529777 |
| train_class_mean | measured_wt | 196 | 196 | 22 | 0.740211 | 0.849140 | 0.702530 | 0.642397 | 0.850824 | 0.793200 | 1.045280 |

### H3 Test Selectivity Paired Paper Bootstrap Comparisons
| comparison | mae_diff | lo | hi | n_docs |
| --- | --- | --- | --- | --- |
| predicted_wt blend_U10_M06_w0.5 - U10 | -0.035336 | -0.070827 | 0.005209 | 22 |
| predicted_wt blend_U10_M06_w0.5 - M06 | 0.014513 | -0.028396 | 0.053617 | 22 |
| predicted_wt blend_U10_M06_w0.5 - train_class_mean | -0.114852 | -0.319162 | 0.081129 | 22 |
| predicted_wt U10 - train_class_mean | -0.079516 | -0.265096 | 0.096312 | 22 |
| predicted_wt M06 - train_class_mean | -0.129364 | -0.354922 | 0.087235 | 22 |
| measured_wt blend_U10_M06_w0.5 - U10 | -0.035279 | -0.074969 | 0.003623 | 22 |
| measured_wt blend_U10_M06_w0.5 - M06 | -0.016564 | -0.058318 | 0.029469 | 22 |
| measured_wt blend_U10_M06_w0.5 - train_class_mean | -0.092374 | -0.216434 | 0.043074 | 22 |
| measured_wt U10 - train_class_mean | -0.057094 | -0.197298 | 0.080065 | 22 |
| measured_wt M06 - train_class_mean | -0.075809 | -0.197615 | 0.068148 | 22 |

### Raw Prediction Files
- `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h3_test_single_row_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h3_test_pair_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/final_test_eval_summary.json`

## Train-Dev Diagnostic

- Source rows: original H1 training partition only for fit/train-dev split; original H1 validation only for early stopping and validation evaluation.
- Split seed: 42; grouped by `resolved_compound_id`, `genotype_label`, `document_key`; train-dev was not used for training or checkpoint selection.
- Configurations: fixed U10 and M06 with original hyperparameters and regularization unchanged; seeds 10-12.
- Preprocessing, genotype maps, target mean, and fit-derived baselines were fit on the 5,669 fit rows only.
- Uni-Mol features used frozen safe cache; no test split was accessed.

### Train-Dev Split Counts
| split | rows | papers | compounds | genotypes | class_Classical-Like | class_T790M-like-3S | class_T790M-like-3R | class_PACC | class_WT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fit | 5669 | 156 | 3283 | 12 | 859 | 2233 | 1070 | 535 | 972 |
| train_dev | 1001 | 128 | 873 | 12 | 152 | 394 | 189 | 95 | 171 |

### Fit/Train-Dev Overlap
| category | fit_unique | train_dev_unique | overlap_unique | train_dev_overlap_fraction |
| --- | --- | --- | --- | --- |
| paper | 156 | 128 | 125 | 0.976562 |
| compound | 3283 | 873 | 580 | 0.664376 |
| genotype | 12 | 12 | 12 | 1.000000 |

### Unknown Categories
| split | config | seed | unknown_genotypes |
| --- | --- | --- | --- |
| fit | U10 | 10 | none |
| train_dev | U10 | 10 | none |
| validation | U10 | 10 | none |
| fit | U10 | 11 | none |
| train_dev | U10 | 11 | none |
| validation | U10 | 11 | none |
| fit | U10 | 12 | none |
| train_dev | U10 | 12 | none |
| validation | U10 | 12 | none |
| fit | M06 | 10 | none |
| train_dev | M06 | 10 | none |
| validation | M06 | 10 | none |
| fit | M06 | 11 | none |
| train_dev | M06 | 11 | none |
| validation | M06 | 11 | none |
| fit | M06 | 12 | none |
| train_dev | M06 | 12 | none |
| validation | M06 | 12 | none |

### Chosen Checkpoints
| config | seed | best_epoch | early_stop_epoch | best_validation_mae | seconds |
| --- | --- | --- | --- | --- | --- |
| U10 | 10 | 28 | 58 | 0.872832 | NA |
| U10 | 11 | 25 | 55 | 0.883731 | NA |
| U10 | 12 | 18 | 48 | 0.854866 | 7.176615 |
| M06 | 10 | 0 | 50 | 0.861263 | 18.442768 |
| M06 | 11 | 0 | 50 | 0.871111 | 18.519758 |
| M06 | 12 | 1 | 51 | 0.873206 | 18.525908 |

### Individual Seed Metrics
| split | model | n | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- |
| fit | U10_seed10 | 5669 | 0.240753 | 0.120623 | 0.964061 |
| train_dev | U10_seed10 | 1001 | 0.527069 | 0.482642 | 0.845517 |
| validation | U10_seed10 | 733 | 0.872832 | 1.264219 | 0.358169 |
| fit | U10_seed11 | 5669 | 0.264608 | 0.143831 | 0.957745 |
| train_dev | U10_seed11 | 1001 | 0.526138 | 0.481024 | 0.847416 |
| validation | U10_seed11 | 733 | 0.883731 | 1.283797 | 0.342924 |
| fit | U10_seed12 | 5669 | 0.302867 | 0.178957 | 0.947434 |
| train_dev | U10_seed12 | 1001 | 0.520994 | 0.468024 | 0.851798 |
| validation | U10_seed12 | 733 | 0.854866 | 1.196777 | 0.394510 |
| fit | M06_seed10 | 5669 | 0.679297 | 0.759048 | 0.746326 |
| train_dev | M06_seed10 | 1001 | 0.697798 | 0.775085 | 0.747136 |
| validation | M06_seed10 | 733 | 0.861263 | 1.185585 | 0.362522 |
| fit | M06_seed11 | 5669 | 0.671946 | 0.757810 | 0.747331 |
| train_dev | M06_seed11 | 1001 | 0.685694 | 0.755053 | 0.753970 |
| validation | M06_seed11 | 733 | 0.871111 | 1.199490 | 0.349936 |
| fit | M06_seed12 | 5669 | 0.586370 | 0.586895 | 0.814679 |
| train_dev | M06_seed12 | 1001 | 0.604636 | 0.599094 | 0.809611 |
| validation | M06_seed12 | 733 | 0.873206 | 1.237428 | 0.324837 |

### Averaged Predictions and Baselines
| split | model | n | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- |
| fit | U10 | 5669 | 0.239890 | 0.123746 | 0.965148 |
| fit | M06 | 5669 | 0.629579 | 0.661502 | 0.792225 |
| fit | blend_seed10_U10_M06_w0.5 | 5669 | 0.419670 | 0.299619 | 0.926441 |
| fit | blend_seed11_U10_M06_w0.5 | 5669 | 0.431958 | 0.317647 | 0.922430 |
| fit | blend_seed12_U10_M06_w0.5 | 5669 | 0.409273 | 0.292410 | 0.924397 |
| fit | blend_U10_M06_w0.5 | 5669 | 0.410635 | 0.288379 | 0.931911 |
| fit | fit_global_mean | 5669 | 1.036240 | 1.654024 | NA |
| fit | fit_class_mean | 5669 | 0.959105 | 1.457923 | 0.344325 |
| train_dev | U10 | 1001 | 0.496469 | 0.430866 | 0.865596 |
| train_dev | M06 | 1001 | 0.646621 | 0.668582 | 0.792192 |
| train_dev | blend_seed10_U10_M06_w0.5 | 1001 | 0.567786 | 0.522837 | 0.842543 |
| train_dev | blend_seed11_U10_M06_w0.5 | 1001 | 0.571382 | 0.518824 | 0.849635 |
| train_dev | blend_seed12_U10_M06_w0.5 | 1001 | 0.530658 | 0.452743 | 0.867218 |
| train_dev | blend_U10_M06_w0.5 | 1001 | 0.545574 | 0.476273 | 0.864036 |
| train_dev | fit_global_mean | 1001 | 1.043756 | 1.689438 | NA |
| train_dev | fit_class_mean | 1001 | 0.959338 | 1.475140 | 0.356679 |
| validation | U10 | 733 | 0.842013 | 1.177204 | 0.397077 |
| validation | M06 | 733 | 0.854424 | 1.174266 | 0.367500 |
| validation | blend_seed10_U10_M06_w0.5 | 733 | 0.836327 | 1.135976 | 0.408795 |
| validation | blend_seed11_U10_M06_w0.5 | 733 | 0.841263 | 1.147349 | 0.397030 |
| validation | blend_seed12_U10_M06_w0.5 | 733 | 0.832602 | 1.125491 | 0.412935 |
| validation | blend_U10_M06_w0.5 | 733 | 0.826751 | 1.108919 | 0.427727 |
| validation | fit_global_mean | 733 | 0.949654 | 1.428527 | NA |
| validation | fit_class_mean | 733 | 0.915960 | 1.394862 | 0.137186 |

### Per-Class MAE for Averaged Predictions
| split | class | model | n | mae |
| --- | --- | --- | --- | --- |
| fit | Classical-Like | U10 | 859 | 0.245638 |
| fit | Classical-Like | M06 | 859 | 0.719988 |
| fit | Classical-Like | blend_seed10_U10_M06_w0.5 | 859 | 0.462585 |
| fit | Classical-Like | blend_seed11_U10_M06_w0.5 | 859 | 0.488466 |
| fit | Classical-Like | blend_seed12_U10_M06_w0.5 | 859 | 0.434014 |
| fit | Classical-Like | blend_U10_M06_w0.5 | 859 | 0.450506 |
| fit | Classical-Like | fit_global_mean | 859 | 0.980404 |
| fit | Classical-Like | fit_class_mean | 859 | 0.982537 |
| fit | T790M-like-3S | U10 | 2233 | 0.244135 |
| fit | T790M-like-3S | M06 | 2233 | 0.614442 |
| fit | T790M-like-3S | blend_seed10_U10_M06_w0.5 | 2233 | 0.406633 |
| fit | T790M-like-3S | blend_seed11_U10_M06_w0.5 | 2233 | 0.432750 |
| fit | T790M-like-3S | blend_seed12_U10_M06_w0.5 | 2233 | 0.397287 |
| fit | T790M-like-3S | blend_U10_M06_w0.5 | 2233 | 0.403145 |
| fit | T790M-like-3S | fit_global_mean | 2233 | 0.957700 |
| fit | T790M-like-3S | fit_class_mean | 2233 | 0.959488 |
| fit | T790M-like-3R | U10 | 1070 | 0.234046 |
| fit | T790M-like-3R | M06 | 1070 | 0.601560 |
| fit | T790M-like-3R | blend_seed10_U10_M06_w0.5 | 1070 | 0.398850 |
| fit | T790M-like-3R | blend_seed11_U10_M06_w0.5 | 1070 | 0.405239 |
| fit | T790M-like-3R | blend_seed12_U10_M06_w0.5 | 1070 | 0.414437 |
| fit | T790M-like-3R | blend_U10_M06_w0.5 | 1070 | 0.397669 |
| fit | T790M-like-3R | fit_global_mean | 1070 | 1.158410 |
| fit | T790M-like-3R | fit_class_mean | 1070 | 1.090029 |
| fit | PACC | U10 | 535 | 0.201286 |
| fit | PACC | M06 | 535 | 0.425824 |
| fit | PACC | blend_seed10_U10_M06_w0.5 | 535 | 0.318149 |
| fit | PACC | blend_seed11_U10_M06_w0.5 | 535 | 0.320895 |
| fit | PACC | blend_seed12_U10_M06_w0.5 | 535 | 0.295095 |
| fit | PACC | blend_U10_M06_w0.5 | 535 | 0.302500 |
| fit | PACC | fit_global_mean | 535 | 1.025877 |
| fit | PACC | fit_class_mean | 535 | 0.626133 |
| fit | WT | U10 | 972 | 0.252738 |
| fit | WT | M06 | 972 | 0.727447 |
| fit | WT | blend_seed10_U10_M06_w0.5 | 972 | 0.490492 |
| fit | WT | blend_seed11_U10_M06_w0.5 | 972 | 0.470744 |
| fit | WT | blend_seed12_U10_M06_w0.5 | 972 | 0.472102 |
| fit | WT | blend_U10_M06_w0.5 | 972 | 0.466395 |
| fit | WT | fit_global_mean | 972 | 1.137232 |
| fit | WT | fit_class_mean | 972 | 0.976663 |
| train_dev | Classical-Like | U10 | 152 | 0.496561 |
| train_dev | Classical-Like | M06 | 152 | 0.756934 |
| train_dev | Classical-Like | blend_seed10_U10_M06_w0.5 | 152 | 0.643835 |
| train_dev | Classical-Like | blend_seed11_U10_M06_w0.5 | 152 | 0.621903 |
| train_dev | Classical-Like | blend_seed12_U10_M06_w0.5 | 152 | 0.563740 |
| train_dev | Classical-Like | blend_U10_M06_w0.5 | 152 | 0.598480 |
| train_dev | Classical-Like | fit_global_mean | 152 | 0.984624 |
| train_dev | Classical-Like | fit_class_mean | 152 | 1.002211 |
| train_dev | T790M-like-3S | U10 | 394 | 0.463567 |
| train_dev | T790M-like-3S | M06 | 394 | 0.590036 |
| train_dev | T790M-like-3S | blend_seed10_U10_M06_w0.5 | 394 | 0.509075 |
| train_dev | T790M-like-3S | blend_seed11_U10_M06_w0.5 | 394 | 0.532524 |
| train_dev | T790M-like-3S | blend_seed12_U10_M06_w0.5 | 394 | 0.473866 |
| train_dev | T790M-like-3S | blend_U10_M06_w0.5 | 394 | 0.493311 |
| train_dev | T790M-like-3S | fit_global_mean | 394 | 0.890206 |
| train_dev | T790M-like-3S | fit_class_mean | 394 | 0.890278 |
| train_dev | T790M-like-3R | U10 | 189 | 0.528626 |
| train_dev | T790M-like-3R | M06 | 189 | 0.645005 |
| train_dev | T790M-like-3R | blend_seed10_U10_M06_w0.5 | 189 | 0.584397 |
| train_dev | T790M-like-3R | blend_seed11_U10_M06_w0.5 | 189 | 0.574121 |
| train_dev | T790M-like-3R | blend_seed12_U10_M06_w0.5 | 189 | 0.571637 |
| train_dev | T790M-like-3R | blend_U10_M06_w0.5 | 189 | 0.568674 |
| train_dev | T790M-like-3R | fit_global_mean | 189 | 1.299824 |
| train_dev | T790M-like-3R | fit_class_mean | 189 | 1.201004 |
| train_dev | PACC | U10 | 95 | 0.422492 |
| train_dev | PACC | M06 | 95 | 0.460898 |
| train_dev | PACC | blend_seed10_U10_M06_w0.5 | 95 | 0.466826 |
| train_dev | PACC | blend_seed11_U10_M06_w0.5 | 95 | 0.451488 |
| train_dev | PACC | blend_seed12_U10_M06_w0.5 | 95 | 0.414467 |
| train_dev | PACC | blend_U10_M06_w0.5 | 95 | 0.438029 |
| train_dev | PACC | fit_global_mean | 95 | 1.026909 |
| train_dev | PACC | fit_class_mean | 95 | 0.574195 |
| train_dev | WT | U10 | 171 | 0.577751 |
| train_dev | WT | M06 | 171 | 0.783905 |
| train_dev | WT | blend_seed10_U10_M06_w0.5 | 171 | 0.673194 |
| train_dev | WT | blend_seed11_U10_M06_w0.5 | 171 | 0.679589 |
| train_dev | WT | blend_seed12_U10_M06_w0.5 | 171 | 0.651363 |
| train_dev | WT | blend_U10_M06_w0.5 | 171 | 0.653181 |
| train_dev | WT | fit_global_mean | 171 | 1.176450 |
| train_dev | WT | fit_class_mean | 171 | 1.027212 |
| validation | Classical-Like | U10 | 76 | 0.865236 |
| validation | Classical-Like | M06 | 76 | 0.975369 |
| validation | Classical-Like | blend_seed10_U10_M06_w0.5 | 76 | 0.914969 |
| validation | Classical-Like | blend_seed11_U10_M06_w0.5 | 76 | 0.939745 |
| validation | Classical-Like | blend_seed12_U10_M06_w0.5 | 76 | 0.880150 |
| validation | Classical-Like | blend_U10_M06_w0.5 | 76 | 0.909072 |
| validation | Classical-Like | fit_global_mean | 76 | 1.101561 |
| validation | Classical-Like | fit_class_mean | 76 | 1.100790 |
| validation | T790M-like-3S | U10 | 275 | 0.745525 |
| validation | T790M-like-3S | M06 | 275 | 0.770247 |
| validation | T790M-like-3S | blend_seed10_U10_M06_w0.5 | 275 | 0.738788 |
| validation | T790M-like-3S | blend_seed11_U10_M06_w0.5 | 275 | 0.731812 |
| validation | T790M-like-3S | blend_seed12_U10_M06_w0.5 | 275 | 0.745624 |
| validation | T790M-like-3S | blend_U10_M06_w0.5 | 275 | 0.730265 |
| validation | T790M-like-3S | fit_global_mean | 275 | 0.868000 |
| validation | T790M-like-3S | fit_class_mean | 275 | 0.866228 |
| validation | T790M-like-3R | U10 | 72 | 0.610782 |
| validation | T790M-like-3R | M06 | 72 | 0.571820 |
| validation | T790M-like-3R | blend_seed10_U10_M06_w0.5 | 72 | 0.598407 |
| validation | T790M-like-3R | blend_seed11_U10_M06_w0.5 | 72 | 0.553766 |
| validation | T790M-like-3R | blend_seed12_U10_M06_w0.5 | 72 | 0.542322 |
| validation | T790M-like-3R | blend_U10_M06_w0.5 | 72 | 0.554839 |
| validation | T790M-like-3R | fit_global_mean | 72 | 0.755348 |
| validation | T790M-like-3R | fit_class_mean | 72 | 0.722087 |
| validation | PACC | U10 | 6 | 0.326777 |
| validation | PACC | M06 | 6 | 0.273611 |
| validation | PACC | blend_seed10_U10_M06_w0.5 | 6 | 0.317891 |
| validation | PACC | blend_seed11_U10_M06_w0.5 | 6 | 0.369824 |
| validation | PACC | blend_seed12_U10_M06_w0.5 | 6 | 0.376646 |
| validation | PACC | blend_U10_M06_w0.5 | 6 | 0.297911 |
| validation | PACC | fit_global_mean | 6 | 0.173312 |
| validation | PACC | fit_class_mean | 6 | 0.704142 |
| validation | WT | U10 | 304 | 0.988425 |
| validation | WT | M06 | 304 | 0.978731 |
| validation | WT | blend_seed10_U10_M06_w0.5 | 304 | 0.971482 |
| validation | WT | blend_seed11_U10_M06_w0.5 | 304 | 0.993049 |
| validation | WT | blend_seed12_U10_M06_w0.5 | 304 | 0.977146 |
| validation | WT | blend_U10_M06_w0.5 | 304 | 0.968291 |
| validation | WT | fit_global_mean | 304 | 1.046885 |
| validation | WT | fit_class_mean | 304 | 0.964839 |

### Train-Dev Compound Seen/Unseen MAE
| stratum | model | n | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- |
| seen_in_fit | U10 | 687 | 0.470537 | 0.388141 | 0.869198 |
| seen_in_fit | M06 | 687 | 0.680616 | 0.721012 | 0.753876 |
| seen_in_fit | blend_seed10_U10_M06_w0.5 | 687 | 0.567309 | 0.506643 | 0.838728 |
| seen_in_fit | blend_seed11_U10_M06_w0.5 | 687 | 0.575700 | 0.513062 | 0.844196 |
| seen_in_fit | blend_seed12_U10_M06_w0.5 | 687 | 0.533085 | 0.446191 | 0.857945 |
| seen_in_fit | blend_U10_M06_w0.5 | 687 | 0.547767 | 0.466464 | 0.859410 |
| seen_in_fit | fit_global_mean | 687 | 0.994587 | 1.557152 | NA |
| seen_in_fit | fit_class_mean | 687 | 0.972480 | 1.489061 | 0.218649 |
| unseen_in_fit | U10 | 314 | 0.553206 | 0.524344 | 0.857434 |
| unseen_in_fit | M06 | 314 | 0.572242 | 0.553872 | 0.863077 |
| unseen_in_fit | blend_seed10_U10_M06_w0.5 | 314 | 0.568829 | 0.558267 | 0.851631 |
| unseen_in_fit | blend_seed11_U10_M06_w0.5 | 314 | 0.561936 | 0.531431 | 0.864572 |
| unseen_in_fit | blend_seed12_U10_M06_w0.5 | 314 | 0.525346 | 0.467077 | 0.886897 |
| unseen_in_fit | blend_U10_M06_w0.5 | 314 | 0.540777 | 0.497734 | 0.877092 |
| unseen_in_fit | fit_global_mean | 314 | 1.151334 | 1.978866 | NA |
| unseen_in_fit | fit_class_mean | 314 | 0.930584 | 1.444684 | 0.512205 |

### Fit-Derived Baselines
- Fit global mean pIC50: 7.537944
| class | fit_mean_pIC50 |
| --- | --- |
| Classical-Like | 7.445940 |
| T790M-like-3S | 7.478249 |
| T790M-like-3R | 8.021759 |
| PACC | 8.307608 |
| WT | 6.800161 |

### Local Outputs
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/h1_train_dev_split_seed42_ids.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/h1_train_dev_split_seed42_summary.json`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/checkpoints/U10_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/epoch_logs/U10_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/checkpoints/U10_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/epoch_logs/U10_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/checkpoints/U10_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/epoch_logs/U10_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/checkpoints/M06_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/epoch_logs/M06_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/checkpoints/M06_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/epoch_logs/M06_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/checkpoints/M06_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/epoch_logs/M06_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/predictions/fit_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/predictions/train_dev_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/predictions/validation_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/h1_train_dev_diag_report_data.json`

## Robichaux vs Exon Grouping Test Comparison

- Status: complete; reconstructed missing grouping-control checkpoints from the original grouping experiment code.
- Configs: original U01/M01, seeds 10-14, genotype shift off in both class and exon arms, five gates in both arms.
- Only grouping assignment differs within each encoder. Molecular features, preprocessing, training settings, and original train/validation splits were kept identical within encoder.
- Exon arm preserves the existing compound-genotype exon rule; WT remains its own gate.
- This comparison is not used as evidence against tuned U10/M06; it compares only matched U01/M01 class vs exon controls.
- No test scoring was performed until reconstructed validation ensemble metrics matched stored grouping results.

### Checkpoint Reconstruction
| predictor | seed | best_epoch | early_stop_epoch | best_val_mae | seconds | source |
| --- | --- | --- | --- | --- | --- | --- |
| unimol_class | 10 | 38 | 68 | 0.835622 | 11.911458 | reconstructed |
| unimol_class | 11 | 23 | 53 | 0.833754 | 9.831600 | reconstructed |
| unimol_class | 12 | 26 | 56 | 0.821686 | 11.563235 | reconstructed |
| unimol_class | 13 | 19 | 49 | 0.839657 | 9.267887 | reconstructed |
| unimol_class | 14 | 18 | 48 | 0.842666 | 8.962973 | reconstructed |
| unimol_exon | 10 | 91 | 121 | 0.888470 | 25.795960 | reconstructed |
| unimol_exon | 11 | 21 | 51 | 0.906445 | 11.837764 | reconstructed |
| unimol_exon | 12 | 14 | 44 | 0.904266 | 10.452463 | reconstructed |
| unimol_exon | 13 | 17 | 47 | 0.895312 | 9.762779 | reconstructed |
| unimol_exon | 14 | 18 | 48 | 0.914101 | 11.374101 | reconstructed |
| morgan_class | 10 | 32 | 62 | 0.827244 | 27.942178 | reconstructed |
| morgan_class | 11 | 9 | 39 | 0.834539 | 16.832530 | reconstructed |
| morgan_class | 12 | 15 | 45 | 0.834472 | 20.099962 | reconstructed |
| morgan_class | 13 | 30 | 60 | 0.813583 | 27.430068 | reconstructed |
| morgan_class | 14 | 15 | 45 | 0.834735 | 20.916359 | reconstructed |
| morgan_exon | 10 | 10 | 40 | 0.879904 | 18.079835 | reconstructed |
| morgan_exon | 11 | 9 | 39 | 0.869359 | 16.849643 | reconstructed |
| morgan_exon | 12 | 6 | 36 | 0.865965 | 16.023710 | reconstructed |
| morgan_exon | 13 | 12 | 42 | 0.859184 | 18.168968 | reconstructed |
| morgan_exon | 14 | 8 | 38 | 0.862023 | 15.757263 | reconstructed |

### Validation Reproduction
| predictor | stored_val_mae | reconstructed_val_mae | abs_diff | stored_delta_mae | reconstructed_delta_mae | delta_abs_diff |
| --- | --- | --- | --- | --- | --- | --- |
| unimol_class | 0.801816 | 0.801816 | 0.000000 | 0.926582 | 0.926582 | 0.000000 |
| unimol_exon | 0.875283 | 0.875283 | 0.000000 | 0.949594 | 0.949594 | 0.000000 |
| morgan_class | 0.812161 | 0.812161 | 0.000000 | 0.878989 | 0.878989 | 0.000000 |
| morgan_exon | 0.855133 | 0.855133 | 0.000000 | 0.923617 | 0.923617 | 0.000000 |

### Coverage and Unknown-Group Handling
| dataset | rows | missing_predictions | unknown_genotypes | unknown_handling |
| --- | --- | --- | --- | --- |
| h1_test | 734 | 0 | Ex19del+L858R+T790M | class-column gate fallback |
| h1_test | 734 | 0 | Ex19del+L858R+T790M | existing exon-rule gate fallback |
| h1_test | 734 | 0 | Ex19del+L858R+T790M | class-column gate fallback |
| h1_test | 734 | 0 | Ex19del+L858R+T790M | existing exon-rule gate fallback |
| h3_test_single_rows | 456 | 0 | none | none |
| h3_test_single_rows | 456 | 0 | none | none |
| h3_test_single_rows | 456 | 0 | none | none |
| h3_test_single_rows | 456 | 0 | none | none |
| h3_test_pairs | 196 | 0 | none | none |
| h3_test_pairs | 196 | 0 | none | none |
| h3_test_pairs | 196 | 0 | none | none |
| h3_test_pairs | 196 | 0 | none | none |

### H1 Test Potency Metrics
| model | n | mae | mse | pearson |
| --- | --- | --- | --- | --- |
| unimol_class | 734 | 0.848586 | 1.169516 | 0.400144 |
| unimol_exon | 734 | 0.884583 | 1.243278 | 0.336894 |
| morgan_class | 734 | 0.816595 | 1.051523 | 0.466343 |
| morgan_exon | 734 | 0.853730 | 1.114909 | 0.416049 |

### H1 Test Paired Paper Bootstrap: Exon Minus Robichaux
| comparison | mae_diff | lo | hi | n_docs |
| --- | --- | --- | --- | --- |
| unimol_exon - unimol_class | 0.035997 | -0.003951 | 0.075633 | 69 |
| morgan_exon - morgan_class | 0.037135 | -0.005821 | 0.083079 | 69 |

### H3 Test Matched-Pair Selectivity
| model | wt_mode | n | n_pairs | n_papers | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- | --- | --- |
| unimol_class | predicted_wt | 196 | 196 | 22 | 0.936328 | 1.349562 | 0.449190 |
| unimol_class | measured_wt | 196 | 196 | 22 | 0.681896 | 0.768847 | 0.731442 |
| unimol_exon | predicted_wt | 196 | 196 | 22 | 0.914858 | 1.361941 | 0.400541 |
| unimol_exon | measured_wt | 196 | 196 | 22 | 0.761350 | 0.887146 | 0.687478 |
| morgan_class | predicted_wt | 196 | 196 | 22 | 0.879259 | 1.149326 | 0.512928 |
| morgan_class | measured_wt | 196 | 196 | 22 | 0.673784 | 0.689507 | 0.749818 |
| morgan_exon | predicted_wt | 196 | 196 | 22 | 0.890980 | 1.194466 | 0.472949 |
| morgan_exon | measured_wt | 196 | 196 | 22 | 0.695360 | 0.746633 | 0.728089 |

### H3 Test Selectivity Paired Paper Bootstrap: Exon Minus Robichaux
| comparison | mae_diff | lo | hi | n_docs |
| --- | --- | --- | --- | --- |
| predicted_wt unimol_exon - unimol_class | -0.021470 | -0.141185 | 0.086371 | 22 |
| predicted_wt morgan_exon - morgan_class | 0.011721 | -0.079236 | 0.091820 | 22 |
| measured_wt unimol_exon - unimol_class | 0.079454 | -0.007184 | 0.169816 | 22 |
| measured_wt morgan_exon - morgan_class | 0.021576 | -0.035041 | 0.080337 | 22 |

### Local Outputs
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_class_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_class_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_class_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_class_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_class_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_class_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_class_seed13_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_class_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_class_seed14_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_class_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_exon_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_exon_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_exon_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_exon_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_exon_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_exon_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_exon_seed13_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_exon_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/unimol_exon_seed14_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/unimol_exon_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_class_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_class_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_class_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_class_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_class_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_class_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_class_seed13_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_class_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_class_seed14_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_class_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_exon_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_exon_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_exon_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_exon_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_exon_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_exon_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_exon_seed13_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_exon_seed13_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/checkpoints/morgan_exon_seed14_best.pt`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/epoch_logs/morgan_exon_seed14_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/predictions/h1_test_grouping_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/predictions/h3_test_grouping_single_row_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/predictions/h3_test_grouping_pair_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/grouping_test_compare_summary.json`

## Train-Dev Head/Genotype Weight-Decay Comparison

- Status: complete; small regularization comparison on the saved train-dev split only.
- Baseline U10/M06 predictions from the prior train-dev diagnostic were preserved and reused for paired differences.
- Candidates added AdamW weight decay only to current zero-decay head Linear weights and genotype embeddings; biases and normalization parameters were excluded.
- Encoder/adaptor weight decay and explicit `lam` were unchanged; frozen Uni-Mol features were reused; original validation only controlled early stopping.
- No test split access, installs, downloads, or tuning beyond `1e-4` and `1e-3` added decay.

### Baseline Optimizer Settings
| config | encoder | lr | encoder_wd | head_wd | lam |
| --- | --- | --- | --- | --- | --- |
| U10 | unimol | 0.001000 | 0.010000 | 0.000000 | 0.000000 |
| M06 | morgan | 0.000300 | 0.001000 | 0.000000 | 0.000000 |

### Candidate Optimizer Groups
| config | candidate | group | weight_decay | n_params | names |
| --- | --- | --- | --- | --- | --- |
| U10 | headwd_0.0001 | encoder/adaptor existing decay | 0.010000 | 182912 | encoder.bit_fc.weight, encoder.bit_fc.bias, encoder.phys_fc.weight, encoder.phys_fc.bias, encoder.out.0.weight, encoder.out.0.bias, encoder.out.2.weight, encoder.out.2.bias |
| U10 | headwd_0.0001 | added head/genotype decay | 0.000100 | 11808 | delta.weight, mlp.0.weight, mlp.3.weight, readout.weight |
| U10 | headwd_0.0001 | head no-decay exclusions | 0.000000 | 101 | mlp.0.bias, mlp.3.bias, readout.bias |
| U10 | headwd_0.001 | encoder/adaptor existing decay | 0.010000 | 182912 | encoder.bit_fc.weight, encoder.bit_fc.bias, encoder.phys_fc.weight, encoder.phys_fc.bias, encoder.out.0.weight, encoder.out.0.bias, encoder.out.2.weight, encoder.out.2.bias |
| U10 | headwd_0.001 | added head/genotype decay | 0.001000 | 11808 | delta.weight, mlp.0.weight, mlp.3.weight, readout.weight |
| U10 | headwd_0.001 | head no-decay exclusions | 0.000000 | 101 | mlp.0.bias, mlp.3.bias, readout.bias |
| M06 | headwd_0.0001 | encoder/adaptor existing decay | 0.001000 | 576128 | encoder.bit_fc.weight, encoder.bit_fc.bias, encoder.phys_fc.weight, encoder.phys_fc.bias, encoder.out.0.weight, encoder.out.0.bias, encoder.out.2.weight, encoder.out.2.bias |
| M06 | headwd_0.0001 | added head/genotype decay | 0.000100 | 11808 | delta.weight, mlp.0.weight, mlp.3.weight, readout.weight |
| M06 | headwd_0.0001 | head no-decay exclusions | 0.000000 | 101 | mlp.0.bias, mlp.3.bias, readout.bias |
| M06 | headwd_0.001 | encoder/adaptor existing decay | 0.001000 | 576128 | encoder.bit_fc.weight, encoder.bit_fc.bias, encoder.phys_fc.weight, encoder.phys_fc.bias, encoder.out.0.weight, encoder.out.0.bias, encoder.out.2.weight, encoder.out.2.bias |
| M06 | headwd_0.001 | added head/genotype decay | 0.001000 | 11808 | delta.weight, mlp.0.weight, mlp.3.weight, readout.weight |
| M06 | headwd_0.001 | head no-decay exclusions | 0.000000 | 101 | mlp.0.bias, mlp.3.bias, readout.bias |

### Chosen Checkpoints
| config | candidate | seed | best_epoch | early_stop_epoch | best_validation_mae | seconds |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | headwd_0.0001 | 10 | 24 | 54 | 0.866931 | 8.545912 |
| U10 | headwd_0.0001 | 11 | 16 | 46 | 0.875794 | 6.967269 |
| U10 | headwd_0.0001 | 12 | 12 | 42 | 0.853629 | 8.159552 |
| U10 | headwd_0.001 | 10 | 4 | 34 | 0.887255 | 5.799048 |
| U10 | headwd_0.001 | 11 | 36 | 66 | 0.867394 | 10.827931 |
| U10 | headwd_0.001 | 12 | 15 | 45 | 0.856173 | 6.837144 |
| M06 | headwd_0.0001 | 10 | 0 | 50 | 0.861411 | 15.806285 |
| M06 | headwd_0.0001 | 11 | 0 | 50 | 0.870976 | 16.698211 |
| M06 | headwd_0.0001 | 12 | 1 | 51 | 0.872119 | 17.922380 |
| M06 | headwd_0.001 | 10 | 0 | 50 | 0.861315 | 16.467194 |
| M06 | headwd_0.001 | 11 | 0 | 50 | 0.869255 | 16.398592 |
| M06 | headwd_0.001 | 12 | 1 | 51 | 0.867731 | 17.544616 |

### Individual Seed Metrics and Paired Differences
| split | config | candidate | seed | n | mae | mse | baseline_mae | baseline_mse | mae_diff_vs_baseline | mse_diff_vs_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fit | U10 | headwd_0.0001 | 10 | 5669 | 0.262639 | 0.141449 | 0.240753 | 0.120623 | 0.021886 | 0.020826 |
| train_dev | U10 | headwd_0.0001 | 10 | 1001 | 0.519828 | 0.465676 | 0.527069 | 0.482642 | -0.007242 | -0.016966 |
| validation | U10 | headwd_0.0001 | 10 | 733 | 0.866931 | 1.238101 | 0.872832 | 1.264219 | -0.005901 | -0.026118 |
| fit | U10 | headwd_0.0001 | 11 | 5669 | 0.360301 | 0.240819 | 0.264608 | 0.143831 | 0.095693 | 0.096988 |
| train_dev | U10 | headwd_0.0001 | 11 | 1001 | 0.564636 | 0.534262 | 0.526138 | 0.481024 | 0.038498 | 0.053238 |
| validation | U10 | headwd_0.0001 | 11 | 733 | 0.875794 | 1.246544 | 0.883731 | 1.283797 | -0.007937 | -0.037253 |
| fit | U10 | headwd_0.0001 | 12 | 5669 | 0.397333 | 0.290233 | 0.302867 | 0.178957 | 0.094467 | 0.111275 |
| train_dev | U10 | headwd_0.0001 | 12 | 1001 | 0.560161 | 0.518889 | 0.520994 | 0.468024 | 0.039167 | 0.050866 |
| validation | U10 | headwd_0.0001 | 12 | 733 | 0.853629 | 1.211838 | 0.854866 | 1.196777 | -0.001236 | 0.015061 |
| fit | U10 | headwd_0.001 | 10 | 5669 | 0.533833 | 0.503131 | 0.240753 | 0.120623 | 0.293080 | 0.382508 |
| train_dev | U10 | headwd_0.001 | 10 | 1001 | 0.641983 | 0.693452 | 0.527069 | 0.482642 | 0.114914 | 0.210810 |
| validation | U10 | headwd_0.001 | 10 | 733 | 0.887255 | 1.249436 | 0.872832 | 1.264219 | 0.014423 | -0.014783 |
| fit | U10 | headwd_0.001 | 11 | 5669 | 0.235822 | 0.117163 | 0.264608 | 0.143831 | -0.028786 | -0.026669 |
| train_dev | U10 | headwd_0.001 | 11 | 1001 | 0.508242 | 0.455834 | 0.526138 | 0.481024 | -0.017897 | -0.025189 |
| validation | U10 | headwd_0.001 | 11 | 733 | 0.867394 | 1.250430 | 0.883731 | 1.283797 | -0.016337 | -0.033367 |
| fit | U10 | headwd_0.001 | 12 | 5669 | 0.329384 | 0.206642 | 0.302867 | 0.178957 | 0.026517 | 0.027684 |
| train_dev | U10 | headwd_0.001 | 12 | 1001 | 0.547914 | 0.506148 | 0.520994 | 0.468024 | 0.026920 | 0.038124 |
| validation | U10 | headwd_0.001 | 12 | 733 | 0.856173 | 1.235985 | 0.854866 | 1.196777 | 0.001307 | 0.039208 |
| fit | M06 | headwd_0.0001 | 10 | 5669 | 0.679325 | 0.759048 | 0.679297 | 0.759048 | 0.000028 | 0.000000 |
| train_dev | M06 | headwd_0.0001 | 10 | 1001 | 0.697785 | 0.775146 | 0.697798 | 0.775085 | -0.000013 | 0.000061 |
| validation | M06 | headwd_0.0001 | 10 | 733 | 0.861411 | 1.185808 | 0.861263 | 1.185585 | 0.000149 | 0.000223 |
| fit | M06 | headwd_0.0001 | 11 | 5669 | 0.672016 | 0.757904 | 0.671946 | 0.757810 | 0.000069 | 0.000094 |
| train_dev | M06 | headwd_0.0001 | 11 | 1001 | 0.686071 | 0.755462 | 0.685694 | 0.755053 | 0.000377 | 0.000409 |
| validation | M06 | headwd_0.0001 | 11 | 733 | 0.870976 | 1.199786 | 0.871111 | 1.199490 | -0.000135 | 0.000296 |
| fit | M06 | headwd_0.0001 | 12 | 5669 | 0.588310 | 0.590178 | 0.586370 | 0.586895 | 0.001940 | 0.003283 |
| train_dev | M06 | headwd_0.0001 | 12 | 1001 | 0.606294 | 0.601476 | 0.604636 | 0.599094 | 0.001658 | 0.002382 |
| validation | M06 | headwd_0.0001 | 12 | 733 | 0.872119 | 1.234614 | 0.873206 | 1.237428 | -0.001087 | -0.002815 |
| fit | M06 | headwd_0.001 | 10 | 5669 | 0.679671 | 0.759430 | 0.679297 | 0.759048 | 0.000375 | 0.000383 |
| train_dev | M06 | headwd_0.001 | 10 | 1001 | 0.698120 | 0.775526 | 0.697798 | 0.775085 | 0.000322 | 0.000441 |
| validation | M06 | headwd_0.001 | 10 | 733 | 0.861315 | 1.186128 | 0.861263 | 1.185585 | 0.000052 | 0.000543 |
| fit | M06 | headwd_0.001 | 11 | 5669 | 0.674151 | 0.761397 | 0.671946 | 0.757810 | 0.002205 | 0.003588 |
| train_dev | M06 | headwd_0.001 | 11 | 1001 | 0.689383 | 0.760422 | 0.685694 | 0.755053 | 0.003689 | 0.005369 |
| validation | M06 | headwd_0.001 | 11 | 733 | 0.869255 | 1.197108 | 0.871111 | 1.199490 | -0.001857 | -0.002381 |
| fit | M06 | headwd_0.001 | 12 | 5669 | 0.589823 | 0.592785 | 0.586370 | 0.586895 | 0.003453 | 0.005889 |
| train_dev | M06 | headwd_0.001 | 12 | 1001 | 0.606191 | 0.604448 | 0.604636 | 0.599094 | 0.001554 | 0.005354 |
| validation | M06 | headwd_0.001 | 12 | 733 | 0.867731 | 1.225745 | 0.873206 | 1.237428 | -0.005475 | -0.011683 |

### Averaged Prediction Metrics and Paired Differences
| split | config | candidate | n | mae | mse | baseline_mae | baseline_mse | mae_diff_vs_baseline | mse_diff_vs_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fit | U10 | headwd_0.0001 | 5669 | 0.297356 | 0.173279 | 0.239890 | 0.123746 | 0.057466 | 0.049533 |
| fit | U10 | headwd_0.001 | 5669 | 0.326815 | 0.199893 | 0.239890 | 0.123746 | 0.086925 | 0.076146 |
| fit | M06 | headwd_0.0001 | 5669 | 0.630242 | 0.662677 | 0.629579 | 0.661502 | 0.000663 | 0.001175 |
| fit | M06 | headwd_0.001 | 5669 | 0.631758 | 0.665022 | 0.629579 | 0.661502 | 0.002180 | 0.003521 |
| train_dev | U10 | headwd_0.0001 | 1001 | 0.511816 | 0.441880 | 0.496469 | 0.430866 | 0.015347 | 0.011014 |
| train_dev | U10 | headwd_0.001 | 1001 | 0.531448 | 0.476654 | 0.496469 | 0.430866 | 0.034979 | 0.045787 |
| train_dev | M06 | headwd_0.0001 | 1001 | 0.647228 | 0.669583 | 0.646621 | 0.668582 | 0.000607 | 0.001001 |
| train_dev | M06 | headwd_0.001 | 1001 | 0.648741 | 0.672416 | 0.646621 | 0.668582 | 0.002121 | 0.003834 |
| validation | U10 | headwd_0.0001 | 733 | 0.833971 | 1.148600 | 0.842013 | 1.177204 | -0.008041 | -0.028604 |
| validation | U10 | headwd_0.001 | 733 | 0.838593 | 1.158233 | 0.842013 | 1.177204 | -0.003420 | -0.018971 |
| validation | M06 | headwd_0.0001 | 733 | 0.853917 | 1.173674 | 0.854424 | 1.174266 | -0.000506 | -0.000592 |
| validation | M06 | headwd_0.001 | 733 | 0.852307 | 1.170386 | 0.854424 | 1.174266 | -0.002116 | -0.003880 |

### Local Outputs
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/U10_headwd_0.0001_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/U10_headwd_0.0001_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/U10_headwd_0.0001_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/U10_headwd_0.0001_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/U10_headwd_0.0001_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/U10_headwd_0.0001_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/U10_headwd_0.001_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/U10_headwd_0.001_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/U10_headwd_0.001_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/U10_headwd_0.001_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/U10_headwd_0.001_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/U10_headwd_0.001_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/M06_headwd_0.0001_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/M06_headwd_0.0001_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/M06_headwd_0.0001_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/M06_headwd_0.0001_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/M06_headwd_0.0001_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/M06_headwd_0.0001_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/M06_headwd_0.001_seed10_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/M06_headwd_0.001_seed10_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/M06_headwd_0.001_seed11_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/M06_headwd_0.001_seed11_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/checkpoints/M06_headwd_0.001_seed12_best.pt`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/epoch_logs/M06_headwd_0.001_seed12_epoch_log.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/predictions/fit_reg_compare_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/predictions/train_dev_reg_compare_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/predictions/validation_reg_compare_predictions.csv`
- `h3_selectivity/outputs/models_run1/h1_train_dev_diag/reg_compare/h1_train_dev_reg_compare_summary.json`

## Train-Dev Regularization Comparison Audit

- Status: reporting-only audit of saved regularization comparison outputs; no training or test files were accessed.
- Baseline and candidate prediction files have identical row identity/order for fit, train-dev, and validation; audit table below.
- Validation has 733 rows because this diagnostic used `h1_val_final_capped_15pct.csv`, the capped final validation file. The split audit records raw validation at 1002 rows and final capped validation at 733 rows after enforcing the approved train-overlap cap and resolving validation/test compound-overlap conflicts; it is not the uncapped original validation partition.

### Row Identity Check
| split | baseline_rows | candidate_rows | row_ids_identical |
| --- | --- | --- | --- |
| fit | 5669 | 5669 | yes |
| train_dev | 1001 | 1001 | yes |
| validation | 733 | 733 | yes |

### Complete Averaged-Prediction Metrics
| split | config | model | n | mae | mse | baseline_mae | baseline_mse | mae_diff_vs_baseline | mse_diff_vs_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fit | U10 | baseline | 5669 | 0.239890 | 0.123746 | 0.239890 | 0.123746 | 0.000000 | 0.000000 |
| fit | U10 | headwd_1e-4 | 5669 | 0.297356 | 0.173279 | 0.239890 | 0.123746 | 0.057466 | 0.049533 |
| fit | U10 | headwd_1e-3 | 5669 | 0.326815 | 0.199893 | 0.239890 | 0.123746 | 0.086925 | 0.076146 |
| fit | M06 | baseline | 5669 | 0.629579 | 0.661502 | 0.629579 | 0.661502 | 0.000000 | 0.000000 |
| fit | M06 | headwd_1e-4 | 5669 | 0.630242 | 0.662677 | 0.629579 | 0.661502 | 0.000663 | 0.001175 |
| fit | M06 | headwd_1e-3 | 5669 | 0.631758 | 0.665022 | 0.629579 | 0.661502 | 0.002180 | 0.003521 |
| train_dev | U10 | baseline | 1001 | 0.496469 | 0.430866 | 0.496469 | 0.430866 | 0.000000 | 0.000000 |
| train_dev | U10 | headwd_1e-4 | 1001 | 0.511816 | 0.441880 | 0.496469 | 0.430866 | 0.015347 | 0.011014 |
| train_dev | U10 | headwd_1e-3 | 1001 | 0.531448 | 0.476654 | 0.496469 | 0.430866 | 0.034979 | 0.045787 |
| train_dev | M06 | baseline | 1001 | 0.646621 | 0.668582 | 0.646621 | 0.668582 | 0.000000 | 0.000000 |
| train_dev | M06 | headwd_1e-4 | 1001 | 0.647228 | 0.669583 | 0.646621 | 0.668582 | 0.000607 | 0.001001 |
| train_dev | M06 | headwd_1e-3 | 1001 | 0.648741 | 0.672416 | 0.646621 | 0.668582 | 0.002121 | 0.003834 |
| validation | U10 | baseline | 733 | 0.842013 | 1.177204 | 0.842013 | 1.177204 | 0.000000 | 0.000000 |
| validation | U10 | headwd_1e-4 | 733 | 0.833971 | 1.148600 | 0.842013 | 1.177204 | -0.008041 | -0.028604 |
| validation | U10 | headwd_1e-3 | 733 | 0.838593 | 1.158233 | 0.842013 | 1.177204 | -0.003420 | -0.018971 |
| validation | M06 | baseline | 733 | 0.854424 | 1.174266 | 0.854424 | 1.174266 | 0.000000 | 0.000000 |
| validation | M06 | headwd_1e-4 | 733 | 0.853917 | 1.173674 | 0.854424 | 1.174266 | -0.000506 | -0.000592 |
| validation | M06 | headwd_1e-3 | 733 | 0.852307 | 1.170385 | 0.854424 | 1.174266 | -0.002116 | -0.003880 |

### Seed-by-Seed Validation Wins vs Baseline
| config | candidate | validation_wins | ties | losses | details |
| --- | --- | --- | --- | --- | --- |
| U10 | headwd_1e-4 | 3 | 0 | 0 | seed10:-0.005901, seed11:-0.007937, seed12:-0.001236 |
| U10 | headwd_1e-3 | 1 | 0 | 2 | seed10:+0.014423, seed11:-0.016337, seed12:+0.001307 |
| M06 | headwd_1e-4 | 2 | 0 | 1 | seed10:+0.000149, seed11:-0.000135, seed12:-0.001087 |
| M06 | headwd_1e-3 | 2 | 0 | 1 | seed10:+0.000052, seed11:-0.001857, seed12:-0.005475 |

### Optimizer Change Verification
| config | candidate | encoder_wd | head_wd_config | lam | added_head_genotype_wd |
| --- | --- | --- | --- | --- | --- |
| U10 | headwd_1e-4 | 0.010000 | 0.000000 | 0.000000 | 0.000100 |
| U10 | headwd_1e-3 | 0.010000 | 0.000000 | 0.000000 | 0.001000 |
| M06 | headwd_1e-4 | 0.001000 | 0.000000 | 0.000000 | 0.000100 |
| M06 | headwd_1e-3 | 0.001000 | 0.000000 | 0.000000 | 0.001000 |

### Candidate Optimizer Groups
| config | candidate | group | weight_decay | n_params | names |
| --- | --- | --- | --- | --- | --- |
| U10 | headwd_1e-4 | encoder/adaptor existing decay | 0.010000 | 182912 | encoder.bit_fc.weight, encoder.bit_fc.bias, encoder.phys_fc.weight, encoder.phys_fc.bias, encoder.out.0.weight, encoder.out.0.bias, encoder.out.2.weight, encoder.out.2.bias |
| U10 | headwd_1e-4 | added head/genotype decay | 0.000100 | 11808 | delta.weight, mlp.0.weight, mlp.3.weight, readout.weight |
| U10 | headwd_1e-4 | head no-decay exclusions | 0.000000 | 101 | mlp.0.bias, mlp.3.bias, readout.bias |
| U10 | headwd_1e-3 | encoder/adaptor existing decay | 0.010000 | 182912 | encoder.bit_fc.weight, encoder.bit_fc.bias, encoder.phys_fc.weight, encoder.phys_fc.bias, encoder.out.0.weight, encoder.out.0.bias, encoder.out.2.weight, encoder.out.2.bias |
| U10 | headwd_1e-3 | added head/genotype decay | 0.001000 | 11808 | delta.weight, mlp.0.weight, mlp.3.weight, readout.weight |
| U10 | headwd_1e-3 | head no-decay exclusions | 0.000000 | 101 | mlp.0.bias, mlp.3.bias, readout.bias |
| M06 | headwd_1e-4 | encoder/adaptor existing decay | 0.001000 | 576128 | encoder.bit_fc.weight, encoder.bit_fc.bias, encoder.phys_fc.weight, encoder.phys_fc.bias, encoder.out.0.weight, encoder.out.0.bias, encoder.out.2.weight, encoder.out.2.bias |
| M06 | headwd_1e-4 | added head/genotype decay | 0.000100 | 11808 | delta.weight, mlp.0.weight, mlp.3.weight, readout.weight |
| M06 | headwd_1e-4 | head no-decay exclusions | 0.000000 | 101 | mlp.0.bias, mlp.3.bias, readout.bias |
| M06 | headwd_1e-3 | encoder/adaptor existing decay | 0.001000 | 576128 | encoder.bit_fc.weight, encoder.bit_fc.bias, encoder.phys_fc.weight, encoder.phys_fc.bias, encoder.out.0.weight, encoder.out.0.bias, encoder.out.2.weight, encoder.out.2.bias |
| M06 | headwd_1e-3 | added head/genotype decay | 0.001000 | 11808 | delta.weight, mlp.0.weight, mlp.3.weight, readout.weight |
| M06 | headwd_1e-3 | head no-decay exclusions | 0.000000 | 101 | mlp.0.bias, mlp.3.bias, readout.bias |

### Best Epoch Restoration Check
Each row verifies that the epoch log minimum validation MAE equals the saved checkpoint `best_epoch` and the summary `best_validation_mae`; predictions in the saved comparison were produced after loading that best state.
| config | candidate | seed | best_epoch | early_stop_epoch | best_validation_mae | best_log_matches_checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | headwd_1e-4 | 10 | 24 | 54 | 0.866931 | yes |
| U10 | headwd_1e-4 | 11 | 16 | 46 | 0.875794 | yes |
| U10 | headwd_1e-4 | 12 | 12 | 42 | 0.853629 | yes |
| U10 | headwd_1e-3 | 10 | 4 | 34 | 0.887255 | yes |
| U10 | headwd_1e-3 | 11 | 36 | 66 | 0.867394 | yes |
| U10 | headwd_1e-3 | 12 | 15 | 45 | 0.856173 | yes |
| M06 | headwd_1e-4 | 10 | 0 | 50 | 0.861411 | yes |
| M06 | headwd_1e-4 | 11 | 0 | 50 | 0.870976 | yes |
| M06 | headwd_1e-4 | 12 | 1 | 51 | 0.872119 | yes |
| M06 | headwd_1e-3 | 10 | 0 | 50 | 0.861315 | yes |
| M06 | headwd_1e-3 | 11 | 0 | 50 | 0.869255 | yes |
| M06 | headwd_1e-3 | 12 | 1 | 51 | 0.867731 | yes |

## Result Audit

- Status: audit-only review of saved code, configurations, logs, checkpoints, split files, and prediction files. No training, tuning, inference, repairs, installs, downloads, commits, or pushes were performed.
- Scope: original Step 1, U10/M06 ensemble preparation and final test evaluation, five-fold CV, train-dev diagnostic, regularization comparison, and Robichaux/exon grouping controls.

### Split And Row-Count Audit
| experiment | fitting rows | early-stopping rows | evaluation rows | source paths | saved split IDs |
| --- | --- | --- | --- | --- | --- |
| original Step 1 | 6670 raw H1 train | 1002 raw H1 validation | train 6670; validation 1002 | `h3_selectivity/models/run_h1.py`; `h3_selectivity/outputs/models/h1_embeddings/step1/step1_train_predictions.csv`; `.../step1_val_predictions.csv` | Data split from `data_h1.load()` only; no separate split-ID file found |
| U10/M06 ensembles and final prep | 6670 final train | 1002 raw validation via `v2.prepare_base()` | validation 1002 in Stage 3/4; final H1 test 734; final H3 test single rows 456 and pairs 196 | `h3_selectivity/models/prepare_h1_final_stage3_ensembles.py`; `prepare_h1_final_stage4_validation_check.py`; `run_h1_final_test_eval.py` | `h3_selectivity/outputs/models/h1_embeddings/h1_final_splits_audit.json`; `h1_train_final.csv`; `h1_val_final_capped_15pct.csv`; `h1_test_final_capped_15pct.csv` |
| five-fold CV | per fold: outer-train minus inner early-stop papers | inner paper split from outer train, seed base 1 | OOF nominal 6670; stored predictions cover 6615 and exclude 55 | `h3_selectivity/models/run_h1_cv_part_a.py`; `h3_selectivity/outputs/models_run1/h1_cv_part_a/chosen_epochs.csv`; `all_seed_oof_predictions.csv` | `h3_selectivity/outputs/models_run1/h1_cv_part_a/paper_to_fold.csv` |
| train-dev diagnostic | 5669 train-dev fit rows | 733 capped final validation rows | fit 5669; train-dev 1001; validation 733 | `h3_selectivity/outputs/models_run1/h1_train_dev_diag/run_h1_train_dev_diag.py`; `h1_train_dev_diag_report_data.json` | `h3_selectivity/outputs/models_run1/h1_train_dev_diag/h1_train_dev_split_seed42_ids.csv` |
| regularization comparison | 5669 same fit rows | 733 same capped final validation rows | fit 5669; train-dev 1001; validation 733 | `h3_selectivity/outputs/models_run1/h1_train_dev_diag/run_h1_train_dev_reg_compare.py`; `reg_compare/h1_train_dev_reg_compare_summary.json` | inherits `h1_train_dev_split_seed42_ids.csv`; saved row identity check says fit/train-dev/validation rows are identical to baseline |
| grouping controls | original validation controls: 6670 raw train; later reconstructed test comparison: 6670 raw train | 1002 raw validation | original validation controls: 1002; later H1 test 734 and H3 test rows 456/pairs 196 | `h3_selectivity/models/tune_h1_arms2.py`; `h3_selectivity/outputs/models/h1_embeddings/h1_ensemble.csv`; `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/grouping_test_compare_summary.json` | original validation controls use `data_h1.load()` split; later test comparison uses `h1_final_splits_audit.json` files |

### 733 Versus 1002 Validation Rows
- Verified raw H1 split counts in `h1_final_splits_audit.json`: train 6670, validation 1002, test 959.
- Verified final exported H1 split counts in `h1_final_splits_audit.json`: train 6670, validation 733, test 734.
- The exact capping/filtering code is `h3_selectivity/models/run_h1.py:379-431`, `export_final_h1_splits(max_overlap=0.15, seed=0)`.
- That code starts from raw `val_df` length 1002, applies `data_h1.filter_h3_by_max_ik14_overlap(val_df, train_ik14, max_overlap=0.15, seed=0)`, reducing validation to 760 kept rows before validation/test overlap cleanup, then applies `_drop_val_test_ik14_overlap(val_cap, test_cap, seed=0)`, producing the final 733-row `h1_val_final_capped_15pct.csv`.
- Saved audit evidence: `val_cap_audit.original_rows=1002`, `val_cap_audit.kept_rows=760`, `final.val.rows=733`, and 43 validation/test overlap decisions are recorded in `h1_final_splits_audit.json`.
- Therefore, experiments using `v2.prepare_base()` or `data_h1.load()` used the raw 1002 validation rows; train-dev and regularization diagnostics used the capped 733-row final validation CSV.
- Baseline and regularization candidate prediction files were checked row-for-row on `split`, `document_key`, `resolved_compound_id`, `ik14`, `genotype_label`, `class`, `assay_format`, and target value: fit 5669 identical, train-dev 1001 identical, validation 733 identical.

### CV Coverage Audit
| item | saved evidence | audit result |
| --- | --- | --- |
| Nominal OOF rows | `h1_train_final.csv` has 6670 rows | CV intended to cover the original H1 train partition |
| Predicted OOF rows | `all_seed_oof_predictions.csv`, `y_pred` non-null rows | 6615 rows predicted; 55 rows are missing |
| Missing rows | `all_seed_oof_predictions.csv`, `y_pred` null rows | all 55 are fold 4, document `10.7270/Q2Z322V4`, genotype `S768I`, class `PACC` |
| Exclusion reason | `run_h1_cv_part_a.py:117-143` requires OOF genotype to be present in fold fit `group_map` and `geno_map` | `S768I` is absent from fold-4 fit maps, so those rows fail `valid_frame`; existing CV results are incomplete coverage |
| Feature availability | `run_h1_cv_part_a.py:110-114` featurizes the full H1 training partition before folds | features are available; the exclusion is map/category handling, not missing molecule features |
| Checkpoints | `h3_selectivity/outputs/models_run1/h1_cv_part_a/fold*/{U10,M06}_seed*_checkpoint.pt` | 100/100 expected CV checkpoints found |
| Preprocessing in CV checkpoint | `run_h1_cv_part_a.py:146-157`, `fit_one` checkpoint fields | fold fit-only scalers are saved; category maps are not serialized but can be deterministically reconstructed from `paper_to_fold.csv` and source code |
| Approved fallback feasibility | final inference code `run_h1_final_test_eval.py:136-215` uses known-class gate fallback and zero genotype representation for unknown genotype | conceptually supports these 55 rows without retraining: class `PACC` is known and a zero genotype vector can be used. It would require recomputing CV inference from existing checkpoints with reconstructed fold maps and approved fallback; no repair/recompute was done here |

Excluded CV row summary:
| outer_fold | document_key | genotype | class | rows | reason |
| --- | --- | --- | --- | --- | --- |
| 4 | `10.7270/Q2Z322V4` | `S768I` | `PACC` | 55 | genotype absent from fold-4 fit `group_map`/`geno_map`; rows were silently represented as missing OOF predictions (`NaN`) in saved CV outputs |

### Preprocessing, Checkpoints, Seeds, And Cache Identity
| area | verified facts | cannot establish from saved artifacts |
| --- | --- | --- |
| original Step 1 | `run_h1.py:60-81` fits physchem scaler on Step-1 train `ik14`; `fit_step1` restores `best["state"]` before saving predictions; checkpoint exists at `h3_selectivity/outputs/models/h1_embeddings/step1/step1_best_checkpoint.pt` with `best_epoch=40`, `early_stop_epoch=70`, scaler and state dict | no separate split-ID file beyond source split; maps include train+validation categories by design, so category-map construction is not fit-only |
| U10/M06 search/ensembles | configs U10/M06 and seeds 10-19 are saved in code/report; Stage 3 saved 20/20 checkpoints; `prepare_h1_final_stage3_ensembles.py:54-67` fits physchem and Uni-Mol scalers on `base["train_df"]["ik14"]`; `fit_save_verify` restores best validation state before saving; metadata says reload verification allclose with max diff 0.0 | Stage 3 maps include train+validation categories (`maps_and_tensors_with_maps` concatenates train and val), so category maps are not fit-only even though scalers are fit-only |
| final Uni-Mol cache | Stage 2 old safe cache SHA256 `6ad2d40a83c4dc8d34f843fead65b854027162881e37af9cc0c2cb217c20b37c`; extended test label-free cache SHA256 `eaf3fa6e059c068a7ad38e17ddc39be9187cf0dd169ffc0240bbf52b44c31fbe`; Stage 3 metadata points to `h3_selectivity/outputs/models/h1_embeddings/unimol/unimol_cls_safe.npz`; final test validation parity max absolute diff is 0.0 | no new identity check was run in this audit beyond reading saved Stage 2/Stage 3/Final summaries |
| five-fold CV | fold assignment saved in `paper_to_fold.csv`; inner early stopping uses held-out papers from outer train; scalers are fit on fold fit only; best inner-validation weights are restored before OOF prediction; 100/100 checkpoints found | CV checkpoints do not serialize category maps; OOF coverage is incomplete by 55 rows; no fallback inference was recomputed |
| train-dev diagnostic | split IDs saved in `h1_train_dev_split_seed42_ids.csv`; fit 5669/train-dev 1001; original-validation early stopping uses capped 733-row validation file; six checkpoints found; saved report records unknown categories as none | train-dev code is local under ignored outputs rather than original package source; still auditable from saved file and artifacts |
| regularization comparison | reused train-dev split; 12/12 candidate checkpoints found; optimizer groups show only added head/genotype decay changed; baseline/candidate row IDs identical; best epoch checks appended above match checkpoint/log minima | no model selection should be inferred from validation improvements because train-dev worsened and this was post-final-test exploratory |
| grouping controls | original validation rows in `h1_ensemble.csv` exist for `unimol_class`, `unimol_exon`, `morgan_class`, `morgan_exon`; later reconstruction found 20/20 checkpoints and validation reproduction diff 0.0 | original `tune_h1_arms2.py` did not save original checkpoints/preprocessing, only aggregate validation rows; later test comparison was reconstructed after final test evaluation |
| unknown-genotype handling | final test summary reports 4 H1 test rows with `Ex19del+L858R+T790M`, 0 H3 test rows; `run_h1_final_test_eval.py:136-215` uses class-gate fallback and zero genotype representation for unknown genotype; validation parity check max diff 0.0 | this approved fallback has not yet been applied to repair CV OOF missing rows |

### Experiment History Relative To Final Test
| analysis | timing classification | interpretation |
| --- | --- | --- |
| original Step 1, U01/M01/U10/M06 validation ensembles, validation grouping controls in `h1_ensemble.csv`, five-fold CV, and Stage 1-4 final test preparation | before final held-out test evaluation or part of the pre-test preparation path | can be treated as pre-final-test model development/validation evidence |
| final held-out test evaluation section | final test evaluation | preserves the reported final ensemble test results; validation parity check was passed before scoring |
| train-dev diagnostic, regularization comparison, regularization audit, and Robichaux-vs-exon grouping test comparison on test files | after final held-out test evaluation | exploratory/post-test analyses only; they should not be described as fresh untouched-test confirmation or used to tune final test claims |

### Issues And Actions
| issue | evidence/path | effect on interpretation | action needed |
| --- | --- | --- | --- |
| CV OOF incomplete coverage | `h3_selectivity/outputs/models_run1/h1_cv_part_a/all_seed_oof_predictions.csv`; 55 null `y_pred` rows, all `S768I/PACC` in fold 4 | existing CV metrics exclude 55/6670 rows and should be labeled incomplete coverage | if CV is used quantitatively, recompute CV inference from saved checkpoints with reconstructed maps and approved known-class/zero-genotype fallback; do not retrain |
| Validation row-count ambiguity | `run_h1.py:379-431`; `h1_final_splits_audit.json` raw val 1002, final val 733 | raw-validation and capped-final-validation results are not directly interchangeable | always name the validation source path and row count in result tables |
| Category maps sometimes include validation categories | Step 1 `run_h1.py:70-75`; Stage 3 `prepare_h1_final_stage3_ensembles.py:70-87`; tune code `tune_h1_v2.py:300-315` | scalers are fit-only, but category-map availability is not strictly fit-only in those experiments | describe as fit-only preprocessing for numeric scalers; separately disclose train+validation category maps where used |
| Original grouping controls lacked saved checkpoints | `tune_h1_arms2.py` appends aggregate rows only; no original `.pt` artifacts found for arms | original validation grouping rows are auditable as metrics but not as original fitted objects | use reconstructed checkpoints only with explicit note that reconstruction occurred later and validation reproduction diff was 0.0 |
| Post-final exploratory analyses exist | report sections after `## Final Held-Out Test Evaluation` include train-dev, grouping test comparison, and regularization comparison | later analyses can inform diagnosis but not untouched-test model selection claims | keep final test claims tied to the pre-specified U10/M06 final evaluation; label later work exploratory |
| Final unknown genotype fallback differs from CV original path | `run_h1_final_test_eval.py:136-215` vs `run_h1_cv_part_a.py:117-143` | final test can score known-class unknown genotype rows; original CV dropped analogous absent-genotype rows | consider a documented CV repair pass using the same approved fallback, without retraining |

### Result Table Verification Addendum
- Status: read saved predictions/summaries only. Simple MAE/MSE/Pearson values were recomputed from saved prediction files where noted; saved bootstrap intervals/differences were reused and not rerun.
- Corrected validation selectivity uses `DELTA_FIXED` rows from `h3_selectivity/outputs/models/h1_embeddings/h1_ensemble.csv`; older `DELTA` rows are obsolete for matched-pair interpretation.
- Final-test selectivity uses saved pair construction in `h3_selectivity/models/run_h1_final_test_eval.py:h3_pairs`, joining mutant rows to WT rows by `document_key` and `ik14`.
- Baseline statistics reported here are training-fitted baselines from saved artifacts (`train_mean`/`train_global_mean` and `train_class_mean`).

#### Main Potency Results
| dataset | model | n | papers | mae | mse | pearson | mae_boot_lo | mae_boot_hi | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original_validation | U10 | 1002 | 84 | 0.781171 | 1.063005 | 0.503453 | not available | not available | `h3_selectivity/outputs/models/h1_embeddings/h1_ensemble.csv` |
| original_validation | M06 | 1002 | 84 | 0.796135 | 1.102476 | 0.480120 | not available | not available | `h1_ensemble.csv` |
| original_validation | blend_U10_M06_w0.5 | 1002 | 84 | 0.767038 | 1.019580 | 0.522347 | not available | not available | `h1_ensemble.csv` |
| original_validation | train_global_mean | 1002 | 84 | 0.960648 | 1.445732 | not available | not available | not available | `h1_ensemble.csv` (`BASELINE,train_mean`) |
| original_validation | train_class_mean | 1002 | 84 | 0.939613 | 1.430199 | 0.146268 | not available | not available | `h1_ensemble.csv` |
| final_test | U10 | 734 | 69 | 0.853111 | 1.200890 | 0.382054 | 0.743117 | 0.973250 | `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/final_test_eval_summary.json` |
| final_test | M06 | 734 | 69 | 0.801170 | 1.000091 | 0.482475 | 0.717604 | 0.904101 | `final_test_eval_summary.json` |
| final_test | blend_U10_M06_w0.5 | 734 | 69 | 0.804889 | 1.037093 | 0.467841 | 0.709329 | 0.917526 | `final_test_eval_summary.json` |
| final_test | train_global_mean | 734 | 69 | 0.939711 | 1.292182 | not available | 0.862355 | 1.025566 | `final_test_eval_summary.json` |
| final_test | train_class_mean | 734 | 69 | 1.017738 | 1.581688 | -0.029162 | 0.882592 | 1.162634 | `final_test_eval_summary.json` |

#### Main Potency Paired Differences
| dataset | comparison | mae_diff | lo | hi | n_papers | source |
| --- | --- | --- | --- | --- | --- | --- |
| original_validation | U10 - M06 | -0.014963 | -0.083951 | 0.056551 | 84 | `h1_ensemble.csv` (`BOOT,U10,M06`) |
| original_validation | blend_U10_M06_w0.5 - U10 | -0.014133 | -0.045533 | 0.018334 | 84 | `h1_ensemble.csv` |
| final_test | blend_U10_M06_w0.5 - U10 | -0.048222 | -0.079192 | -0.015421 | 69 | `final_test_eval_summary.json` |
| final_test | blend_U10_M06_w0.5 - M06 | 0.003718 | -0.034275 | 0.039128 | 69 | `final_test_eval_summary.json` |
| final_test | blend_U10_M06_w0.5 - train_class_mean | -0.212850 | -0.306858 | -0.120772 | 69 | `final_test_eval_summary.json` |
| final_test | U10 - train_class_mean | -0.164627 | -0.257759 | -0.075460 | 69 | `final_test_eval_summary.json` |
| final_test | M06 - train_class_mean | -0.216568 | -0.326040 | -0.107315 | 69 | `final_test_eval_summary.json` |

#### Recomputed Final-Test Potency Check
Saved H1 final-test metrics were recomputed from `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv`. Differences reflect CSV float precision only.
| model | max_abs_diff_mae | max_abs_diff_mse | max_abs_diff_pearson | status |
| --- | --- | --- | --- | --- |
| U10 | 0.000000009 | 0.000000018 | 0.000000013 | match to saved prediction precision |
| M06 | 0.000000006 | 0.000000010 | 0.000000006 | match to saved prediction precision |
| blend_U10_M06_w0.5 | 0.000000005 | 0.000000014 | 0.000000012 | match to saved prediction precision |
| train_global_mean | 0.000000000 | 0.000000000 | not applicable | exact match |
| train_class_mean | 0.000000000 | 0.000000000 | 0.000000000 | exact match |

#### Selectivity Results
| dataset | model | wt_mode | n_pairs | n_papers | mae | mse | pearson | mae_boot_lo | mae_boot_hi | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original_validation | U10 | predicted_wt_corrected | 264 | 35 | 0.857161 | 1.283310 | 0.486934 | not available | not available | `h1_ensemble.csv` `DELTA_FIXED` |
| original_validation | M06 | predicted_wt_corrected | 264 | 35 | 0.856577 | 1.248987 | 0.516543 | not available | not available | `h1_ensemble.csv` `DELTA_FIXED` |
| original_validation | blend_U10_M06_w0.5 | predicted_wt_corrected | 264 | 35 | 0.844028 | 1.229922 | 0.521320 | not available | not available | `h1_ensemble.csv` `DELTA_FIXED` |
| original_validation | train_global_mean | predicted_wt_corrected | 264 | 35 | 1.214001 | 2.096332 | not available | not available | not available | `h1_ensemble.csv` `DELTA_FIXED,train_mean` |
| original_validation | train_class_mean | predicted_wt_corrected | 264 | 35 | 0.985378 | 1.738940 | 0.006932 | not available | not available | `h1_ensemble.csv` `DELTA_FIXED` |
| original_validation | zero_delta | predicted_wt_corrected | 264 | 35 | 1.214001 | 2.096332 | not available | not available | not available | `h1_ensemble.csv` `DELTA_FIXED` |
| original_validation | train_class_mean_delta | predicted_wt_corrected | 264 | 35 | 0.985378 | 1.738940 | 0.006932 | not available | not available | `h1_ensemble.csv` `DELTA_FIXED` |
| original_validation | U10 | measured_wt | 264 | 35 | 0.736879 | not available | not available | not available | not available | `h1_ensemble.csv` `DELTA_FIXED.delta_mae_measured_wt` only |
| original_validation | M06 | measured_wt | 264 | 35 | 0.712290 | not available | not available | not available | not available | `h1_ensemble.csv` `DELTA_FIXED.delta_mae_measured_wt` only |
| original_validation | blend_U10_M06_w0.5 | measured_wt | 264 | 35 | 0.709470 | not available | not available | not available | not available | `h1_ensemble.csv` `DELTA_FIXED.delta_mae_measured_wt` only |
| final_test | U10 | predicted_wt | 196 | 22 | 0.912669 | 1.297699 | 0.453710 | 0.756895 | 1.074760 | `final_test_eval_summary.json` |
| final_test | U10 | measured_wt | 196 | 22 | 0.683117 | 0.740452 | 0.738899 | 0.594732 | 0.780813 | `final_test_eval_summary.json` |
| final_test | M06 | predicted_wt | 196 | 22 | 0.862821 | 1.138889 | 0.504893 | 0.715717 | 1.031108 | `final_test_eval_summary.json` |
| final_test | M06 | measured_wt | 196 | 22 | 0.664402 | 0.682396 | 0.746822 | 0.578472 | 0.768426 | `final_test_eval_summary.json` |
| final_test | blend_U10_M06_w0.5 | predicted_wt | 196 | 22 | 0.877334 | 1.177238 | 0.499205 | 0.732062 | 1.037352 | `final_test_eval_summary.json` |
| final_test | blend_U10_M06_w0.5 | measured_wt | 196 | 22 | 0.647837 | 0.664995 | 0.756327 | 0.566071 | 0.748654 | `final_test_eval_summary.json` |
| final_test | train_global_mean | predicted_wt | 196 | 22 | 1.059396 | 1.629915 | 0.057257 | 0.911524 | 1.244122 | `final_test_eval_summary.json` |
| final_test | train_global_mean | measured_wt | 196 | 22 | 0.794352 | 0.946552 | 0.671552 | 0.674152 | 0.925443 | `final_test_eval_summary.json` |
| final_test | train_class_mean | predicted_wt | 196 | 22 | 0.992185 | 1.639550 | 0.210669 | 0.734127 | 1.261990 | `final_test_eval_summary.json` |
| final_test | train_class_mean | measured_wt | 196 | 22 | 0.740211 | 0.849140 | 0.702530 | 0.642397 | 0.850824 | `final_test_eval_summary.json` |

#### Selectivity Paired Differences And Intervals
| dataset | comparison | mae_diff | lo | hi | n_papers | source |
| --- | --- | --- | --- | --- | --- | --- |
| original_validation | U10 - train_class_mean_delta | -0.128217 | -0.254231 | -0.024160 | 35 | `h1_ensemble.csv` `BOOT_FIXED` |
| original_validation | U10 - zero_delta | -0.356840 | -0.499979 | -0.197936 | 35 | `h1_ensemble.csv` `BOOT_FIXED` |
| final_test | predicted_wt blend_U10_M06_w0.5 - U10 | -0.035336 | -0.070827 | 0.005209 | 22 | `final_test_eval_summary.json` |
| final_test | predicted_wt blend_U10_M06_w0.5 - M06 | 0.014513 | -0.028396 | 0.053617 | 22 | `final_test_eval_summary.json` |
| final_test | predicted_wt blend_U10_M06_w0.5 - train_class_mean | -0.114852 | -0.319162 | 0.081129 | 22 | `final_test_eval_summary.json` |
| final_test | predicted_wt U10 - train_class_mean | -0.079516 | -0.265096 | 0.096312 | 22 | `final_test_eval_summary.json` |
| final_test | predicted_wt M06 - train_class_mean | -0.129364 | -0.354922 | 0.087235 | 22 | `final_test_eval_summary.json` |
| final_test | measured_wt blend_U10_M06_w0.5 - U10 | -0.035279 | -0.074969 | 0.003623 | 22 | `final_test_eval_summary.json` |
| final_test | measured_wt blend_U10_M06_w0.5 - M06 | -0.016564 | -0.058318 | 0.029469 | 22 | `final_test_eval_summary.json` |
| final_test | measured_wt blend_U10_M06_w0.5 - train_class_mean | -0.092374 | -0.216434 | 0.043074 | 22 | `final_test_eval_summary.json` |
| final_test | measured_wt U10 - train_class_mean | -0.057094 | -0.197298 | 0.080065 | 22 | `final_test_eval_summary.json` |
| final_test | measured_wt M06 - train_class_mean | -0.075809 | -0.197615 | 0.068148 | 22 | `final_test_eval_summary.json` |

#### Obsolete Selectivity Rows
| model | obsolete_delta_mae | corrected_delta_mae | reason |
| --- | --- | --- | --- |
| U10 | 1.380431 | 0.857161 | `DELTA` rows used older WT indexing; use `DELTA_FIXED` |
| M06 | 1.316566 | 0.856577 | `DELTA` rows used older WT indexing; use `DELTA_FIXED` |
| blend_U10_M06_w0.5 | 1.326172 | 0.844028 | `DELTA` rows used older WT indexing; use `DELTA_FIXED` |

#### Grouping Controls
- Seeds: validation controls and reconstructed test controls use seeds 10-14. Genotype shift/delta is off for `unimol_class`, `unimol_exon`, `morgan_class`, and `morgan_exon`; gate count is 5 for these class/exon controls.
- Grouping controls are reference controls and are not mixed with tuned U10/M06 results.
- `random_mean` in `h1_ensemble.csv` is the mean over random-map prediction arrays before metric calculation, not a mean of metric scores; this is documented in the saved note `mean over random map0,map1,map2 rows`.

| dataset | model | n | papers | mae | mse | pearson | delta_mae_pred_wt | delta_pearson_pred_wt | n_pairs | pair_papers | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original_validation | unimol_class | 1002 | 84 | 0.801816 | 1.109601 | 0.483933 | 0.926582 | 0.412242 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | unimol_exon | 1002 | 84 | 0.875283 | 1.270550 | 0.385600 | 0.949594 | 0.299646 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | morgan_class | 1002 | 84 | 0.812161 | 1.154750 | 0.454418 | 0.878989 | 0.469353 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | morgan_exon | 1002 | 84 | 0.855133 | 1.205560 | 0.402874 | 0.923617 | 0.344020 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | unimol_random_map0 | 1002 | 84 | 0.850711 | 1.221825 | 0.406837 | 0.936335 | 0.332343 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | unimol_random_map1 | 1002 | 84 | 0.826559 | 1.167126 | 0.446287 | 0.927462 | 0.327447 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | unimol_random_map2 | 1002 | 84 | 0.822344 | 1.171543 | 0.450175 | 0.902770 | 0.404854 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | unimol_random_mean | 1002 | 84 | 0.824661 | 1.160143 | 0.445392 | 0.913380 | 0.372204 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | morgan_random_map0 | 1002 | 84 | 0.846099 | 1.172385 | 0.434102 | 0.880159 | 0.447453 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | morgan_random_map1 | 1002 | 84 | 0.826724 | 1.166026 | 0.439522 | 0.894021 | 0.405559 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | morgan_random_map2 | 1002 | 84 | 0.827775 | 1.186836 | 0.437175 | 0.882905 | 0.455804 | 264 | 35 | `h1_ensemble.csv` |
| original_validation | morgan_random_mean | 1002 | 84 | 0.827666 | 1.155728 | 0.444772 | 0.878164 | 0.450859 | 264 | 35 | `h1_ensemble.csv` |
| final_test | unimol_class | 734 | 69 | 0.848586 | 1.169516 | 0.400144 | not available | not available | not available | not available | `h1_grouping_test_compare/grouping_test_compare_summary.json` |
| final_test | unimol_exon | 734 | 69 | 0.884583 | 1.243278 | 0.336894 | not available | not available | not available | not available | `grouping_test_compare_summary.json` |
| final_test | morgan_class | 734 | 69 | 0.816595 | 1.051523 | 0.466343 | not available | not available | not available | not available | `grouping_test_compare_summary.json` |
| final_test | morgan_exon | 734 | 69 | 0.853730 | 1.114909 | 0.416049 | not available | not available | not available | not available | `grouping_test_compare_summary.json` |
| final_test_selectivity | unimol_class | not available | not available | not available | not available | not available | 0.936328 | 0.449190 | 196 | 22 | `grouping_test_compare_summary.json` |
| final_test_selectivity | unimol_exon | not available | not available | not available | not available | not available | 0.914858 | 0.400541 | 196 | 22 | `grouping_test_compare_summary.json` |
| final_test_selectivity | morgan_class | not available | not available | not available | not available | not available | 0.879259 | 0.512928 | 196 | 22 | `grouping_test_compare_summary.json` |
| final_test_selectivity | morgan_exon | not available | not available | not available | not available | not available | 0.890980 | 0.472949 | 196 | 22 | `grouping_test_compare_summary.json` |

#### Grouping Bootstrap Differences
| dataset | comparison | mae_diff | lo | hi | n_papers | note | source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original_validation | unimol_exon - unimol_class | 0.073467 | 0.038260 | 0.108819 | 84 | pooled val MAE paired paper bootstrap | `h1_ensemble.csv` |
| original_validation | unimol_exon - unimol_class | 0.023012 | -0.045756 | 0.092290 | 35 | delta MAE paired paper bootstrap | `h1_ensemble.csv` |
| original_validation | morgan_exon - morgan_class | 0.042972 | 0.005465 | 0.083174 | 84 | pooled val MAE paired paper bootstrap | `h1_ensemble.csv` |
| original_validation | morgan_exon - morgan_class | 0.044628 | -0.032616 | 0.141263 | 35 | delta MAE paired paper bootstrap | `h1_ensemble.csv` |
| original_validation | unimol_random_mean - unimol_class | 0.022844 | -0.001273 | 0.046147 | 84 | pooled val MAE paired paper bootstrap | `h1_ensemble.csv` |
| original_validation | unimol_random_mean - unimol_class | -0.013202 | -0.059416 | 0.029652 | 35 | delta MAE paired paper bootstrap | `h1_ensemble.csv` |
| original_validation | morgan_random_mean - morgan_class | 0.015505 | -0.008293 | 0.041426 | 84 | pooled val MAE paired paper bootstrap | `h1_ensemble.csv` |
| original_validation | morgan_random_mean - morgan_class | -0.000825 | -0.048181 | 0.053930 | 35 | delta MAE paired paper bootstrap | `h1_ensemble.csv` |
| final_test | unimol_exon - unimol_class | 0.035997 | -0.003951 | 0.075633 | 69 | H1 potency | `grouping_test_compare_summary.json` |
| final_test | morgan_exon - morgan_class | 0.037135 | -0.005821 | 0.083079 | 69 | H1 potency | `grouping_test_compare_summary.json` |
| final_test | predicted_wt unimol_exon - unimol_class | -0.021470 | -0.141185 | 0.086371 | 22 | H3 selectivity | `grouping_test_compare_summary.json` |
| final_test | predicted_wt morgan_exon - morgan_class | 0.011721 | -0.079236 | 0.091820 | 22 | H3 selectivity | `grouping_test_compare_summary.json` |
| final_test | measured_wt unimol_exon - unimol_class | 0.079454 | -0.007184 | 0.169816 | 22 | H3 selectivity | `grouping_test_compare_summary.json` |
| final_test | measured_wt morgan_exon - morgan_class | 0.021576 | -0.035041 | 0.080337 | 22 | H3 selectivity | `grouping_test_compare_summary.json` |

#### CV Diagnostics
| fold | model | n | mae | mse | pearson | source |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | U10 | 1334 | 0.916656 | 1.331195 | 0.405164 | `h1_cv_part_a/cv_report_data.json` |
| 0 | M06 | 1334 | 1.016536 | 1.629823 | 0.268286 | `cv_report_data.json` |
| 0 | blend_U10_M06_w0.5 | 1334 | 0.945142 | 1.399070 | 0.368751 | `cv_report_data.json` |
| 0 | train_mean | 1334 | 1.014815 | 1.585712 | not available | `cv_report_data.json` |
| 0 | train_class_mean | 1334 | 0.993293 | 1.460532 | 0.310718 | `cv_report_data.json` |
| 1 | U10 | 1334 | 0.818588 | 1.055023 | 0.579504 | `cv_report_data.json` |
| 1 | M06 | 1334 | 0.794780 | 1.041036 | 0.622036 | `cv_report_data.json` |
| 1 | blend_U10_M06_w0.5 | 1334 | 0.784585 | 0.957497 | 0.657278 | `cv_report_data.json` |
| 1 | train_mean | 1334 | 1.084680 | 1.645527 | not available | `cv_report_data.json` |
| 1 | train_class_mean | 1334 | 0.856749 | 1.157980 | 0.549222 | `cv_report_data.json` |
| 2 | U10 | 1334 | 1.087813 | 2.014778 | 0.187460 | `cv_report_data.json` |
| 2 | M06 | 1334 | 0.935484 | 1.483738 | 0.427411 | `cv_report_data.json` |
| 2 | blend_U10_M06_w0.5 | 1334 | 0.992264 | 1.679215 | 0.326632 | `cv_report_data.json` |
| 2 | train_mean | 1334 | 1.081082 | 1.712757 | not available | `cv_report_data.json` |
| 2 | train_class_mean | 1334 | 1.158745 | 1.955163 | 0.024334 | `cv_report_data.json` |
| 3 | U10 | 1334 | 0.748821 | 0.943942 | 0.494198 | `cv_report_data.json` |
| 3 | M06 | 1334 | 0.703230 | 0.874175 | 0.569296 | `cv_report_data.json` |
| 3 | blend_U10_M06_w0.5 | 1334 | 0.706502 | 0.864817 | 0.562221 | `cv_report_data.json` |
| 3 | train_mean | 1334 | 0.866056 | 1.178419 | not available | `cv_report_data.json` |
| 3 | train_class_mean | 1334 | 0.844051 | 1.148559 | 0.252700 | `cv_report_data.json` |
| 4 | U10 | 1279 | 0.937639 | 1.618323 | 0.572064 | `cv_report_data.json` |
| 4 | M06 | 1279 | 0.907446 | 1.588685 | 0.594202 | `cv_report_data.json` |
| 4 | blend_U10_M06_w0.5 | 1279 | 0.903926 | 1.544905 | 0.619094 | `cv_report_data.json` |
| 4 | train_mean | 1334 | 1.185670 | 2.314600 | not available | `cv_report_data.json` |
| 4 | train_class_mean | 1334 | 1.129417 | 2.078751 | 0.331627 | `cv_report_data.json` |

CV pooled metrics:
| model | n | mae | mse | pearson | coverage | source |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | 6615 | 0.901606 | 1.390776 | 0.417683 | 6615/6670 predicted; 55 excluded `S768I/PACC` fold 4 | `cv_report_data.json` |
| M06 | 6615 | 0.871196 | 1.321287 | 0.471615 | 6615/6670 predicted; 55 excluded `S768I/PACC` fold 4 | `cv_report_data.json` |
| blend_U10_M06_w0.5 | 6615 | 0.866173 | 1.286974 | 0.478057 | 6615/6670 predicted; 55 excluded `S768I/PACC` fold 4 | `cv_report_data.json` |
| train_mean | 6670 | 1.046461 | 1.687403 | -0.152236 | baseline covers 6670; model OOF coverage incomplete | `cv_report_data.json` |
| train_class_mean | 6670 | 0.996451 | 1.560197 | 0.258929 | baseline covers 6670; model OOF coverage incomplete | `cv_report_data.json` |

#### Train-Dev Diagnostics
| split | model | n | mae | mse | pearson | source |
| --- | --- | --- | --- | --- | --- | --- |
| fit | U10 | 5669 | 0.239890 | 0.123746 | 0.965148 | `h1_train_dev_diag_report_data.json` |
| fit | M06 | 5669 | 0.629579 | 0.661502 | 0.792225 | `h1_train_dev_diag_report_data.json` |
| fit | blend_U10_M06_w0.5 | 5669 | 0.410635 | 0.288379 | 0.931911 | `h1_train_dev_diag_report_data.json` |
| fit | fit_global_mean | 5669 | 1.036240 | 1.654024 | not available | `h1_train_dev_diag_report_data.json` |
| fit | fit_class_mean | 5669 | 0.959105 | 1.457923 | 0.344325 | `h1_train_dev_diag_report_data.json` |
| train_dev | U10 | 1001 | 0.496469 | 0.430866 | 0.865596 | `h1_train_dev_diag_report_data.json` |
| train_dev | M06 | 1001 | 0.646621 | 0.668582 | 0.792192 | `h1_train_dev_diag_report_data.json` |
| train_dev | blend_U10_M06_w0.5 | 1001 | 0.545574 | 0.476273 | 0.864036 | `h1_train_dev_diag_report_data.json` |
| train_dev | fit_global_mean | 1001 | 1.043756 | 1.689438 | not available | `h1_train_dev_diag_report_data.json` |
| train_dev | fit_class_mean | 1001 | 0.959338 | 1.475140 | 0.356679 | `h1_train_dev_diag_report_data.json` |
| validation | U10 | 733 | 0.842013 | 1.177204 | 0.397077 | `h1_train_dev_diag_report_data.json` |
| validation | M06 | 733 | 0.854424 | 1.174266 | 0.367500 | `h1_train_dev_diag_report_data.json` |
| validation | blend_U10_M06_w0.5 | 733 | 0.826751 | 1.108919 | 0.427727 | `h1_train_dev_diag_report_data.json` |
| validation | fit_global_mean | 733 | 0.949654 | 1.428527 | not available | `h1_train_dev_diag_report_data.json` |
| validation | fit_class_mean | 733 | 0.915960 | 1.394862 | 0.137186 | `h1_train_dev_diag_report_data.json` |

Train-dev compound seen/unseen:
| stratum | model | n | mae | mse | pearson | source |
| --- | --- | --- | --- | --- | --- | --- |
| seen_in_fit | U10 | 687 | 0.470537 | 0.388141 | 0.869198 | `h1_train_dev_diag_report_data.json` |
| seen_in_fit | M06 | 687 | 0.680616 | 0.721012 | 0.753876 | `h1_train_dev_diag_report_data.json` |
| seen_in_fit | blend_U10_M06_w0.5 | 687 | 0.547767 | 0.466464 | 0.859410 | `h1_train_dev_diag_report_data.json` |
| unseen_in_fit | U10 | 314 | 0.553206 | 0.524344 | 0.857434 | `h1_train_dev_diag_report_data.json` |
| unseen_in_fit | M06 | 314 | 0.572242 | 0.553872 | 0.863077 | `h1_train_dev_diag_report_data.json` |
| unseen_in_fit | blend_U10_M06_w0.5 | 314 | 0.540777 | 0.497734 | 0.877092 | `h1_train_dev_diag_report_data.json` |

#### Regularization Diagnostics
| split | config | candidate | n | mae | mse | baseline_mae | baseline_mse | mae_diff_vs_baseline | mse_diff_vs_baseline | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fit | U10 | headwd_1e-4 | 5669 | 0.297356 | 0.173279 | 0.239890 | 0.123746 | 0.057466 | 0.049533 | `h1_train_dev_reg_compare_summary.json` |
| fit | U10 | headwd_1e-3 | 5669 | 0.326815 | 0.199893 | 0.239890 | 0.123746 | 0.086925 | 0.076146 | `h1_train_dev_reg_compare_summary.json` |
| fit | M06 | headwd_1e-4 | 5669 | 0.630242 | 0.662677 | 0.629579 | 0.661502 | 0.000663 | 0.001175 | `h1_train_dev_reg_compare_summary.json` |
| fit | M06 | headwd_1e-3 | 5669 | 0.631758 | 0.665022 | 0.629579 | 0.661502 | 0.002180 | 0.003521 | `h1_train_dev_reg_compare_summary.json` |
| train_dev | U10 | headwd_1e-4 | 1001 | 0.511816 | 0.441880 | 0.496469 | 0.430866 | 0.015347 | 0.011014 | `h1_train_dev_reg_compare_summary.json` |
| train_dev | U10 | headwd_1e-3 | 1001 | 0.531448 | 0.476654 | 0.496469 | 0.430866 | 0.034979 | 0.045787 | `h1_train_dev_reg_compare_summary.json` |
| train_dev | M06 | headwd_1e-4 | 1001 | 0.647228 | 0.669583 | 0.646621 | 0.668582 | 0.000607 | 0.001001 | `h1_train_dev_reg_compare_summary.json` |
| train_dev | M06 | headwd_1e-3 | 1001 | 0.648741 | 0.672416 | 0.646621 | 0.668582 | 0.002121 | 0.003834 | `h1_train_dev_reg_compare_summary.json` |
| validation | U10 | headwd_1e-4 | 733 | 0.833971 | 1.148600 | 0.842013 | 1.177204 | -0.008041 | -0.028604 | `h1_train_dev_reg_compare_summary.json` |
| validation | U10 | headwd_1e-3 | 733 | 0.838593 | 1.158233 | 0.842013 | 1.177204 | -0.003420 | -0.018971 | `h1_train_dev_reg_compare_summary.json` |
| validation | M06 | headwd_1e-4 | 733 | 0.853917 | 1.173674 | 0.854424 | 1.174266 | -0.000506 | -0.000592 | `h1_train_dev_reg_compare_summary.json` |
| validation | M06 | headwd_1e-3 | 733 | 0.852307 | 1.170386 | 0.854424 | 1.174266 | -0.002116 | -0.003880 | `h1_train_dev_reg_compare_summary.json` |

Regularization parameter groups and `lam`:
| config | candidate | group | weight_decay | n_params | lam | source |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | headwd_1e-4 | encoder/adaptor existing decay | 0.010000 | 182912 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-4 | added head/genotype decay | 0.000100 | 11808 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-4 | head no-decay exclusions | 0.000000 | 101 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-3 | encoder/adaptor existing decay | 0.010000 | 182912 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-3 | added head/genotype decay | 0.001000 | 11808 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-3 | head no-decay exclusions | 0.000000 | 101 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-4 | encoder/adaptor existing decay | 0.001000 | 576128 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-4 | added head/genotype decay | 0.000100 | 11808 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-4 | head no-decay exclusions | 0.000000 | 101 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-3 | encoder/adaptor existing decay | 0.001000 | 576128 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-3 | added head/genotype decay | 0.001000 | 11808 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-3 | head no-decay exclusions | 0.000000 | 101 | 0.000000 | `h1_train_dev_reg_compare_summary.json` |

Regularization selected epochs:
| config | candidate | seed | best_epoch | early_stop_epoch | best_validation_mae | source |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | headwd_1e-4 | 10 | 24 | 54 | 0.866931 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-4 | 11 | 16 | 46 | 0.875794 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-4 | 12 | 12 | 42 | 0.853629 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-3 | 10 | 4 | 34 | 0.887255 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-3 | 11 | 36 | 66 | 0.867394 | `h1_train_dev_reg_compare_summary.json` |
| U10 | headwd_1e-3 | 12 | 15 | 45 | 0.856173 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-4 | 10 | 0 | 50 | 0.861411 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-4 | 11 | 0 | 50 | 0.870976 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-4 | 12 | 1 | 51 | 0.872119 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-3 | 10 | 0 | 50 | 0.861315 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-3 | 11 | 0 | 50 | 0.869255 | `h1_train_dev_reg_compare_summary.json` |
| M06 | headwd_1e-3 | 12 | 1 | 51 | 0.867731 | `h1_train_dev_reg_compare_summary.json` |

#### Reporting Classification
| class | results | qualification |
| --- | --- | --- |
| Verified primary results suitable for the report | U10/M06/fixed 50/50 blend final H1 potency and final H3 matched-pair selectivity from `final_test_eval_summary.json`, with training-only baselines and saved bootstrap intervals | Use as final held-out results; mention H1 test unknown genotype fallback for 4 rows and validation parity max diff 0.0 |
| Exploratory results requiring qualification | train-dev diagnostic, regularization comparison, grouping test comparison, post-final grouping controls on test files | These occurred after final test evaluation or were diagnostic; do not present as untouched-test confirmation or tuning justification |
| Unresolved issues and missing artifacts | CV OOF has 55 missing `S768I/PACC` rows; original grouping controls saved aggregate validation rows but not original checkpoints; validation results mix raw 1002-row and capped 733-row validation files | Label CV as incomplete coverage until repaired without retraining; always state validation source path and row count; treat reconstructed grouping checkpoints as later reconstructions with validation reproduction diff 0.0 |

## Failure Analysis (post-test, descriptive)

### Stage 0: verification

OBSERVATION: Source directory `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/` is under Git-ignored `h3_selectivity/outputs/models_run1/`. No raw tables or helper files were written during this stage. Metric definitions in the tables below are row-weighted MAE = mean absolute error, MSE = mean squared error, and Pearson = sample Pearson correlation from saved CSV columns. Paper-macro summaries were not computed in Stage 0.

OBSERVATION: Final-test file inventory.

| source file | rows | papers | shape | available columns summary | metric definition |
| --- | --- | --- | --- | --- | --- |
| `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv` | 734 | 69 | 734 x 18 | `split`, `resolved_compound_id`, `ik14`, `smiles`, `genotype_label`, `class`, `document_key`, `assay_format`, `relation`, `pIC50`, `n_rep`, `spread`, `seen_in_h1_train_ik14`, `U10`, `M06`, `blend_U10_M06_w0.5`, `train_global_mean`, `train_class_mean`; dtypes are string/object for identifiers, `bool` for `seen_in_h1_train_ik14`, numeric for `pIC50`, replicate/spread, predictors, and baselines | inventory only |
| `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h3_test_pair_predictions.csv` | 196 | 22 | 196 x 30 | H3 pair rows include the H1-style metadata plus `role`, `wt_true`, `delta`, and predicted-WT/measured-WT delta columns for U10, M06, blend, and baselines; numeric metric columns are `float64` | inventory only |
| `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h3_test_single_row_predictions.csv` | 456 | 22 | 456 x 18 | H3 single-row predictions include H1-style metadata plus `role` and duplicated `assay_format.1`; predictors are U10, M06, and fixed blend | inventory only |
| `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/final_test_eval_summary.json` | not applicable | not applicable | JSON object with 14 top-level keys | `validation_check`, `unknown_class_source`, `unknown_class_sources_detail`, `unknown_h1_rows`, `unknown_h3_rows`, `count_rows`, `h1_overall`, `h1_class`, `h1_seen`, `h1_boot_compare`, `h3_selectivity`, `h3_boot_compare`, `raw_outputs`, `loaded_checkpoints` | inventory only |

OBSERVATION: Metadata present in saved final-test rows includes `document_key`, `resolved_compound_id`, `ik14`, `smiles`, `genotype_label`, `class`, `assay_format`, `pIC50`, `split`, `seen_in_h1_train_ik14`, and predictors `U10`, `M06`, `blend_U10_M06_w0.5`. No ATP or assay-condition columns were present in the final-test prediction files.

OBSERVATION: Identity and unit checks.

| source file | rows | papers | check | result | metric definition |
| --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 | 69 | full-row duplicate count | 0 | duplicate count |
| `h1_test_predictions.csv` | 734 | 69 | candidate ID duplicate counts | `document_key+ik14+genotype_label`: 37; `document_key+ik14+class`: 56; `document_key+ik14`: 232 | duplicate count |
| `h3_test_pair_predictions.csv` | 196 | 22 | full-row duplicate count | 0 | duplicate count |
| `h3_test_pair_predictions.csv` | 196 | 22 | candidate ID duplicate counts | `document_key+ik14+genotype_label`: 13; `document_key+ik14+class`: 25; `document_key+ik14`: 56 | duplicate count |
| `h3_test_single_row_predictions.csv` | 456 | 22 | full-row duplicate count | 57 | duplicate count |
| `h3_test_single_row_predictions.csv` | 456 | 22 | candidate ID duplicate counts | `document_key+ik14+genotype_label`: 78; `document_key+ik14+class`: 99; `document_key+ik14`: 278 | duplicate count |
| `h1_test_predictions.csv` | 734 | 69 | target units | target column is `pIC50`; no alternate unit column present | inventory only |
| `h1_test_predictions.csv` | 734 | 69 | blend identity | max absolute difference between saved blend and `0.5*U10 + 0.5*M06` = 0.000001000000001 | max absolute row-wise difference |

OBSERVATION: Audited final-test numbers reproduced from saved prediction files; all differences are within saved CSV precision.

| source file | rows | papers | audited quantity | computed | expected | diff | status | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 | 69 | test row count | 734 | 734 | 0 | MATCH | count |
| `h1_test_predictions.csv` | 734 | 69 | test paper count | 69 | 69 | 0 | MATCH | unique `document_key` count |
| `h1_test_predictions.csv` | 734 | 69 | U10 MAE | 0.853111107 | 0.853111 | 0.000000107 | MATCH | row-weighted MAE vs `pIC50` |
| `h1_test_predictions.csv` | 734 | 69 | M06 MAE | 0.801170226 | 0.801170 | 0.000000226 | MATCH | row-weighted MAE vs `pIC50` |
| `h1_test_predictions.csv` | 734 | 69 | blend MAE | 0.804888689 | 0.804889 | -0.000000311 | MATCH | row-weighted MAE vs `pIC50` |
| `h1_test_predictions.csv` | 734 | 69 | U10 MSE | 1.200889944 | 1.200890 | -0.000000056 | MATCH | row-weighted MSE vs `pIC50` |
| `h1_test_predictions.csv` | 734 | 69 | M06 MSE | 1.000091247 | 1.000091 | 0.000000247 | MATCH | row-weighted MSE vs `pIC50` |
| `h1_test_predictions.csv` | 734 | 69 | blend MSE | 1.037093422 | 1.037093 | 0.000000422 | MATCH | row-weighted MSE vs `pIC50` |
| `h1_test_predictions.csv` | 734 | 69 | U10 Pearson | 0.382053553 | 0.382054 | -0.000000447 | MATCH | Pearson vs `pIC50` |
| `h1_test_predictions.csv` | 734 | 69 | M06 Pearson | 0.482474634 | 0.482475 | -0.000000366 | MATCH | Pearson vs `pIC50` |
| `h1_test_predictions.csv` | 734 | 69 | blend Pearson | 0.467840987 | 0.467841 | -0.000000013 | MATCH | Pearson vs `pIC50` |
| `h1_test_predictions.csv` | 68 | 16 | blend MAE on seen compounds | 0.412113645 | 0.412114 | -0.000000355 | MATCH | row-weighted MAE where `seen_in_h1_train_ik14=True` |
| `h1_test_predictions.csv` | 666 | 62 | blend MAE on unseen compounds | 0.844991847 | 0.844992 | -0.000000153 | MATCH | row-weighted MAE where `seen_in_h1_train_ik14=False` |
| `h1_test_predictions.csv` | 262 | 34 | WT blend MAE | 0.971891462 | 0.971891 | 0.000000462 | MATCH | row-weighted MAE where `class=WT` |
| `h1_test_predictions.csv` | 262 | 34 | WT PACC row count | 0 | 0 | 0 | MATCH | rows with `class=WT` and `class=PACC` |
| `h3_test_pair_predictions.csv` | 196 | 22 | selectivity pair count | 196 | 196 | 0 | MATCH | row count |
| `h3_test_pair_predictions.csv` | 196 | 22 | selectivity paper count | 22 | 22 | 0 | MATCH | unique `document_key` count |
| `h3_test_pair_predictions.csv` | 196 | 22 | predicted-WT U10 MAE | 0.912669456 | 0.912669 | 0.000000456 | MATCH | row-weighted MAE of `delta_predicted_wt_U10` vs `delta` |
| `h3_test_pair_predictions.csv` | 196 | 22 | predicted-WT M06 MAE | 0.862820685 | 0.862821 | -0.000000315 | MATCH | row-weighted MAE of `delta_predicted_wt_M06` vs `delta` |
| `h3_test_pair_predictions.csv` | 196 | 22 | predicted-WT blend MAE | 0.877333506 | 0.877334 | -0.000000494 | MATCH | row-weighted MAE of `delta_predicted_wt_blend_U10_M06_w0.5` vs `delta` |
| `h3_test_pair_predictions.csv` | 196 | 22 | measured-WT U10 MAE | 0.683116603 | 0.683117 | -0.000000397 | MATCH | row-weighted MAE of `delta_measured_wt_U10` vs `delta` |
| `h3_test_pair_predictions.csv` | 196 | 22 | measured-WT M06 MAE | 0.664401519 | 0.664402 | -0.000000481 | MATCH | row-weighted MAE of `delta_measured_wt_M06` vs `delta` |
| `h3_test_pair_predictions.csv` | 196 | 22 | measured-WT blend MAE | 0.647837177 | 0.647837 | 0.000000177 | MATCH | row-weighted MAE of `delta_measured_wt_blend_U10_M06_w0.5` vs `delta` |

OBSERVATION: Final-test selectivity uses the corrected pairing convention in `h3_selectivity/models/run_h1_final_test_eval.py:h3_pairs`, which joins mutant rows to WT rows by `document_key` and `ik14`, sets `wt_true` from grouped WT `pIC50`, computes `delta = pIC50 - wt_true`, and computes `delta_predicted_wt_*` and `delta_measured_wt_*` columns. This matches the corrected `DELTA_FIXED` convention and does not use obsolete `DELTA` rows from `h1_ensemble.csv`.

OBSERVATION: The 4 rows with `genotype_label=Ex19del+L858R+T790M` in `h1_test_predictions.csv` all carry class gate `T790M-like-3S` and are all from `document_key=CHEMBL5726142`.

OBSERVATION: Field availability for planned stages A-G.

| stage | source file | rows | papers | available fields | missing fields | calculations needing extra approval | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: H1 overall potency | `h1_test_predictions.csv` | 734 | 69 | paper ID, compound IDs, SMILES, genotype, class, assay format, `pIC50`, split, seen-in-train flag, U10/M06/blend predictions | ATP and assay-condition columns | none for requested saved-count and row-weighted MAE/MSE/Pearson checks | inventory |
| B: H1 seen/unseen compound | `h1_test_predictions.csv` | 734 | 69 | same as Stage A plus `seen_in_h1_train_ik14` | ATP and assay-condition columns | none for requested saved seen/unseen row-weighted MAE/count checks | inventory |
| C: H1 class/WT strata | `h1_test_predictions.csv` | 734 | 69 | same as Stage A plus `class` | ATP and assay-condition columns | new paper-level bootstrap intervals would need approval | inventory |
| D: H3 selectivity pairs | `h3_test_pair_predictions.csv` | 196 | 22 | pair metadata, `wt_true`, `delta`, predicted-WT deltas, measured-WT deltas | ATP and assay-condition columns | new bootstrap intervals would need approval unless reusing saved JSON intervals | inventory |
| E: unknown genotype rows | `h1_test_predictions.csv`; `final_test_eval_summary.json` | 4 unknown-genotype H1 rows | 1 | genotype, class gate, document, compounds, assay format, predictors | explicit gate-source column is absent from CSV, but summary JSON records the class source | none for listing saved rows and class counts | inventory |
| F: assay/condition stratification | `h1_test_predictions.csv`; `h3_test_pair_predictions.csv` | 734 H1; 196 H3 pairs | 69 H1; 22 H3 pairs | `assay_format` | ATP and assay-condition columns | any external data join or new condition-derived subgrouping would need approval | inventory |
| G: nearest-neighbour/Tanimoto | final-test prediction files plus existing code references | 734 H1 available for SMILES-based computation if approved | 69 | SMILES and `ik14` are available; existing code references include `h3_selectivity/models/features.py` and `h3_selectivity/data_checks/similarity_audit.py` | no saved final-test Tanimoto column or saved final-test Morgan feature table in `final_test_eval/` | needs approval; existing saved SMILES and existing code can compute fingerprints if RDKit is already available, but this would regenerate descriptors/fingerprints from saved SMILES rather than read a saved final-test feature table | inventory |

OBSERVATION: Duplicate clarification from `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv` only: 160 `ik14` values appear in more than one row, covering 394/734 rows and 34/69 papers.
OBSERVATION: Exact-key duplicates using `(document_key, ik14, genotype_label, assay_format)` comprise 34 keys, 71/734 rows, and 7/69 papers; the exact-key duplicate groups are DESCRIPTIVE ONLY because each group is within one paper (<3 papers).
OBSERVATION: Among exact-key duplicate groups, true-`pIC50` spread (`max - min`) is nonzero for 34/34 keys; maximum spread is 2.443263 pIC50 units.
OBSERVATION: Up to 10 exact-key duplicate example rows with true `pIC50` and U10/M06/blend predictions are shown in the table below; full raw duplicate tables are saved under Git-ignored `h3_selectivity/outputs/models_run1/h1_failure_analysis_post_test/`.
OBSERVATION: These duplicate rows were not dropped, merged, relabeled, or otherwise changed.

| source file | denominator | document_key | ik14 | genotype_label | assay_format | pIC50 | U10 | M06 | blend_U10_M06_w0.5 | key_rows | key_true_spread | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL5252660 | IQJPWAAWPFBLPZ | Ex19del+T790M | biochemical | 6.954677 | 7.132810 | 7.435553 | 7.284182 | 3 | 2.443263 | exact-key duplicate example; DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL5252660 | IQJPWAAWPFBLPZ | Ex19del+T790M | biochemical | 8.920819 | 7.132810 | 7.435553 | 7.284182 | 3 | 2.443263 | exact-key duplicate example; DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL5252660 | IQJPWAAWPFBLPZ | Ex19del+T790M | biochemical | 9.397940 | 7.132810 | 7.435553 | 7.284182 | 3 | 2.443263 | exact-key duplicate example; DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL5252660 | SJLAAMAKAKHNLF | Ex19del+T790M | biochemical | 6.130182 | 7.294920 | 7.081557 | 7.188239 | 2 | 2.137424 | exact-key duplicate example; DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL5252660 | SJLAAMAKAKHNLF | Ex19del+T790M | biochemical | 8.267606 | 7.294920 | 7.081557 | 7.188239 | 2 | 2.137424 | exact-key duplicate example; DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL4118234 | BLEXFAVHCWOELK | L858R+T790M | biochemical | 6.885389 | 7.541025 | 7.782599 | 7.661812 | 2 | 0.747255 | exact-key duplicate example; DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL4118234 | BLEXFAVHCWOELK | L858R+T790M | biochemical | 7.632644 | 7.541025 | 7.782599 | 7.661812 | 2 | 0.747255 | exact-key duplicate example; DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL3351667 | LHHLPNVJMCVRGH | WT | biochemical | 9.050610 | 7.251321 | 7.620374 | 7.435847 | 2 | 0.694118 | exact-key duplicate example; DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL3351667 | LHHLPNVJMCVRGH | WT | biochemical | 9.744727 | 7.251321 | 7.620374 | 7.435847 | 2 | 0.694118 | exact-key duplicate example; DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | CHEMBL3351667 | HZBHTRUJNPPRNW | T790M | biochemical | 7.588380 | 8.287100 | 8.133882 | 8.210491 | 2 | 0.669681 | exact-key duplicate example; DESCRIPTIVE ONLY |

### Stage A: paper-level concentration

OBSERVATION: Stage A uses `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv` with 734 rows and 69 papers. Per-paper raw metrics for U10, M06, and fixed blend are saved in Git-ignored `h3_selectivity/outputs/models_run1/h1_failure_analysis_post_test/stage_a_per_paper_metrics_h1_test.csv`; each per-paper row is DESCRIPTIVE ONLY because it is one paper (<3 papers), and rows with `n_rows < 10` are also DESCRIPTIVE ONLY by row count. Metric definitions: MAE is mean absolute error, signed bias is mean `(pred - true)`, MSE is mean squared error, absolute-error share is paper absolute-error sum divided by total absolute-error sum for the model, and squared-error share is paper squared-error sum divided by total squared-error sum for the model.

OBSERVATION: Pooled row-weighted metrics and paper-macro metrics differ because the paper-macro value gives each paper equal weight regardless of row count.

| source file | denominator | model | pooled_row_weighted_mae | paper_macro_mae | pooled_row_weighted_mse | paper_macro_mse | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | 0.853111 | 0.969260 | 1.200890 | 1.647250 | pooled over rows vs unweighted mean over paper-level metrics |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | 0.801170 | 0.891018 | 1.000091 | 1.288553 | pooled over rows vs unweighted mean over paper-level metrics |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | 0.804889 | 0.906790 | 1.037093 | 1.382640 | pooled over rows vs unweighted mean over paper-level metrics |

OBSERVATION: Squared error is concentrated across papers as follows.

| source file | denominator | model | papers_for_50pct_sq_error | papers_for_80pct_sq_error | metric definition |
| --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | 10 | 25 | number of papers needed after sorting by descending squared-error share |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | 12 | 26 | number of papers needed after sorting by descending squared-error share |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | 11 | 26 | number of papers needed after sorting by descending squared-error share |

OBSERVATION: Top 10 papers by squared-error share are shown below. Each listed paper is DESCRIPTIVE ONLY because each row is a single-paper group (<3 papers), and rows with `n_rows < 10` are also DESCRIPTIVE ONLY by row count.

| source file | denominator | model | document_key | n_rows | class_mix | assay_format_mix | frac_seen_in_train | mae | bias_pred_minus_true | mse | share_total_sq_error | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL5543120 | 32 | WT:32 | biochemical:32 | 0.000000 | 1.654679 | -1.654679 | 3.105984 | 0.112759 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL3351739 | 18 | WT:18 | biochemical:18 | 0.000000 | 1.614384 | -1.614384 | 3.061753 | 0.062524 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL6127025 | 33 | T790M-like-3R:18; WT:15 | biochemical:18; cellular:15 | 0.000000 | 1.051703 | -1.044478 | 1.561236 | 0.058450 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL3351667 | 37 | T790M-like-3S:14; WT:23 | biochemical:37 | 0.000000 | 0.933990 | -0.732799 | 1.215178 | 0.051008 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL3817746 | 29 | Classical-Like:10; T790M-like-3S:9; WT:10 | biochemical:19; cellular:10 | 0.000000 | 0.987334 | -0.417050 | 1.395106 | 0.045899 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL3870325 | 12 | WT:12 | biochemical:12 | 0.000000 | 1.650429 | -1.650429 | 3.359196 | 0.045732 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL5143652 | 27 | T790M-like-3S:27 | cellular:27 | 0.000000 | 1.045982 | -1.026184 | 1.395724 | 0.042753 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL4765304 | 3 | Classical-Like:1; T790M-like-3S:2 | biochemical:3 | 0.000000 | 3.193959 | 3.193959 | 10.290190 | 0.035022 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL4665812 | 8 | Classical-Like:4; T790M-like-3S:4 | cellular:8 | 0.000000 | 1.531254 | -1.339936 | 3.821335 | 0.034682 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL4831496 | 29 | T790M-like-3S:15; WT:14 | biochemical:29 | 0.034483 | 0.700202 | -0.485981 | 0.958409 | 0.031532 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL5543120 | 32 | WT:32 | biochemical:32 | 0.000000 | 1.534487 | -1.529686 | 2.825048 | 0.123152 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL3351667 | 37 | T790M-like-3S:14; WT:23 | biochemical:37 | 0.000000 | 0.824376 | -0.609030 | 0.981115 | 0.049452 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL6127025 | 33 | T790M-like-3R:18; WT:15 | biochemical:18; cellular:15 | 0.000000 | 0.752158 | -0.744516 | 0.852975 | 0.038346 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL2346524 | 37 | Classical-Like:19; WT:18 | cellular:37 | 0.000000 | 0.692110 | 0.440011 | 0.733465 | 0.036970 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL3351739 | 18 | WT:18 | biochemical:18 | 0.000000 | 1.072543 | -1.068385 | 1.474524 | 0.036157 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL3870325 | 12 | WT:12 | biochemical:12 | 0.000000 | 1.443922 | -1.443922 | 2.205900 | 0.036060 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL4665812 | 8 | Classical-Like:4; T790M-like-3S:4 | cellular:8 | 0.000000 | 1.496221 | -1.258890 | 3.301141 | 0.035976 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL4831496 | 29 | T790M-like-3S:15; WT:14 | biochemical:29 | 0.034483 | 0.757211 | -0.315185 | 0.907929 | 0.035869 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL3817746 | 29 | Classical-Like:10; T790M-like-3S:9; WT:10 | biochemical:19; cellular:10 | 0.000000 | 0.828826 | -0.255854 | 0.899075 | 0.035519 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL4765304 | 3 | Classical-Like:1; T790M-like-3S:2 | biochemical:3 | 0.000000 | 2.901551 | 2.901551 | 8.481703 | 0.034663 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL5543120 | 32 | WT:32 | biochemical:32 | 0.000000 | 1.592182 | -1.592182 | 2.929829 | 0.123162 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL3351667 | 37 | T790M-like-3S:14; WT:23 | biochemical:37 | 0.000000 | 0.873364 | -0.670914 | 1.078810 | 0.052436 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL3351739 | 18 | WT:18 | biochemical:18 | 0.000000 | 1.341384 | -1.341384 | 2.138783 | 0.050574 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL6127025 | 33 | T790M-like-3R:18; WT:15 | biochemical:18; cellular:15 | 0.000000 | 0.899435 | -0.894497 | 1.162531 | 0.050397 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL3870325 | 12 | WT:12 | biochemical:12 | 0.000000 | 1.547176 | -1.547176 | 2.695737 | 0.042496 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL3817746 | 29 | Classical-Like:10; T790M-like-3S:9; WT:10 | biochemical:19; cellular:10 | 0.000000 | 0.896077 | -0.336452 | 1.086466 | 0.041390 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL4665812 | 8 | Classical-Like:4; T790M-like-3S:4 | cellular:8 | 0.000000 | 1.513131 | -1.299413 | 3.517509 | 0.036967 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL4765304 | 3 | Classical-Like:1; T790M-like-3S:2 | biochemical:3 | 0.000000 | 3.047755 | 3.047755 | 9.363867 | 0.036903 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL4831496 | 29 | T790M-like-3S:15; WT:14 | biochemical:29 | 0.034483 | 0.693100 | -0.400583 | 0.889463 | 0.033885 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL5143652 | 27 | T790M-like-3S:27 | cellular:27 | 0.000000 | 0.798795 | -0.794313 | 0.846667 | 0.030030 | DESCRIPTIVE ONLY |

OBSERVATION: Restricting the top-10 squared-error-share ranking to papers with at least 5 rows changes only the entries that previously had fewer than 5 rows. Each listed paper remains DESCRIPTIVE ONLY because each row is a single-paper group (<3 papers), and rows with `n_rows < 10` remain DESCRIPTIVE ONLY by row count.

| source file | denominator | model | document_key | n_rows | class_mix | assay_format_mix | frac_seen_in_train | mae | bias_pred_minus_true | mse | share_total_sq_error | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL5543120 | 32 | WT:32 | biochemical:32 | 0.000000 | 1.654679 | -1.654679 | 3.105984 | 0.112759 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL3351739 | 18 | WT:18 | biochemical:18 | 0.000000 | 1.614384 | -1.614384 | 3.061753 | 0.062524 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL6127025 | 33 | T790M-like-3R:18; WT:15 | biochemical:18; cellular:15 | 0.000000 | 1.051703 | -1.044478 | 1.561236 | 0.058450 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL3351667 | 37 | T790M-like-3S:14; WT:23 | biochemical:37 | 0.000000 | 0.933990 | -0.732799 | 1.215178 | 0.051008 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL3817746 | 29 | Classical-Like:10; T790M-like-3S:9; WT:10 | biochemical:19; cellular:10 | 0.000000 | 0.987334 | -0.417050 | 1.395106 | 0.045899 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL3870325 | 12 | WT:12 | biochemical:12 | 0.000000 | 1.650429 | -1.650429 | 3.359196 | 0.045732 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL5143652 | 27 | T790M-like-3S:27 | cellular:27 | 0.000000 | 1.045982 | -1.026184 | 1.395724 | 0.042753 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL4665812 | 8 | Classical-Like:4; T790M-like-3S:4 | cellular:8 | 0.000000 | 1.531254 | -1.339936 | 3.821335 | 0.034682 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL4831496 | 29 | T790M-like-3S:15; WT:14 | biochemical:29 | 0.034483 | 0.700202 | -0.485981 | 0.958409 | 0.031532 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | CHEMBL5030539 | 7 | WT:7 | biochemical:7 | 0.857143 | 1.793037 | -1.793037 | 3.252642 | 0.025831 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL5543120 | 32 | WT:32 | biochemical:32 | 0.000000 | 1.534487 | -1.529686 | 2.825048 | 0.123152 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL3351667 | 37 | T790M-like-3S:14; WT:23 | biochemical:37 | 0.000000 | 0.824376 | -0.609030 | 0.981115 | 0.049452 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL6127025 | 33 | T790M-like-3R:18; WT:15 | biochemical:18; cellular:15 | 0.000000 | 0.752158 | -0.744516 | 0.852975 | 0.038346 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL2346524 | 37 | Classical-Like:19; WT:18 | cellular:37 | 0.000000 | 0.692110 | 0.440011 | 0.733465 | 0.036970 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL3351739 | 18 | WT:18 | biochemical:18 | 0.000000 | 1.072543 | -1.068385 | 1.474524 | 0.036157 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL3870325 | 12 | WT:12 | biochemical:12 | 0.000000 | 1.443922 | -1.443922 | 2.205900 | 0.036060 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL4665812 | 8 | Classical-Like:4; T790M-like-3S:4 | cellular:8 | 0.000000 | 1.496221 | -1.258890 | 3.301141 | 0.035976 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL4831496 | 29 | T790M-like-3S:15; WT:14 | biochemical:29 | 0.034483 | 0.757211 | -0.315185 | 0.907929 | 0.035869 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL3817746 | 29 | Classical-Like:10; T790M-like-3S:9; WT:10 | biochemical:19; cellular:10 | 0.000000 | 0.828826 | -0.255854 | 0.899075 | 0.035519 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | CHEMBL6103626 | 18 | T790M-like-3S:12; WT:6 | biochemical:18 | 0.000000 | 1.004855 | 0.958991 | 1.355761 | 0.033245 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL5543120 | 32 | WT:32 | biochemical:32 | 0.000000 | 1.592182 | -1.592182 | 2.929829 | 0.123162 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL3351667 | 37 | T790M-like-3S:14; WT:23 | biochemical:37 | 0.000000 | 0.873364 | -0.670914 | 1.078810 | 0.052436 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL3351739 | 18 | WT:18 | biochemical:18 | 0.000000 | 1.341384 | -1.341384 | 2.138783 | 0.050574 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL6127025 | 33 | T790M-like-3R:18; WT:15 | biochemical:18; cellular:15 | 0.000000 | 0.899435 | -0.894497 | 1.162531 | 0.050397 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL3870325 | 12 | WT:12 | biochemical:12 | 0.000000 | 1.547176 | -1.547176 | 2.695737 | 0.042496 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL3817746 | 29 | Classical-Like:10; T790M-like-3S:9; WT:10 | biochemical:19; cellular:10 | 0.000000 | 0.896077 | -0.336452 | 1.086466 | 0.041390 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL4665812 | 8 | Classical-Like:4; T790M-like-3S:4 | cellular:8 | 0.000000 | 1.513131 | -1.299413 | 3.517509 | 0.036967 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL4831496 | 29 | T790M-like-3S:15; WT:14 | biochemical:29 | 0.034483 | 0.693100 | -0.400583 | 0.889463 | 0.033885 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL5143652 | 27 | T790M-like-3S:27 | cellular:27 | 0.000000 | 0.798795 | -0.794313 | 0.846667 | 0.030030 | DESCRIPTIVE ONLY |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | CHEMBL6109044 | 15 | T790M-like-3R:11; T790M-like-3S:2; WT:2 | biochemical:13; cellular:2 | 0.333333 | 0.889433 | -0.557477 | 1.385552 | 0.027302 | DESCRIPTIVE ONLY |

ASSOCIATION: Agreement between U10 and M06 in which papers have high per-paper MAE is positive but not perfect; the Spearman rank correlation of per-paper MAE is 0.708805 across 69 papers. This is DESCRIPTIVE ONLY and may be confounded by paper size, class mix, assay-format mix, label spread, and compound overlap.

| source file | denominator | comparison | spearman_rank_correlation | metric definition |
| --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 vs M06 per-paper MAE | 0.708805 | Pearson correlation of average ranks of per-paper MAE across papers; exploratory/descriptive |

OBSERVATION: Subtracting each paper's mean signed error removes the following share of squared error. This is a descriptive upper bound for paper-level offset effects, especially for the 17/69 papers with 1 to 2 rows.

| source file | denominator | model | original_mse | paper_mean_bias_adjusted_mse | mse_removed | share_sse_removed_by_paper_offsets | papers_with_1_to_2_rows | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | 1.200890 | 0.510643 | 0.690247 | 0.574780 | 17 | subtract paper mean signed error from predictions, then recompute row-weighted MSE |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | 1.000091 | 0.447640 | 0.552451 | 0.552400 | 17 | subtract paper mean signed error from predictions, then recompute row-weighted MSE |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | 1.037093 | 0.448644 | 0.588450 | 0.567403 | 17 | subtract paper mean signed error from predictions, then recompute row-weighted MSE |

OBSERVATION: For U10/M06/blend, paper-macro MAE and MSE are higher than pooled row-weighted MAE and MSE on the 734-row, 69-paper final test set. OBSERVATION: For squared-error concentration, 10 to 12 papers account for 50% of total squared error and 25 to 26 papers account for 80%, depending on model. OBSERVATION: The largest squared-error-share papers overlap across U10, M06, and blend, and the U10-vs-M06 per-paper MAE rank correlation is 0.708805; this is descriptive and not a causal statement.

### Stage B: chemistry familiarity

OBSERVATION: Stage B uses final-test predictions from `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv` with 734 rows and 69 papers. The actual fitting population for the chemistry-familiarity flag is `h3_selectivity/outputs/models/h1_embeddings/h1_train_final.csv`, exactly 6,670 train rows with 3,576 unique `ik14` values. A final-test row is counted as seen when its `ik14` appears in those 6,670 train rows; this reproduces 68 seen rows and 666 unseen rows, with no mismatch against saved `seen_in_h1_train_ik14`.

OBSERVATION: Seen/unseen row-weighted MAE and signed bias are shown below. Metric definitions: MAE is mean absolute error vs `pIC50`; signed bias is mean `(pred - true)`; rows are grouped by `ik14` membership in the 6,670-row fitting train CSV.

| source file | fitting-population source | denominator | model | familiarity | n_rows | n_papers | mae | bias_pred_minus_true | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | `h1_train_final.csv`, 6,670 train rows | 734 rows / 69 papers | U10 | seen | 68 | 16 | 0.426948 | -0.077185 | row-weighted MAE and signed bias vs `pIC50` |
| `h1_test_predictions.csv` | `h1_train_final.csv`, 6,670 train rows | 734 rows / 69 papers | U10 | unseen | 666 | 62 | 0.896623 | -0.262550 | row-weighted MAE and signed bias vs `pIC50` |
| `h1_test_predictions.csv` | `h1_train_final.csv`, 6,670 train rows | 734 rows / 69 papers | M06 | seen | 68 | 16 | 0.418451 | -0.031367 | row-weighted MAE and signed bias vs `pIC50` |
| `h1_test_predictions.csv` | `h1_train_final.csv`, 6,670 train rows | 734 rows / 69 papers | M06 | unseen | 666 | 62 | 0.840247 | -0.097004 | row-weighted MAE and signed bias vs `pIC50` |
| `h1_test_predictions.csv` | `h1_train_final.csv`, 6,670 train rows | 734 rows / 69 papers | blend | seen | 68 | 16 | 0.412114 | -0.054276 | row-weighted MAE and signed bias vs `pIC50` |
| `h1_test_predictions.csv` | `h1_train_final.csv`, 6,670 train rows | 734 rows / 69 papers | blend | unseen | 666 | 62 | 0.844992 | -0.179777 | row-weighted MAE and signed bias vs `pIC50` |

OBSERVATION: Seen/unseen crossed with class is shown below. Cells with `n_rows < 10` or `n_papers < 3` are marked DESCRIPTIVE ONLY; there are 0 final-test PACC rows in this source file.

| source file | denominator | model | class | familiarity | n_rows | n_papers | mae | bias_pred_minus_true | note | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | Classical-Like | unseen | 111 | 23 | 0.894477 | -0.181745 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | T790M-like-3R | seen | 10 | 5 | 0.325423 | 0.210874 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | T790M-like-3R | unseen | 119 | 17 | 0.750933 | 0.042866 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | T790M-like-3S | seen | 50 | 9 | 0.253149 | 0.034825 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | T790M-like-3S | unseen | 182 | 29 | 0.839806 | -0.017752 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | WT | seen | 8 | 3 | 1.640100 | -1.137323 | DESCRIPTIVE ONLY | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | WT | unseen | 254 | 33 | 1.006529 | -0.616358 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | Classical-Like | unseen | 111 | 23 | 0.842940 | -0.064859 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | T790M-like-3R | seen | 10 | 5 | 0.338809 | 0.123786 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | T790M-like-3R | unseen | 119 | 17 | 0.665624 | 0.139713 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | T790M-like-3S | seen | 50 | 9 | 0.277870 | 0.083454 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | T790M-like-3S | unseen | 182 | 29 | 0.794278 | 0.066392 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | WT | seen | 8 | 3 | 1.396632 | -0.942940 | DESCRIPTIVE ONLY | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | WT | unseen | 254 | 33 | 0.953819 | -0.339032 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | Classical-Like | unseen | 111 | 23 | 0.829009 | -0.123302 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | T790M-like-3R | seen | 10 | 5 | 0.321849 | 0.167330 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | T790M-like-3R | unseen | 119 | 17 | 0.694329 | 0.091289 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | T790M-like-3S | seen | 50 | 9 | 0.254023 | 0.059140 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | T790M-like-3S | unseen | 182 | 29 | 0.799934 | 0.024320 |  | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | WT | seen | 8 | 3 | 1.513012 | -1.040132 | DESCRIPTIVE ONLY | row-weighted MAE and signed bias within class x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | WT | unseen | 254 | 33 | 0.954848 | -0.477695 |  | row-weighted MAE and signed bias within class x familiarity |

OBSERVATION: Seen/unseen crossed with assay format is shown below. Cells with `n_rows < 10` or `n_papers < 3` are marked DESCRIPTIVE ONLY.

| source file | denominator | model | assay_format | familiarity | n_rows | n_papers | mae | bias_pred_minus_true | note | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | biochemical | seen | 26 | 7 | 0.543716 | -0.392999 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | biochemical | unseen | 419 | 41 | 0.916792 | -0.254459 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | cellular | seen | 4 | 4 | 0.982445 | 0.961030 | DESCRIPTIVE ONLY | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | cellular | unseen | 165 | 17 | 0.894969 | -0.441932 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | unknown_or_mixed | seen | 38 | 5 | 0.288581 | 0.029612 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | unknown_or_mixed | unseen | 82 | 11 | 0.796896 | 0.057056 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | biochemical | seen | 26 | 7 | 0.530989 | -0.271072 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | biochemical | unseen | 419 | 41 | 0.851012 | -0.105003 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | cellular | seen | 4 | 4 | 0.806510 | 0.806510 | DESCRIPTIVE ONLY | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | cellular | unseen | 165 | 17 | 0.832239 | -0.104578 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | unknown_or_mixed | seen | 38 | 5 | 0.300602 | 0.044445 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | unknown_or_mixed | unseen | 82 | 11 | 0.801352 | -0.040886 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | biochemical | seen | 26 | 7 | 0.524469 | -0.332036 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | biochemical | unseen | 419 | 41 | 0.861691 | -0.179731 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | cellular | seen | 4 | 4 | 0.883770 | 0.883770 | DESCRIPTIVE ONLY | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | cellular | unseen | 165 | 17 | 0.828770 | -0.273255 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | unknown_or_mixed | seen | 38 | 5 | 0.285591 | 0.037028 |  | row-weighted MAE and signed bias within assay format x familiarity |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | unknown_or_mixed | unseen | 82 | 11 | 0.792306 | 0.008085 |  | row-weighted MAE and signed bias within assay format x familiarity |

OBSERVATION: Full class x assay-format x seen/unseen cross-tabs are saved in Git-ignored `h3_selectivity/outputs/models_run1/h1_failure_analysis_post_test/stage_b_seen_unseen_by_class_assay_h1_test.csv`; that table uses the same row-weighted MAE and signed-bias definitions and marks cells with `n_rows < 10` or `n_papers < 3` as DESCRIPTIVE ONLY.

OBSERVATION: To check paper-composition contribution, seen vs unseen rows were recomputed only within papers containing both seen and unseen final-test rows. There are 9 such papers, covering 104 rows: 20 seen rows and 84 unseen rows.

| source file | denominator | model | familiarity | n_rows | n_papers | mae | bias_pred_minus_true | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | U10 | seen | 20 | 9 | 0.735735 | -0.467587 | row-weighted MAE and signed bias restricted to papers with both seen and unseen rows |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | U10 | unseen | 84 | 9 | 0.896029 | -0.487366 | row-weighted MAE and signed bias restricted to papers with both seen and unseen rows |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | M06 | seen | 20 | 9 | 0.678453 | -0.397731 | row-weighted MAE and signed bias restricted to papers with both seen and unseen rows |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | M06 | unseen | 84 | 9 | 0.873265 | -0.393550 | row-weighted MAE and signed bias restricted to papers with both seen and unseen rows |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | blend | seen | 20 | 9 | 0.693418 | -0.432659 | row-weighted MAE and signed bias restricted to papers with both seen and unseen rows |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | blend | unseen | 84 | 9 | 0.860031 | -0.440458 | row-weighted MAE and signed bias restricted to papers with both seen and unseen rows |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | U10 | seen_paper_macro | 20 | 9 | 0.491349 | not applicable | unweighted mean of per-paper MAE restricted to mixed papers |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | U10 | unseen_paper_macro | 84 | 9 | 1.022392 | not applicable | unweighted mean of per-paper MAE restricted to mixed papers |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | M06 | seen_paper_macro | 20 | 9 | 0.468412 | not applicable | unweighted mean of per-paper MAE restricted to mixed papers |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | M06 | unseen_paper_macro | 84 | 9 | 1.012007 | not applicable | unweighted mean of per-paper MAE restricted to mixed papers |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | blend | seen_paper_macro | 20 | 9 | 0.468474 | not applicable | unweighted mean of per-paper MAE restricted to mixed papers |
| `h1_test_predictions.csv` | 104 rows / 9 mixed papers | blend | unseen_paper_macro | 84 | 9 | 1.000202 | not applicable | unweighted mean of per-paper MAE restricted to mixed papers |

OBSERVATION: Nearest-training Tanimoto was not computed in Stage B. Saved fingerprint artifacts inspected for an RDKit-free path were `Data/integration/egfr_candidates_20261109/fingerprints/appended_fingerprints.npz` with shape `(0, 2048)` plus manifests covering 1/4,091 train-or-test compound IDs, and `Data/integration/egfr_compound_resolution_20261109_v2/fingerprints/resolved_compound_fingerprints.npz` with shape `(3, 2048)` plus manifest covering 2/4,091 train-or-test compound IDs and 0/4,008 train-or-test `ik14` values. Therefore, a complete saved Morgan-fingerprint, RDKit-free path for the H1 final train/test nearest-neighbor Tanimoto calculation was not found.

OBSERVATION: Smallest proposed Tanimoto calculation, if approved, is to use existing saved SMILES and existing project Morgan settings/code to compute fingerprints for unique `ik14` values in `h1_train_final.csv` and `h1_test_predictions.csv`, compute each test compound's maximum Tanimoto to the 3,576 unique train `ik14` fingerprints, bin rows as `<0.5`, `0.5-0.7`, `0.7-0.9`, and `>=0.9`, then report n rows, n papers, MAE, and signed bias for U10, M06, and blend. HYPOTHESIS: If this calculation is approved, Tanimoto bins could help describe whether chemistry-neighborhood similarity is associated with error, but it would remain exploratory and descriptive rather than causal.

OBSERVATION: Stage B follow-up: unseen-row error concentration was recomputed for the Stage A top-10 papers by total squared-error share for the same model, then compared with unseen rows in the remaining papers. This is DESCRIPTIVE ONLY and is not a re-score, selection, or model comparison; source is `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv`, denominator 666 unseen rows across 62 papers.

| source file | denominator | model | paper_group | n_rows | n_papers | unseen_mae | share_total_unseen_sq_error | note | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 666 unseen rows / 62 papers | U10 | Stage A same-model top-10 papers | 227 | 10 | 1.189358 | 0.540337 | DESCRIPTIVE ONLY | unseen rows only; top-10 papers by same-model Stage A total squared-error share |
| `h1_test_predictions.csv` | 666 unseen rows / 62 papers | U10 | remaining papers | 439 | 52 | 0.745255 | 0.459663 | DESCRIPTIVE ONLY | unseen rows only; excluding same-model Stage A top-10 papers |
| `h1_test_predictions.csv` | 666 unseen rows / 62 papers | M06 | Stage A same-model top-10 papers | 237 | 10 | 0.983691 | 0.478867 | DESCRIPTIVE ONLY | unseen rows only; top-10 papers by same-model Stage A total squared-error share |
| `h1_test_predictions.csv` | 666 unseen rows / 62 papers | M06 | remaining papers | 429 | 52 | 0.761001 | 0.521133 | DESCRIPTIVE ONLY | unseen rows only; excluding same-model Stage A top-10 papers |
| `h1_test_predictions.csv` | 666 unseen rows / 62 papers | blend | Stage A same-model top-10 papers | 227 | 10 | 1.076673 | 0.517303 | DESCRIPTIVE ONLY | unseen rows only; top-10 papers by same-model Stage A total squared-error share |
| `h1_test_predictions.csv` | 666 unseen rows / 62 papers | blend | remaining papers | 439 | 52 | 0.725193 | 0.482697 | DESCRIPTIVE ONLY | unseen rows only; excluding same-model Stage A top-10 papers |

OBSERVATION: For the 71 exact-key duplicate rows from `h1_test_predictions.csv`, the descriptive true-value noise floor is the MAE of each true `pIC50` against the mean true `pIC50` within its own `(document_key, ik14, genotype_label, assay_format)` group. The blend MAE is reported on exactly the same 71 rows; this is DESCRIPTIVE ONLY and no rows were dropped or changed.

| source file | denominator | n_keys | n_papers | true_vs_group_mean_mae | blend_mae_same_rows | note | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 71 exact-key duplicate rows | 34 | 7 | 0.218603 | 0.771773 | DESCRIPTIVE ONLY | exact-key duplicate rows only; group mean is mean true `pIC50` within `(document_key, ik14, genotype_label, assay_format)` |

OBSERVATION: The 68 seen rows in `h1_test_predictions.csv` come from the following 16 papers.

| source file | denominator | document_key | n_seen_rows | n_total_rows_in_paper | metric definition |
| --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `10.7270/Q2FX7CF0` | 18 | 18 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `10.7270/Q2NK3HD3` | 14 | 14 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL5725704` | 8 | 8 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL5030539` | 6 | 7 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL6109044` | 5 | 15 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL5726142` | 4 | 4 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL4011631` | 3 | 12 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `10.7270/Q2X92FHZ` | 2 | 2 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `10.7270/Q2P849Q7` | 1 | 1 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL4024706` | 1 | 6 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL4321840` | 1 | 18 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL4715846` | 1 | 4 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL4831496` | 1 | 29 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL5120754` | 1 | 2 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL5236603` | 1 | 1 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |
| `h1_test_predictions.csv` | 68 seen rows / 16 papers | `CHEMBL5620342` | 1 | 11 | row count by paper where test `ik14` appears in the 6,670-row fitting train CSV |

OBSERVATION: RDKit is importable in `.venv/bin/python`; version `2026.09.1`. Nearest-training Tanimoto was computed from saved SMILES using the project's existing Morgan settings (`MORGAN_RADIUS=2`, `MORGAN_BITS=2048`) and the 3,576 unique train `ik14` values from `h3_selectivity/outputs/models/h1_embeddings/h1_train_final.csv`; no fingerprint artifacts were saved to tracked paths.

OBSERVATION: Tanimoto-bin row-weighted MAE, signed bias, and paper-mean-centered MAE are shown below for `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv` (734 rows, 69 papers). Paper-mean-centered error is each row's `(pred - true)` minus that paper's mean signed error for the same model; no bins had `n_rows < 10` or `<3` papers.

| source file | denominator | model | tanimoto_bin | n_rows | n_papers | mae | bias_pred_minus_true | paper_mean_centered_mae | note | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | <0.5 | 149 | 32 | 1.111853 | -0.246290 | 0.537363 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | 0.5-0.7 | 357 | 42 | 0.845774 | -0.355575 | 0.587463 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | 0.7-0.9 | 160 | 33 | 0.809649 | -0.070130 | 0.626287 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | >=0.9 | 68 | 16 | 0.426948 | -0.077185 | 0.294867 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | <0.5 | 149 | 32 | 1.045521 | -0.199812 | 0.507380 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | 0.5-0.7 | 357 | 42 | 0.794566 | -0.096612 | 0.553299 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | 0.7-0.9 | 160 | 33 | 0.751010 | -0.002136 | 0.569825 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | >=0.9 | 68 | 16 | 0.418451 | -0.031367 | 0.295565 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | <0.5 | 149 | 32 | 1.048733 | -0.223051 | 0.508911 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | 0.5-0.7 | 357 | 42 | 0.796258 | -0.226094 | 0.552000 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | 0.7-0.9 | 160 | 33 | 0.763995 | -0.036133 | 0.577518 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | >=0.9 | 68 | 16 | 0.412114 | -0.054276 | 0.281396 |  | max Tanimoto to 3,576 unique train `ik14` fingerprints |

ASSOCIATION: Spearman correlations between maximum train Tanimoto and absolute error are shown below; these are descriptive and may be confounded by paper, class, assay-format, and seen-compound composition. The within-paper summary is the median Spearman correlation over papers with at least 10 rows and defined correlation.

| source file | denominator | model | scope | n_rows | n_papers | spearman_maxsim_abs_error | papers_used_for_median | metric definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_test_predictions.csv` | 734 rows / 69 papers | U10 | overall | 734 | 69 | -0.228677 | not applicable | Spearman correlation between max train Tanimoto and absolute error |
| `h1_test_predictions.csv` | papers with >=10 rows | U10 | within-paper median | not applicable | 27 | -0.038382 | 27 | median within-paper Spearman among papers with defined correlation |
| `h1_test_predictions.csv` | 734 rows / 69 papers | M06 | overall | 734 | 69 | -0.231437 | not applicable | Spearman correlation between max train Tanimoto and absolute error |
| `h1_test_predictions.csv` | papers with >=10 rows | M06 | within-paper median | not applicable | 27 | -0.170214 | 27 | median within-paper Spearman among papers with defined correlation |
| `h1_test_predictions.csv` | 734 rows / 69 papers | blend | overall | 734 | 69 | -0.219312 | not applicable | Spearman correlation between max train Tanimoto and absolute error |
| `h1_test_predictions.csv` | papers with >=10 rows | blend | within-paper median | not applicable | 27 | -0.106552 | 27 | median within-paper Spearman among papers with defined correlation |

### Stage C: biological and assay strata

OBSERVATION: Stage C uses `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv` with 734 final-test rows and 69 papers. Metric definitions are row-weighted MAE vs `pIC50` and signed bias as mean `(pred - true)`. PACC has no rows in this final-test source, and no causal interpretation of class differences is made here.

OBSERVATION: Table C1 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers; grouped by class.

| model | class | n_rows | n_papers | mae | bias_pred_minus_true | note |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | Classical-Like | 111 | 23 | 0.894477 | -0.181745 |  |
| U10 | T790M-like-3S | 232 | 35 | 0.713371 | -0.006421 |  |
| U10 | T790M-like-3R | 129 | 17 | 0.717948 | 0.055890 |  |
| U10 | PACC | 0 | 0 | not applicable | not applicable | NO TEST ROWS |
| U10 | WT | 262 | 34 | 1.025875 | -0.632265 |  |
| M06 | Classical-Like | 111 | 23 | 0.842940 | -0.064859 |  |
| M06 | T790M-like-3S | 232 | 35 | 0.682983 | 0.070069 |  |
| M06 | T790M-like-3R | 129 | 17 | 0.640289 | 0.138478 |  |
| M06 | PACC | 0 | 0 | not applicable | not applicable | NO TEST ROWS |
| M06 | WT | 262 | 34 | 0.967340 | -0.357472 |  |
| blend | Classical-Like | 111 | 23 | 0.829009 | -0.123302 |  |
| blend | T790M-like-3S | 232 | 35 | 0.682280 | 0.031824 |  |
| blend | T790M-like-3R | 129 | 17 | 0.665455 | 0.097184 |  |
| blend | PACC | 0 | 0 | not applicable | not applicable | NO TEST ROWS |
| blend | WT | 262 | 34 | 0.971891 | -0.494869 |  |

OBSERVATION: Table C2 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers; grouped by assay format.

| model | assay_format | n_rows | n_papers | mae | bias_pred_minus_true | note |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | biochemical | 445 | 43 | 0.894994 | -0.262553 |  |
| U10 | cellular | 169 | 19 | 0.897040 | -0.408726 |  |
| U10 | unknown_or_mixed | 120 | 15 | 0.635930 | 0.048366 |  |
| M06 | biochemical | 445 | 43 | 0.832314 | -0.114706 |  |
| M06 | cellular | 169 | 19 | 0.831630 | -0.083014 |  |
| M06 | unknown_or_mixed | 120 | 15 | 0.642781 | -0.013865 |  |
| blend | biochemical | 445 | 43 | 0.841988 | -0.188630 |  |
| blend | cellular | 169 | 19 | 0.830072 | -0.245870 |  |
| blend | unknown_or_mixed | 120 | 15 | 0.631846 | 0.017251 |  |

OBSERVATION: Table C3 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers; grouped by class x assay format. Cells with `n_rows < 10` or `n_papers < 3` are marked DESCRIPTIVE ONLY.

| model | class | assay_format | n_rows | n_papers | mae | bias_pred_minus_true | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | Classical-Like | biochemical | 58 | 13 | 0.751810 | 0.223852 |  |
| U10 | Classical-Like | cellular | 43 | 7 | 1.100970 | -0.810789 |  |
| U10 | Classical-Like | unknown_or_mixed | 10 | 3 | 0.834023 | 0.170685 |  |
| U10 | T790M-like-3R | biochemical | 65 | 10 | 0.747722 | -0.010001 |  |
| U10 | T790M-like-3R | cellular | 28 | 6 | 0.764489 | 0.015483 |  |
| U10 | T790M-like-3R | unknown_or_mixed | 36 | 4 | 0.627989 | 0.206288 |  |
| U10 | T790M-like-3S | biochemical | 125 | 23 | 0.743053 | 0.271175 |  |
| U10 | T790M-like-3S | cellular | 40 | 4 | 0.858182 | -0.628876 |  |
| U10 | T790M-like-3S | unknown_or_mixed | 67 | 8 | 0.571540 | -0.152708 |  |
| U10 | WT | biochemical | 197 | 23 | 1.082151 | -0.827749 |  |
| U10 | WT | cellular | 58 | 8 | 0.836638 | -0.163606 |  |
| U10 | WT | unknown_or_mixed | 7 | 3 | 1.010072 | 0.986016 | DESCRIPTIVE ONLY |
| M06 | Classical-Like | biochemical | 58 | 13 | 0.787222 | 0.279771 |  |
| M06 | Classical-Like | cellular | 43 | 7 | 0.978788 | -0.462179 |  |
| M06 | Classical-Like | unknown_or_mixed | 10 | 3 | 0.581963 | -0.355241 |  |
| M06 | T790M-like-3R | biochemical | 65 | 10 | 0.618626 | 0.103558 |  |
| M06 | T790M-like-3R | cellular | 28 | 6 | 0.652846 | -0.078070 |  |
| M06 | T790M-like-3R | unknown_or_mixed | 36 | 4 | 0.669638 | 0.369955 |  |
| M06 | T790M-like-3S | biochemical | 125 | 23 | 0.723437 | 0.322461 |  |
| M06 | T790M-like-3S | cellular | 40 | 4 | 0.643755 | -0.192173 |  |
| M06 | T790M-like-3S | unknown_or_mixed | 67 | 8 | 0.630931 | -0.244247 |  |
| M06 | WT | biochemical | 197 | 23 | 0.985181 | -0.580253 |  |
| M06 | WT | cellular | 58 | 8 | 0.938408 | 0.270987 |  |
| M06 | WT | unknown_or_mixed | 7 | 3 | 0.704978 | 0.704978 | DESCRIPTIVE ONLY |
| blend | Classical-Like | biochemical | 58 | 13 | 0.723192 | 0.251811 |  |
| blend | Classical-Like | cellular | 43 | 7 | 1.005707 | -0.636484 |  |
| blend | Classical-Like | unknown_or_mixed | 10 | 3 | 0.682947 | -0.092278 |  |
| blend | T790M-like-3R | biochemical | 65 | 10 | 0.674663 | 0.046778 |  |
| blend | T790M-like-3R | cellular | 28 | 6 | 0.673124 | -0.031293 |  |
| blend | T790M-like-3R | unknown_or_mixed | 36 | 4 | 0.642863 | 0.288121 |  |
| blend | T790M-like-3S | biochemical | 125 | 23 | 0.713073 | 0.296818 |  |
| blend | T790M-like-3S | cellular | 40 | 4 | 0.730612 | -0.410525 |  |
| blend | T790M-like-3S | unknown_or_mixed | 67 | 8 | 0.595978 | -0.198478 |  |
| blend | WT | biochemical | 197 | 23 | 1.013971 | -0.704001 |  |
| blend | WT | cellular | 58 | 8 | 0.844222 | 0.053690 |  |
| blend | WT | unknown_or_mixed | 7 | 3 | 0.845497 | 0.845497 | DESCRIPTIVE ONLY |

OBSERVATION: Table C4 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers; genotypes with `n_rows >= 10` are listed individually, and the rest are pooled as `other`. Cells with `<3` papers are marked DESCRIPTIVE ONLY.

| model | genotype_group | n_rows | n_papers | unique_genotypes | mae | bias_pred_minus_true | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | WT | 262 | 34 | 1 | 1.025875 | -0.632265 |  |
| U10 | L858R+T790M | 171 | 26 | 1 | 0.715921 | -0.117771 |  |
| U10 | L858R | 104 | 21 | 1 | 0.877438 | -0.203579 |  |
| U10 | C797S+L858R+T790M | 93 | 17 | 1 | 0.712617 | 0.219036 |  |
| U10 | T790M | 51 | 9 | 1 | 0.672883 | 0.452981 |  |
| U10 | C797S+T790M | 21 | 2 | 1 | 0.646647 | -0.277283 | DESCRIPTIVE ONLY |
| U10 | C797S+Ex19del+T790M | 15 | 3 | 1 | 0.850820 | -0.489175 |  |
| U10 | other | 17 | 6 | 4 | 0.987998 | -0.203192 |  |
| M06 | WT | 262 | 34 | 1 | 0.967340 | -0.357472 |  |
| M06 | L858R+T790M | 171 | 26 | 1 | 0.694402 | 0.006247 |  |
| M06 | L858R | 104 | 21 | 1 | 0.816462 | -0.098145 |  |
| M06 | C797S+L858R+T790M | 93 | 17 | 1 | 0.696332 | 0.303349 |  |
| M06 | T790M | 51 | 9 | 1 | 0.619264 | 0.382431 |  |
| M06 | C797S+T790M | 21 | 2 | 1 | 0.365225 | -0.205555 | DESCRIPTIVE ONLY |
| M06 | C797S+Ex19del+T790M | 15 | 3 | 1 | 0.677917 | -0.402074 |  |
| M06 | other | 17 | 6 | 4 | 0.987129 | -0.076969 |  |
| blend | WT | 262 | 34 | 1 | 0.971891 | -0.494869 |  |
| blend | L858R+T790M | 171 | 26 | 1 | 0.684479 | -0.055762 |  |
| blend | L858R | 104 | 21 | 1 | 0.804579 | -0.150862 |  |
| blend | C797S+L858R+T790M | 93 | 17 | 1 | 0.692137 | 0.261192 |  |
| blend | T790M | 51 | 9 | 1 | 0.643107 | 0.417706 |  |
| blend | C797S+T790M | 21 | 2 | 1 | 0.493196 | -0.241419 | DESCRIPTIVE ONLY |
| blend | C797S+Ex19del+T790M | 15 | 3 | 1 | 0.741185 | -0.445625 |  |
| blend | other | 17 | 6 | 4 | 0.987564 | -0.140081 |  |

OBSERVATION: Table C5 source and denominator: `h1_test_predictions.csv`, WT subset has 262 rows / 34 papers and mutant-combined subset has 472 rows / 55 papers. Removing the 3 largest-absolute-bias papers is descriptive and is not a re-score or revised test result.

| model | row_group | n_rows | n_papers | papers_negative_bias | median_paper_bias | min_paper_bias | max_paper_bias | removed_largest_abs_bias_papers | n_rows_after_removing_3_papers | n_papers_after_removing_3_papers | mae_after_removing_3_papers | bias_after_removing_3_papers | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | WT | 262 | 34 | 17 | 0.000207 | -1.793037 | 2.185548 | CHEMBL4184298; CHEMBL5030539; CHEMBL5236603 | 253 | 31 | 0.996171 | -0.621735 | DESCRIPTIVE ONLY |
| U10 | mutant_combined | 472 | 55 | 25 | 0.024507 | -3.656886 | 3.193959 | CHEMBL4382217; CHEMBL5625196; CHEMBL4765304 | 466 | 52 | 0.726439 | -0.055844 | DESCRIPTIVE ONLY |
| M06 | WT | 262 | 34 | 16 | 0.180531 | -1.529686 | 1.743392 | CHEMBL5030539; CHEMBL4321840; CHEMBL5543120 | 222 | 31 | 0.865190 | -0.161834 | DESCRIPTIVE ONLY |
| M06 | mutant_combined | 472 | 55 | 24 | 0.060288 | -2.672465 | 2.901551 | CHEMBL6177958; CHEMBL5625196; CHEMBL4765304 | 466 | 52 | 0.682210 | 0.056259 | DESCRIPTIVE ONLY |
| blend | WT | 262 | 34 | 17 | -0.008964 | -1.648229 | 1.768866 | CHEMBL4184298; CHEMBL5030539; CHEMBL5236603 | 253 | 31 | 0.947033 | -0.480699 | DESCRIPTIVE ONLY |
| blend | mutant_combined | 472 | 55 | 27 | 0.016858 | -3.156529 | 3.047755 | CHEMBL6177958; CHEMBL5625196; CHEMBL4765304 | 466 | 52 | 0.683884 | 0.011609 | DESCRIPTIVE ONLY |

OBSERVATION: Table C6 source and denominator: `h1_test_predictions.csv`, WT subset has 262 rows / 34 papers and mutant-combined subset has 472 rows / 55 papers. Metric is share of squared error removed by subtracting each paper's mean signed error within the WT or mutant subset.

| model | row_group | n_rows | n_papers | original_mse | paper_mean_bias_adjusted_mse | share_sse_removed_by_paper_offsets |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | WT | 262 | 34 | 1.598935 | 0.343422 | 0.785218 |
| U10 | mutant_combined | 472 | 55 | 0.979941 | 0.496356 | 0.493484 |
| M06 | WT | 262 | 34 | 1.290515 | 0.276904 | 0.785431 |
| M06 | mutant_combined | 472 | 55 | 0.838881 | 0.444720 | 0.469865 |
| blend | WT | 262 | 34 | 1.370204 | 0.278264 | 0.796918 |
| blend | mutant_combined | 472 | 55 | 0.852189 | 0.443782 | 0.479244 |

OBSERVATION: Table C7 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. For each model, Stage A top-10 squared-error papers are model-specific; table shows how much of each class is represented inside those top-10 papers, so class-level differences are not read without paper composition. Cells with `top10_rows < 10` or `<3` top-10 papers are marked DESCRIPTIVE ONLY.

| model | class | class_rows | class_papers | top10_rows | top10_papers_with_class | fraction_class_rows_in_top10_papers | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | Classical-Like | 111 | 23 | 15 | 3 | 0.135135 |  |
| U10 | T790M-like-3S | 232 | 35 | 71 | 6 | 0.306034 |  |
| U10 | T790M-like-3R | 129 | 17 | 18 | 1 | 0.139535 | DESCRIPTIVE ONLY |
| U10 | PACC | 0 | 0 | 0 | 0 | not applicable | NO TEST ROWS |
| U10 | WT | 262 | 34 | 124 | 7 | 0.473282 |  |
| M06 | Classical-Like | 111 | 23 | 34 | 4 | 0.306306 |  |
| M06 | T790M-like-3S | 232 | 35 | 44 | 5 | 0.189655 |  |
| M06 | T790M-like-3R | 129 | 17 | 18 | 1 | 0.139535 | DESCRIPTIVE ONLY |
| M06 | PACC | 0 | 0 | 0 | 0 | not applicable | NO TEST ROWS |
| M06 | WT | 262 | 34 | 142 | 8 | 0.541985 |  |
| blend | Classical-Like | 111 | 23 | 15 | 3 | 0.135135 |  |
| blend | T790M-like-3S | 232 | 35 | 71 | 6 | 0.306034 |  |
| blend | T790M-like-3R | 129 | 17 | 18 | 1 | 0.139535 | DESCRIPTIVE ONLY |
| blend | PACC | 0 | 0 | 0 | 0 | not applicable | NO TEST ROWS |
| blend | WT | 262 | 34 | 124 | 7 | 0.473282 |  |

OBSERVATION: Table C8 source and denominator: `h1_test_predictions.csv`, 4 rows / 1 paper with `genotype_label=Ex19del+L858R+T790M`. The class gate used is `T790M-like-3S`; the final-test unknown-genotype fallback uses a zero genotype vector, so these rows should be read with that caveat.

| document_key | resolved_compound_id | ik14 | genotype_label | class_gate_used | assay_format | pIC50 | U10 | M06 | blend_U10_M06_w0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CHEMBL5726142 | CHEMBL:CHEMBL5846040 | FQCLNUWLGGCBFN | Ex19del+L858R+T790M | T790M-like-3S | biochemical | 6.522879 | 6.629072 | 6.577381 | 6.603227 |
| CHEMBL5726142 | CHEMBL:CHEMBL5850442 | FEFINBMHJQGFOG | Ex19del+L858R+T790M | T790M-like-3S | biochemical | 6.522879 | 6.838464 | 6.578711 | 6.708588 |
| CHEMBL5726142 | CHEMBL:CHEMBL5947149 | AFQLFRQVPNTTHV | Ex19del+L858R+T790M | T790M-like-3S | biochemical | 6.522879 | 6.806736 | 6.625652 | 6.716194 |
| CHEMBL5726142 | CHEMBL:CHEMBL5968985 | XIKPVMSKIDGJAK | Ex19del+L858R+T790M | T790M-like-3S | biochemical | 6.522879 | 6.629267 | 6.782861 | 6.706064 |

### Stage D: potency range and calibration

OBSERVATION: Stage D uses current final-test predictions from `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv` with 734 rows and 69 papers. These are descriptive calibration summaries only; no recalibration layer, model selection, or new inference was performed. Binning by true `pIC50` can induce regression-to-the-mean artifacts, so predicted-`pIC50` bins are also reported.

OBSERVATION: Table D1 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. SD uses sample SD (`ddof=1`); slopes/intercepts are ordinary least-squares descriptive fits for `true ~ pred` and `pred ~ true`.

| model | true_sd | pred_sd | slope_true_on_pred | intercept_true_on_pred | slope_pred_on_true | intercept_pred_on_true | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | 1.136656 | 0.631329 | 0.687856 | 2.537792 | 0.212203 | 5.733585 | DESCRIPTIVE ONLY |
| M06 | 1.136656 | 0.592480 | 0.925614 | 0.648708 | 0.251489 | 5.589878 | DESCRIPTIVE ONLY |
| blend | 1.136656 | 0.563287 | 0.944055 | 0.583337 | 0.231846 | 5.661732 | DESCRIPTIVE ONLY |

OBSERVATION: Table D2 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. Rows are binned by true `pIC50` using predeclared edges `<5`, `5-6`, `6-7`, `7-8`, `8-9`, `>=9`; cells with `n_rows < 10` or `<3` papers are marked DESCRIPTIVE ONLY.

| model | true_pIC50_bin | n_rows | n_papers | mean_true | mean_pred | bias_pred_minus_true | mae | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | <5 | 5 | 3 | 4.103160 | 6.991147 | 2.887987 | 2.887987 | DESCRIPTIVE ONLY |
| U10 | 5-6 | 39 | 14 | 5.553319 | 6.724024 | 1.170704 | 1.184575 |  |
| U10 | 6-7 | 202 | 43 | 6.541663 | 7.115324 | 0.573661 | 0.647515 |  |
| U10 | 7-8 | 196 | 47 | 7.467019 | 7.366030 | -0.100988 | 0.464319 |  |
| U10 | 8-9 | 204 | 41 | 8.431991 | 7.516786 | -0.915204 | 0.938768 |  |
| U10 | >=9 | 88 | 22 | 9.414740 | 7.714870 | -1.699871 | 1.729907 |  |
| M06 | <5 | 5 | 3 | 4.103160 | 6.358088 | 2.254928 | 2.254928 | DESCRIPTIVE ONLY |
| M06 | 5-6 | 39 | 14 | 5.553319 | 6.824282 | 1.270963 | 1.274355 |  |
| M06 | 6-7 | 202 | 43 | 6.541663 | 7.278997 | 0.737335 | 0.775410 |  |
| M06 | 7-8 | 196 | 47 | 7.467019 | 7.477939 | 0.010921 | 0.427186 |  |
| M06 | 8-9 | 204 | 41 | 8.431991 | 7.698424 | -0.733566 | 0.759295 |  |
| M06 | >=9 | 88 | 22 | 9.414740 | 7.948672 | -1.466069 | 1.498033 |  |
| blend | <5 | 5 | 3 | 4.103160 | 6.674618 | 2.571458 | 2.571458 | DESCRIPTIVE ONLY |
| blend | 5-6 | 39 | 14 | 5.553319 | 6.774153 | 1.220834 | 1.229465 |  |
| blend | 6-7 | 202 | 43 | 6.541663 | 7.197161 | 0.655498 | 0.683286 |  |
| blend | 7-8 | 196 | 47 | 7.467019 | 7.421985 | -0.045034 | 0.403795 |  |
| blend | 8-9 | 204 | 41 | 8.431991 | 7.607605 | -0.824385 | 0.839452 |  |
| blend | >=9 | 88 | 22 | 9.414740 | 7.831771 | -1.582970 | 1.608704 |  |

OBSERVATION: Table D3 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. Rows are binned by each model's predicted `pIC50` using the same predeclared edges; cells with `n_rows < 10` or `<3` papers are marked DESCRIPTIVE ONLY.

| model | pred_pIC50_bin | n_rows | n_papers | mean_true | mean_pred | bias_pred_minus_true | mae | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | <5 | 0 | 0 | not applicable | not applicable | not applicable | not applicable | NO ROWS |
| U10 | 5-6 | 8 | 5 | 7.433986 | 5.899254 | -1.534732 | 1.672174 | DESCRIPTIVE ONLY |
| U10 | 6-7 | 227 | 41 | 7.084550 | 6.672040 | -0.412510 | 0.912980 |  |
| U10 | 7-8 | 389 | 57 | 7.685830 | 7.492801 | -0.193029 | 0.845547 |  |
| U10 | 8-9 | 105 | 23 | 8.267159 | 8.250121 | -0.017038 | 0.692043 |  |
| U10 | >=9 | 5 | 4 | 9.033103 | 9.570677 | 0.537574 | 0.795503 | DESCRIPTIVE ONLY |
| M06 | <5 | 0 | 0 | not applicable | not applicable | not applicable | not applicable | NO ROWS |
| M06 | 5-6 | 6 | 4 | 5.440796 | 5.802658 | 0.361863 | 0.479444 | DESCRIPTIVE ONLY |
| M06 | 6-7 | 133 | 32 | 6.937621 | 6.700221 | -0.237400 | 0.972460 |  |
| M06 | 7-8 | 451 | 57 | 7.539664 | 7.490557 | -0.049106 | 0.805638 |  |
| M06 | 8-9 | 137 | 25 | 8.400875 | 8.272347 | -0.128528 | 0.639255 |  |
| M06 | >=9 | 7 | 3 | 9.144755 | 9.490629 | 0.345875 | 0.703460 | DESCRIPTIVE ONLY |
| blend | <5 | 0 | 0 | not applicable | not applicable | not applicable | not applicable | NO ROWS |
| blend | 5-6 | 2 | 2 | 5.627267 | 5.861132 | 0.233865 | 0.402179 | DESCRIPTIVE ONLY |
| blend | 6-7 | 170 | 36 | 6.901986 | 6.722693 | -0.179293 | 0.921483 |  |
| blend | 7-8 | 434 | 59 | 7.603430 | 7.454831 | -0.148598 | 0.800471 |  |
| blend | 8-9 | 123 | 24 | 8.463609 | 8.207930 | -0.255679 | 0.672629 |  |
| blend | >=9 | 5 | 4 | 9.033103 | 9.539124 | 0.506021 | 0.638828 | DESCRIPTIVE ONLY |

OBSERVATION: Table D4 source and denominator: `h1_test_predictions.csv`, WT subset has 262 rows / 34 papers and mutant-combined subset has 472 rows / 55 papers. Rows are binned by true `pIC50`; cells with `n_rows < 10` or `<3` papers are marked DESCRIPTIVE ONLY.

| row_group | model | true_pIC50_bin | n_rows | n_papers | mean_true | mean_pred | bias_pred_minus_true | mae | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | U10 | <5 | 0 | 0 | not applicable | not applicable | not applicable | not applicable | NO ROWS |
| WT | U10 | 5-6 | 21 | 8 | 5.502895 | 6.538112 | 1.035216 | 1.035216 |  |
| WT | U10 | 6-7 | 75 | 19 | 6.506745 | 6.806031 | 0.299286 | 0.421002 |  |
| WT | U10 | 7-8 | 54 | 21 | 7.479609 | 6.943592 | -0.536018 | 0.640185 |  |
| WT | U10 | 8-9 | 75 | 13 | 8.490033 | 7.057453 | -1.432580 | 1.432580 |  |
| WT | U10 | >=9 | 37 | 8 | 9.329554 | 7.344388 | -1.985166 | 1.985166 |  |
| WT | M06 | <5 | 0 | 0 | not applicable | not applicable | not applicable | not applicable | NO ROWS |
| WT | M06 | 5-6 | 21 | 8 | 5.502895 | 6.837948 | 1.335052 | 1.335052 |  |
| WT | M06 | 6-7 | 75 | 19 | 6.506745 | 7.074261 | 0.567516 | 0.640285 |  |
| WT | M06 | 7-8 | 54 | 21 | 7.479609 | 7.206933 | -0.272676 | 0.514466 |  |
| WT | M06 | 8-9 | 75 | 13 | 8.490033 | 7.345931 | -1.144102 | 1.145054 |  |
| WT | M06 | >=9 | 37 | 8 | 9.329554 | 7.607245 | -1.722309 | 1.722309 |  |
| WT | blend | <5 | 0 | 0 | not applicable | not applicable | not applicable | not applicable | NO ROWS |
| WT | blend | 5-6 | 21 | 8 | 5.502895 | 6.688030 | 1.185134 | 1.185134 |  |
| WT | blend | 6-7 | 75 | 19 | 6.506745 | 6.940146 | 0.433401 | 0.470136 |  |
| WT | blend | 7-8 | 54 | 21 | 7.479609 | 7.075263 | -0.404347 | 0.542105 |  |
| WT | blend | 8-9 | 75 | 13 | 8.490033 | 7.201692 | -1.288341 | 1.288341 |  |
| WT | blend | >=9 | 37 | 8 | 9.329554 | 7.475816 | -1.853738 | 1.853738 |  |
| mutant_combined | U10 | <5 | 5 | 3 | 4.103160 | 6.991147 | 2.887987 | 2.887987 | DESCRIPTIVE ONLY |
| mutant_combined | U10 | 5-6 | 18 | 9 | 5.612147 | 6.940921 | 1.328774 | 1.358827 |  |
| mutant_combined | U10 | 6-7 | 127 | 36 | 6.562284 | 7.297977 | 0.735693 | 0.781283 |  |
| mutant_combined | U10 | 7-8 | 142 | 36 | 7.462230 | 7.526676 | 0.064445 | 0.397441 |  |
| mutant_combined | U10 | 8-9 | 129 | 35 | 8.398245 | 7.783840 | -0.614405 | 0.651669 |  |
| mutant_combined | U10 | >=9 | 51 | 17 | 9.476542 | 7.983650 | -1.492892 | 1.544719 |  |
| mutant_combined | M06 | <5 | 5 | 3 | 4.103160 | 6.358088 | 2.254928 | 2.254928 | DESCRIPTIVE ONLY |
| mutant_combined | M06 | 5-6 | 18 | 9 | 5.612147 | 6.808339 | 1.196192 | 1.203542 |  |
| mutant_combined | M06 | 6-7 | 127 | 36 | 6.562284 | 7.399904 | 0.837621 | 0.855208 |  |
| mutant_combined | M06 | 7-8 | 142 | 36 | 7.462230 | 7.580998 | 0.118767 | 0.393995 |  |
| mutant_combined | M06 | 8-9 | 129 | 35 | 8.398245 | 7.903362 | -0.494883 | 0.535017 |  |
| mutant_combined | M06 | >=9 | 51 | 17 | 9.476542 | 8.196374 | -1.280169 | 1.335323 |  |
| mutant_combined | blend | <5 | 5 | 3 | 4.103160 | 6.674618 | 2.571458 | 2.571458 | DESCRIPTIVE ONLY |
| mutant_combined | blend | 5-6 | 18 | 9 | 5.612147 | 6.874630 | 1.262483 | 1.281184 |  |
| mutant_combined | blend | 6-7 | 127 | 36 | 6.562284 | 7.348941 | 0.786657 | 0.809162 |  |
| mutant_combined | blend | 7-8 | 142 | 36 | 7.462230 | 7.553837 | 0.091606 | 0.351199 |  |
| mutant_combined | blend | 8-9 | 129 | 35 | 8.398245 | 7.843601 | -0.554644 | 0.578471 |  |
| mutant_combined | blend | >=9 | 51 | 17 | 9.476542 | 8.090012 | -1.386530 | 1.430934 |  |

OBSERVATION: Table D5 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. Large-error rows are defined by absolute error thresholds; squared-error share is the fraction of total model SSE contributed by those rows.

| model | abs_error_threshold | n_rows | n_papers | fraction_rows | share_total_squared_error | note |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | >1.0 | 258 | 55 | 0.351499 | 0.855418 |  |
| U10 | >1.5 | 127 | 37 | 0.173025 | 0.621744 |  |
| M06 | >1.0 | 240 | 49 | 0.326975 | 0.804571 |  |
| M06 | >1.5 | 107 | 34 | 0.145777 | 0.527869 |  |
| blend | >1.0 | 245 | 52 | 0.333787 | 0.829199 |  |
| blend | >1.5 | 110 | 36 | 0.149864 | 0.554948 |  |

OBSERVATION: Pred-vs-true scatter plots with y=x reference lines were saved under the Git-ignored directory `h3_selectivity/outputs/models_run1/h1_failure_analysis_post_test/`.

| model | plot_path | n_rows | n_papers |
| --- | --- | --- | --- |
| U10 | `h3_selectivity/outputs/models_run1/h1_failure_analysis_post_test/stage_d_scatter_U10_pred_vs_true.png` | 734 | 69 |
| M06 | `h3_selectivity/outputs/models_run1/h1_failure_analysis_post_test/stage_d_scatter_M06_pred_vs_true.png` | 734 | 69 |
| blend | `h3_selectivity/outputs/models_run1/h1_failure_analysis_post_test/stage_d_scatter_blend_pred_vs_true.png` | 734 | 69 |

OBSERVATION: The prediction SDs are lower than the true-value SD for all three predictors, and true-binned tables show positive bias at low true `pIC50` and negative bias at high true `pIC50`. OBSERVATION: Predicted-bin summaries condition on model output and do not mirror the true-bin pattern in a way that would justify a stronger compression statement by themselves. HYPOTHESIS: No recalibration or mechanistic cause is inferred from these descriptive calibration views.

### Stage E: selectivity error decomposition

OBSERVATION: Stage E uses `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h3_test_pair_predictions.csv`, 196 corrected matched mutant-WT pairs across 22 papers, using the final-test corrected WT pairing convention (`DELTA_FIXED`): mutant rows are joined to WT rows by `document_key` and `ik14`. For each predictor, `e_mut = pred_mut - true_mut`, reconstructed `e_WT = pred_WT - true_WT`, and `delta_err = e_mut - e_WT`; measured-WT mode error equals `e_mut` by arithmetic because measured-WT predicted delta is `pred_mut - true_WT`, not because of a learned mechanism.

OBSERVATION: Table E1 source and denominator: `h3_test_pair_predictions.csv`, 196 pairs / 22 papers. SD uses sample SD (`ddof=1`); `sqrt_sd_mut2_plus_sd_wt2` is the no-correlation reference scale for `SD(delta_err)`.

| model | mean_e_mut | sd_e_mut | mean_e_WT | sd_e_WT | mean_delta_err | sd_delta_err | corr_e_mut_e_WT | sqrt_sd_mut2_plus_sd_wt2 | sd_delta_over_independent | predicted_wt_mae | measured_wt_mae | correct_sign_fraction_predicted_wt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | -0.150313 | 0.849435 | -0.458738 | 1.002362 | 0.308424 | 1.099427 | 0.303913 | 1.313876 | 0.836782 | 0.912669 | 0.683117 | 0.688776 | DESCRIPTIVE ONLY |
| M06 | -0.007283 | 0.828156 | -0.140882 | 0.937502 | 0.133599 | 1.061503 | 0.282048 | 1.250900 | 0.848591 | 0.862821 | 0.664402 | 0.739796 | DESCRIPTIVE ONLY |
| blend | -0.078798 | 0.813735 | -0.299810 | 0.946065 | 0.221011 | 1.064978 | 0.274746 | 1.247879 | 0.853430 | 0.877334 | 0.647837 | 0.698980 | DESCRIPTIVE ONLY |

OBSERVATION: Table E2 source and denominator: `h3_test_pair_predictions.csv`, 196 pairs / 22 papers. Grouped by mutant class; cells with `n_pairs < 10` or `<3` papers would be marked DESCRIPTIVE ONLY.

| model | class | n_pairs | n_papers | mean_e_mut | mean_e_WT | mean_delta_err | sd_delta_err | predicted_wt_mae | measured_wt_mae | correct_sign_fraction_predicted_wt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | Classical-Like | 51 | 7 | -0.360562 | -0.350818 | -0.009744 | 0.627026 | 0.506933 | 0.696305 | 0.666667 |  |
| U10 | T790M-like-3R | 49 | 8 | -0.358068 | -0.796815 | 0.438747 | 1.078333 | 0.955426 | 0.698715 | 0.897959 |  |
| U10 | T790M-like-3S | 96 | 17 | 0.067423 | -0.343510 | 0.410933 | 1.270011 | 1.106393 | 0.668148 | 0.593750 |  |
| M06 | Classical-Like | 51 | 7 | -0.050923 | 0.153944 | -0.204867 | 0.612161 | 0.525801 | 0.616305 | 0.686275 |  |
| M06 | T790M-like-3R | 49 | 8 | -0.271056 | -0.478549 | 0.207493 | 1.114091 | 0.931940 | 0.598308 | 0.938776 |  |
| M06 | T790M-like-3S | 96 | 17 | 0.150535 | -0.125156 | 0.275691 | 1.184821 | 1.006583 | 0.723688 | 0.666667 |  |
| blend | Classical-Like | 51 | 7 | -0.205743 | -0.098437 | -0.107306 | 0.611443 | 0.510529 | 0.612350 | 0.666667 |  |
| blend | T790M-like-3R | 49 | 8 | -0.314562 | -0.637682 | 0.323120 | 1.080099 | 0.930636 | 0.639938 | 0.918367 |  |
| blend | T790M-like-3S | 96 | 17 | 0.108979 | -0.234333 | 0.343312 | 1.209741 | 1.044992 | 0.670722 | 0.604167 |  |

OBSERVATION: Table E3 source and denominator: `h3_test_pair_predictions.csv`, 196 pairs / 22 papers. Grouped by paper; every paper row is DESCRIPTIVE ONLY because it is one paper (<3 papers), and rows with `n_pairs < 10` also meet the row-count flag.

| model | document_key | n_pairs | class_mix | mean_delta_err | sd_delta_err | predicted_wt_mae | measured_wt_mae | correct_sign_fraction_predicted_wt | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | CHEMBL2346524 | 18 | Classical-Like:18 | -0.350001 | 0.306032 | 0.417489 | 0.662105 | 0.944444 | DESCRIPTIVE ONLY |
| U10 | CHEMBL2407010 | 13 | Classical-Like:6; T790M-like-3S:7 | 0.010212 | 0.479096 | 0.431884 | 0.574344 | 0.461538 | DESCRIPTIVE ONLY |
| U10 | CHEMBL3351667 | 14 | T790M-like-3S:14 | 1.346378 | 0.819946 | 1.365971 | 0.511640 | 0.285714 | DESCRIPTIVE ONLY |
| U10 | CHEMBL3774304 | 2 | T790M-like-3S:2 | 1.484148 | 0.240028 | 1.484148 | 1.311762 | 0.000000 | DESCRIPTIVE ONLY |
| U10 | CHEMBL3817746 | 19 | Classical-Like:10; T790M-like-3S:9 | 0.994027 | 1.172105 | 1.218124 | 0.928136 | 0.315789 | DESCRIPTIVE ONLY |
| U10 | CHEMBL4024721 | 9 | T790M-like-3S:9 | -1.335623 | 0.664677 | 1.335623 | 1.029349 | 0.555556 | DESCRIPTIVE ONLY |
| U10 | CHEMBL4118234 | 18 | Classical-Like:8; T790M-like-3R:2; T790M-like-3S:8 | 0.904403 | 0.552931 | 0.904403 | 0.413923 | 0.722222 | DESCRIPTIVE ONLY |
| U10 | CHEMBL4152247 | 5 | T790M-like-3S:5 | -0.427591 | 0.557650 | 0.586021 | 0.392688 | 1.000000 | DESCRIPTIVE ONLY |
| U10 | CHEMBL4312015 | 3 | T790M-like-3S:3 | 0.318745 | 1.313882 | 0.898284 | 0.886809 | 0.666667 | DESCRIPTIVE ONLY |
| U10 | CHEMBL4321840 | 2 | T790M-like-3R:2 | -2.717351 | 0.633076 | 2.717351 | 1.186403 | 1.000000 | DESCRIPTIVE ONLY |
| U10 | CHEMBL4622942 | 5 | T790M-like-3R:3; T790M-like-3S:2 | -0.908453 | 0.595332 | 0.908453 | 0.676822 | 1.000000 | DESCRIPTIVE ONLY |
| U10 | CHEMBL4706488 | 6 | T790M-like-3S:6 | 0.677482 | 0.434658 | 0.680492 | 0.533766 | 0.833333 | DESCRIPTIVE ONLY |
| U10 | CHEMBL4831496 | 14 | T790M-like-3S:14 | 0.557991 | 1.221515 | 1.073742 | 0.651150 | 0.428571 | DESCRIPTIVE ONLY |
| U10 | CHEMBL5030539 | 2 | T790M-like-3S:2 | 2.205278 | 0.749972 | 2.205278 | 1.131517 | 0.000000 | DESCRIPTIVE ONLY |
| U10 | CHEMBL5113388 | 11 | Classical-Like:4; T790M-like-3R:4; T790M-like-3S:3 | 0.250823 | 0.847766 | 0.676829 | 0.646673 | 1.000000 | DESCRIPTIVE ONLY |
| U10 | CHEMBL5154643 | 6 | Classical-Like:3; T790M-like-3R:3 | -0.548935 | 1.158789 | 0.998178 | 0.994506 | 0.833333 | DESCRIPTIVE ONLY |
| U10 | CHEMBL5620342 | 8 | T790M-like-3R:8 | 0.574523 | 0.997609 | 0.941122 | 0.469141 | 0.625000 | DESCRIPTIVE ONLY |
| U10 | CHEMBL5647683 | 3 | Classical-Like:2; T790M-like-3S:1 | 0.151464 | 0.559005 | 0.423195 | 0.428617 | 1.000000 | DESCRIPTIVE ONLY |
| U10 | CHEMBL6103586 | 3 | T790M-like-3S:3 | 0.424004 | 0.407871 | 0.424004 | 0.699229 | 0.666667 | DESCRIPTIVE ONLY |
| U10 | CHEMBL6103626 | 7 | T790M-like-3S:7 | -0.843694 | 0.612728 | 0.843694 | 0.414463 | 0.857143 | DESCRIPTIVE ONLY |
| U10 | CHEMBL6109044 | 9 | T790M-like-3R:8; T790M-like-3S:1 | 0.170458 | 1.121020 | 0.929706 | 0.957010 | 0.888889 | DESCRIPTIVE ONLY |
| U10 | CHEMBL6127025 | 19 | T790M-like-3R:19 | 0.795302 | 0.510348 | 0.805897 | 0.719827 | 1.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL2346524 | 18 | Classical-Like:18 | -0.556275 | 0.329648 | 0.596065 | 0.483947 | 0.944444 | DESCRIPTIVE ONLY |
| M06 | CHEMBL2407010 | 13 | Classical-Like:6; T790M-like-3S:7 | -0.092218 | 0.319509 | 0.275317 | 0.757646 | 0.615385 | DESCRIPTIVE ONLY |
| M06 | CHEMBL3351667 | 14 | T790M-like-3S:14 | 1.166851 | 0.824923 | 1.220075 | 0.546349 | 0.285714 | DESCRIPTIVE ONLY |
| M06 | CHEMBL3774304 | 2 | T790M-like-3S:2 | 0.449836 | 0.462552 | 0.449836 | 0.880388 | 1.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL3817746 | 19 | Classical-Like:10; T790M-like-3S:9 | 0.595923 | 1.012198 | 0.970779 | 0.833729 | 0.631579 | DESCRIPTIVE ONLY |
| M06 | CHEMBL4024721 | 9 | T790M-like-3S:9 | -1.642533 | 0.625677 | 1.642533 | 1.258060 | 0.111111 | DESCRIPTIVE ONLY |
| M06 | CHEMBL4118234 | 18 | Classical-Like:8; T790M-like-3R:2; T790M-like-3S:8 | 0.792406 | 0.469662 | 0.792406 | 0.551915 | 0.722222 | DESCRIPTIVE ONLY |
| M06 | CHEMBL4152247 | 5 | T790M-like-3S:5 | -0.426456 | 0.604472 | 0.577272 | 0.383912 | 1.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL4312015 | 3 | T790M-like-3S:3 | 0.071836 | 1.200467 | 0.898043 | 0.572246 | 0.666667 | DESCRIPTIVE ONLY |
| M06 | CHEMBL4321840 | 2 | T790M-like-3R:2 | -3.176429 | 0.692260 | 3.176429 | 1.433037 | 1.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL4622942 | 5 | T790M-like-3R:3; T790M-like-3S:2 | -0.942823 | 0.331908 | 0.942823 | 0.633780 | 1.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL4706488 | 6 | T790M-like-3S:6 | 0.374753 | 0.172757 | 0.374753 | 0.778972 | 0.833333 | DESCRIPTIVE ONLY |
| M06 | CHEMBL4831496 | 14 | T790M-like-3S:14 | 0.824923 | 1.176873 | 1.163619 | 0.737688 | 0.500000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL5030539 | 2 | T790M-like-3S:2 | 1.711240 | 0.426698 | 1.711240 | 0.953916 | 0.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL5113388 | 11 | Classical-Like:4; T790M-like-3R:4; T790M-like-3S:3 | -0.044110 | 0.807539 | 0.600477 | 0.638032 | 1.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL5154643 | 6 | Classical-Like:3; T790M-like-3R:3 | -0.950204 | 0.838210 | 1.013860 | 0.697619 | 1.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL5620342 | 8 | T790M-like-3R:8 | 0.121782 | 1.105637 | 0.983807 | 0.486343 | 0.750000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL5647683 | 3 | Classical-Like:2; T790M-like-3S:1 | 0.118521 | 0.534725 | 0.400393 | 0.449918 | 1.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL6103586 | 3 | T790M-like-3S:3 | 0.580572 | 0.168825 | 0.580572 | 0.375089 | 0.666667 | DESCRIPTIVE ONLY |
| M06 | CHEMBL6103626 | 7 | T790M-like-3S:7 | -0.817494 | 0.511430 | 0.818088 | 0.566198 | 1.000000 | DESCRIPTIVE ONLY |
| M06 | CHEMBL6109044 | 9 | T790M-like-3R:8; T790M-like-3S:1 | 0.076858 | 1.003694 | 0.838434 | 0.948458 | 0.888889 | DESCRIPTIVE ONLY |
| M06 | CHEMBL6127025 | 19 | T790M-like-3R:19 | 0.698312 | 0.438244 | 0.734185 | 0.447622 | 1.000000 | DESCRIPTIVE ONLY |
| blend | CHEMBL2346524 | 18 | Classical-Like:18 | -0.453138 | 0.301086 | 0.498895 | 0.500984 | 0.944444 | DESCRIPTIVE ONLY |
| blend | CHEMBL2407010 | 13 | Classical-Like:6; T790M-like-3S:7 | -0.041003 | 0.391748 | 0.343961 | 0.620208 | 0.538462 | DESCRIPTIVE ONLY |
| blend | CHEMBL3351667 | 14 | T790M-like-3S:14 | 1.256614 | 0.811611 | 1.283114 | 0.518189 | 0.214286 | DESCRIPTIVE ONLY |
| blend | CHEMBL3774304 | 2 | T790M-like-3S:2 | 0.966992 | 0.111262 | 0.966992 | 1.096075 | 0.000000 | DESCRIPTIVE ONLY |
| blend | CHEMBL3817746 | 19 | Classical-Like:10; T790M-like-3S:9 | 0.794975 | 1.081768 | 1.086249 | 0.871846 | 0.315789 | DESCRIPTIVE ONLY |
| blend | CHEMBL4024721 | 9 | T790M-like-3S:9 | -1.489078 | 0.634902 | 1.489078 | 1.143704 | 0.444444 | DESCRIPTIVE ONLY |
| blend | CHEMBL4118234 | 18 | Classical-Like:8; T790M-like-3R:2; T790M-like-3S:8 | 0.848404 | 0.473931 | 0.848404 | 0.439179 | 0.722222 | DESCRIPTIVE ONLY |
| blend | CHEMBL4152247 | 5 | T790M-like-3S:5 | -0.427023 | 0.528619 | 0.544044 | 0.365722 | 1.000000 | DESCRIPTIVE ONLY |
| blend | CHEMBL4312015 | 3 | T790M-like-3S:3 | 0.195291 | 1.251825 | 0.898163 | 0.727526 | 0.666667 | DESCRIPTIVE ONLY |
| blend | CHEMBL4321840 | 2 | T790M-like-3R:2 | -2.946890 | 0.662668 | 2.946890 | 1.309720 | 1.000000 | DESCRIPTIVE ONLY |
| blend | CHEMBL4622942 | 5 | T790M-like-3R:3; T790M-like-3S:2 | -0.925637 | 0.461621 | 0.925637 | 0.618261 | 1.000000 | DESCRIPTIVE ONLY |
| blend | CHEMBL4706488 | 6 | T790M-like-3S:6 | 0.526117 | 0.280901 | 0.526117 | 0.584325 | 0.833333 | DESCRIPTIVE ONLY |
| blend | CHEMBL4831496 | 14 | T790M-like-3S:14 | 0.691457 | 1.187650 | 1.080317 | 0.652862 | 0.500000 | DESCRIPTIVE ONLY |
| blend | CHEMBL5030539 | 2 | T790M-like-3S:2 | 1.958259 | 0.588335 | 1.958259 | 1.042716 | 0.000000 | DESCRIPTIVE ONLY |
| blend | CHEMBL5113388 | 11 | Classical-Like:4; T790M-like-3R:4; T790M-like-3S:3 | 0.103356 | 0.822007 | 0.629256 | 0.631367 | 1.000000 | DESCRIPTIVE ONLY |
| blend | CHEMBL5154643 | 6 | Classical-Like:3; T790M-like-3R:3 | -0.749570 | 0.992481 | 0.975850 | 0.846063 | 0.833333 | DESCRIPTIVE ONLY |
| blend | CHEMBL5620342 | 8 | T790M-like-3R:8 | 0.348152 | 1.020017 | 0.916442 | 0.477497 | 0.750000 | DESCRIPTIVE ONLY |
| blend | CHEMBL5647683 | 3 | Classical-Like:2; T790M-like-3S:1 | 0.134992 | 0.546833 | 0.411794 | 0.439267 | 1.000000 | DESCRIPTIVE ONLY |
| blend | CHEMBL6103586 | 3 | T790M-like-3S:3 | 0.502288 | 0.280296 | 0.502288 | 0.537159 | 0.666667 | DESCRIPTIVE ONLY |
| blend | CHEMBL6103626 | 7 | T790M-like-3S:7 | -0.830594 | 0.539687 | 0.830594 | 0.415421 | 1.000000 | DESCRIPTIVE ONLY |
| blend | CHEMBL6109044 | 9 | T790M-like-3R:8; T790M-like-3S:1 | 0.123658 | 1.048374 | 0.884070 | 0.952734 | 0.888889 | DESCRIPTIVE ONLY |
| blend | CHEMBL6127025 | 19 | T790M-like-3R:19 | 0.746807 | 0.449737 | 0.765298 | 0.577823 | 1.000000 | DESCRIPTIVE ONLY |

OBSERVATION: Table E4 source and denominator: saved audit intervals in `h1_cv_and_test.md` Result Table Verification Addendum for final-test selectivity, 196 pairs / 22 papers. These saved model-minus-class-mean intervals are cited only; no bootstrap was recomputed.

| model | wt_mode | comparison | mae_diff | lo | hi | n_papers |
| --- | --- | --- | --- | --- | --- | --- |
| U10 | predicted_wt | U10 - train_class_mean | -0.079516 | -0.265096 | 0.096312 | 22 |
| M06 | predicted_wt | M06 - train_class_mean | -0.129364 | -0.354922 | 0.087235 | 22 |
| blend | predicted_wt | blend_U10_M06_w0.5 - train_class_mean | -0.114852 | -0.319162 | 0.081129 | 22 |
| U10 | measured_wt | U10 - train_class_mean | -0.057094 | -0.197298 | 0.080065 | 22 |
| M06 | measured_wt | M06 - train_class_mean | -0.075809 | -0.197615 | 0.068148 | 22 |
| blend | measured_wt | blend_U10_M06_w0.5 - train_class_mean | -0.092374 | -0.216434 | 0.043074 | 22 |

### Stage F: disagreement and complementarity

OBSERVATION: Stage F U10/M06 disagreement uses `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv`, 734 rows / 69 papers. Disagreement is per-row `abs(U10 - M06)`; errors are `(prediction - pIC50)`.

OBSERVATION: Table F1 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. Distribution of per-row U10/M06 disagreement and correlation of their errors.

| n_rows | n_papers | mean_abs_u10_minus_m06 | sd_abs_u10_minus_m06 | min | q25 | median | q75 | max | corr_errors_U10_M06 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 734 | 69 | 0.391775 | 0.316603 | 0.000500 | 0.153443 | 0.323827 | 0.555590 | 2.331202 | 0.894453 |

OBSERVATION: Table F2 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. Lowest and highest disagreement quartiles are defined by rank-ordered `abs(U10 - M06)`; cells are descriptive quartile summaries.

| disagreement_quartile | n_rows | n_papers | mean_abs_U10_minus_M06 | U10_mae | M06_mae | blend_mae | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q1_lowest | 184 | 47 | 0.077035 | 0.739535 | 0.737561 | 0.737447 |  |
| Q4_highest | 184 | 49 | 0.832357 | 0.962308 | 0.856580 | 0.843637 |  |

OBSERVATION: Table F3 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. Blend outcome compares absolute error of fixed 50/50 blend against U10 and M06 on the same row; oracle best-of-two is a diagnostic upper bound only and is not a usable model.

| item | n_rows | n_papers | fraction_rows | mae | note |
| --- | --- | --- | --- | --- | --- |
| blend beats both | 57 | 31 | 0.077657 | not applicable | row-count outcome |
| blend beats one | 677 | 67 | 0.922343 | not applicable | row-count outcome |
| blend loses to both | 0 | 0 | 0.000000 | not applicable | row-count outcome |
| blend ties/other | 0 | 0 | 0.000000 | not applicable | row-count outcome |
| U10 | 734 | 69 | not applicable | 0.853111 | reference MAE |
| M06 | 734 | 69 | not applicable | 0.801170 | reference MAE |
| blend | 734 | 69 | not applicable | 0.804889 | fixed 50/50 blend MAE |
| oracle best-of-two | 734 | 69 | not applicable | 0.653505 | DESCRIPTIVE ONLY; diagnostic upper bound, not a usable model |

OBSERVATION: Table F4 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. Strata show where U10 and M06 disagree most; `top_quartile_rows` counts rows in the highest disagreement quartile. Stage B already reports seen/unseen by class and assay for errors; this table is only disagreement concentration.

| stratum_type | stratum | n_rows | n_papers | mean_abs_U10_minus_M06 | top_quartile_rows | fraction_rows_top_quartile | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| class | Classical-Like | 111 | 23 | 0.445492 | 39 | 0.351351 |  |
| class | T790M-like-3R | 129 | 17 | 0.324927 | 13 | 0.100775 |  |
| class | T790M-like-3S | 232 | 35 | 0.353311 | 50 | 0.215517 |  |
| class | WT | 262 | 34 | 0.435992 | 82 | 0.312977 |  |
| assay_format | biochemical | 445 | 43 | 0.383118 | 107 | 0.240449 |  |
| assay_format | cellular | 169 | 19 | 0.490462 | 63 | 0.372781 |  |
| assay_format | unknown_or_mixed | 120 | 15 | 0.284898 | 14 | 0.116667 |  |
| seen_in_train | False | 666 | 62 | 0.413666 | 180 | 0.270270 |  |
| seen_in_train | True | 68 | 16 | 0.177381 | 4 | 0.058824 | DESCRIPTIVE ONLY |

OBSERVATION: Table F5 source and denominator: `h1_test_predictions.csv`, 734 rows / 69 papers. Papers are sorted by highest-quartile disagreement-row count, then mean disagreement; every paper row is DESCRIPTIVE ONLY because it is one paper (<3 papers).

| document_key | n_rows | mean_abs_U10_minus_M06 | top_quartile_rows | fraction_rows_top_quartile | note |
| --- | --- | --- | --- | --- | --- |
| CHEMBL2346524 | 37 | 0.606494 | 19 | 0.513514 | DESCRIPTIVE ONLY |
| CHEMBL5143652 | 27 | 0.523024 | 11 | 0.407407 | DESCRIPTIVE ONLY |
| CHEMBL3774304 | 21 | 0.491053 | 10 | 0.476190 | DESCRIPTIVE ONLY |
| CHEMBL3817746 | 29 | 0.420352 | 10 | 0.344828 | DESCRIPTIVE ONLY |
| CHEMBL4118234 | 26 | 0.398512 | 10 | 0.384615 | DESCRIPTIVE ONLY |
| CHEMBL4706488 | 14 | 0.664667 | 9 | 0.642857 | DESCRIPTIVE ONLY |
| CHEMBL3351739 | 18 | 0.580630 | 7 | 0.388889 | DESCRIPTIVE ONLY |
| CHEMBL1153290 | 10 | 0.641083 | 6 | 0.600000 | DESCRIPTIVE ONLY |
| CHEMBL6103626 | 18 | 0.465713 | 6 | 0.333333 | DESCRIPTIVE ONLY |
| CHEMBL6127025 | 33 | 0.336807 | 6 | 0.181818 | DESCRIPTIVE ONLY |
| CHEMBL4831496 | 29 | 0.334591 | 6 | 0.206897 | DESCRIPTIVE ONLY |
| CHEMBL5506072 | 9 | 0.523699 | 5 | 0.555556 | DESCRIPTIVE ONLY |
| CHEMBL3870325 | 12 | 0.436791 | 5 | 0.416667 | DESCRIPTIVE ONLY |
| CHEMBL6103586 | 6 | 0.632691 | 4 | 0.666667 | DESCRIPTIVE ONLY |
| CHEMBL5154643 | 9 | 0.545108 | 4 | 0.444444 | DESCRIPTIVE ONLY |

OBSERVATION: Grouping-control code readout: in `h3_selectivity/models/tune_h1_arms.py`, random maps use `RANDOM_MAP_SEEDS = [0, 1, 2]`; each `random_map*` prediction is itself a mean over training seeds 10-14, and `random_mean` is then computed as `np.mean(np.stack(random_map_preds, axis=0), axis=0)`. Therefore random-map metrics are computed on the mean prediction array over random map0/map1/map2 rows, not as an average of already-computed metric values. The final saved test grouping comparison in `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/` reports the matched U01/M01-style class-vs-exon reference protocol only; these controls are not compared against tuned U10/M06 ensembles as if grouping were the only difference.

OBSERVATION: Table F6 source and denominator: `h3_selectivity/outputs/models_run1/h1_grouping_test_compare/grouping_test_compare_summary.json`, H1 final test 734 rows / 69 papers. Matched reference protocol metrics only.

| model | n | mae | mse | pearson |
| --- | --- | --- | --- | --- |
| unimol_class | 734 | 0.848586 | 1.169516 | 0.400144 |
| unimol_exon | 734 | 0.884583 | 1.243278 | 0.336894 |
| morgan_class | 734 | 0.816595 | 1.051523 | 0.466343 |
| morgan_exon | 734 | 0.853730 | 1.114909 | 0.416049 |

OBSERVATION: Table F7 source and denominator: `grouping_test_compare_summary.json`, saved H1 paired paper bootstrap intervals over 69 papers. These intervals are reused, not recomputed.

| comparison | mae_diff | lo | hi | n_docs |
| --- | --- | --- | --- | --- |
| unimol_exon - unimol_class | 0.035997 | -0.003951 | 0.075633 | 69 |
| morgan_exon - morgan_class | 0.037135 | -0.005821 | 0.083079 | 69 |

OBSERVATION: Table F8 source and denominator: `grouping_test_compare_summary.json`, H3 corrected matched-pair selectivity 196 pairs / 22 papers. Matched reference protocol metrics only.

| model | wt_mode | n_pairs | n_papers | mae | mse | pearson |
| --- | --- | --- | --- | --- | --- | --- |
| unimol_class | predicted_wt | 196 | 22 | 0.936328 | 1.349562 | 0.449190 |
| unimol_class | measured_wt | 196 | 22 | 0.681896 | 0.768847 | 0.731442 |
| unimol_exon | predicted_wt | 196 | 22 | 0.914858 | 1.361941 | 0.400541 |
| unimol_exon | measured_wt | 196 | 22 | 0.761350 | 0.887146 | 0.687478 |
| morgan_class | predicted_wt | 196 | 22 | 0.879259 | 1.149326 | 0.512928 |
| morgan_class | measured_wt | 196 | 22 | 0.673784 | 0.689507 | 0.749818 |
| morgan_exon | predicted_wt | 196 | 22 | 0.890980 | 1.194466 | 0.472949 |
| morgan_exon | measured_wt | 196 | 22 | 0.695360 | 0.746633 | 0.728089 |

OBSERVATION: Table F9 source and denominator: `grouping_test_compare_summary.json`, saved H3 paired paper bootstrap intervals over 22 papers. These intervals are reused, not recomputed.

| comparison | mae_diff | lo | hi | n_docs |
| --- | --- | --- | --- | --- |
| predicted_wt unimol_exon - unimol_class | -0.021470 | -0.141185 | 0.086371 | 22 |
| predicted_wt morgan_exon - morgan_class | 0.011721 | -0.079236 | 0.091820 | 22 |
| measured_wt unimol_exon - unimol_class | 0.079454 | -0.007184 | 0.169816 | 22 |
| measured_wt morgan_exon - morgan_class | 0.021576 | -0.035041 | 0.080337 | 22 |

HYPOTHESIS: No new blend is proposed from these disagreement or grouping-control diagnostics.

OBSERVATION: File-integrity check for existing failure-analysis text: none found: one Stage 0/A/B/C/D/E/F heading each, no duplicated Stage F, and no rows containing `||`.


### Stage C follow-up: paper-level squared-error concentration within WT and mutant rows

OBSERVATION: Step 2 uses `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv`. Table C5 above ranked papers by absolute mean bias and mostly removed tiny papers; the follow-up below ranks by share of squared error within WT rows or mutant-combined rows instead. Rows are descriptive and are not a re-score.

OBSERVATION: Table C9 source and denominator: `h1_test_predictions.csv`; WT subset has 262 rows / 34 papers and mutant-combined subset has 472 rows / 55 papers. Top 5 papers are ranked separately for each model and row group by share of that group/model squared error.

| model | row_group | document_key | n_rows | assay_format_mix | bias_pred_minus_true | share_group_squared_error | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | WT | CHEMBL5543120 | 32 | biochemical:32 | -1.654679 | 0.237256 | DESCRIPTIVE ONLY |
| U10 | WT | CHEMBL3351739 | 18 | biochemical:18 | -1.614384 | 0.131556 | DESCRIPTIVE ONLY |
| U10 | WT | CHEMBL3870325 | 12 | biochemical:12 | -1.650429 | 0.096224 | DESCRIPTIVE ONLY |
| U10 | WT | CHEMBL3351667 | 23 | biochemical:23 | -1.191072 | 0.093212 | DESCRIPTIVE ONLY |
| U10 | WT | CHEMBL6127025 | 15 | cellular:15 | -1.403950 | 0.090352 | DESCRIPTIVE ONLY |
| U10 | mutant_combined | CHEMBL5143652 | 27 | cellular:27 | -1.026184 | 0.081474 | DESCRIPTIVE ONLY |
| U10 | mutant_combined | CHEMBL4765304 | 3 | biochemical:3 | 3.193959 | 0.066743 | DESCRIPTIVE ONLY |
| U10 | mutant_combined | CHEMBL4665812 | 8 | cellular:8 | -1.339936 | 0.066094 | DESCRIPTIVE ONLY |
| U10 | mutant_combined | CHEMBL3817746 | 19 | biochemical:9; cellular:10 | -0.078191 | 0.049431 | DESCRIPTIVE ONLY |
| U10 | mutant_combined | CHEMBL4312015 | 9 | biochemical:9 | 1.268317 | 0.042157 | DESCRIPTIVE ONLY |
| M06 | WT | CHEMBL5543120 | 32 | biochemical:32 | -1.529686 | 0.267369 | DESCRIPTIVE ONLY |
| M06 | WT | CHEMBL3351667 | 23 | biochemical:23 | -0.988045 | 0.087846 | DESCRIPTIVE ONLY |
| M06 | WT | CHEMBL3351739 | 18 | biochemical:18 | -1.068385 | 0.078498 | DESCRIPTIVE ONLY |
| M06 | WT | CHEMBL3870325 | 12 | biochemical:12 | -1.443922 | 0.078289 | DESCRIPTIVE ONLY |
| M06 | WT | CHEMBL6127025 | 15 | cellular:15 | -1.104106 | 0.068930 | DESCRIPTIVE ONLY |
| M06 | mutant_combined | CHEMBL4665812 | 8 | cellular:8 | -1.258890 | 0.066698 | DESCRIPTIVE ONLY |
| M06 | mutant_combined | CHEMBL4765304 | 3 | biochemical:3 | 2.901551 | 0.064263 | DESCRIPTIVE ONLY |
| M06 | mutant_combined | CHEMBL5247618 | 25 | unknown_or_mixed:25 | 0.634788 | 0.056312 | DESCRIPTIVE ONLY |
| M06 | mutant_combined | CHEMBL3817746 | 19 | biochemical:9; cellular:10 | -0.053326 | 0.044948 | DESCRIPTIVE ONLY |
| M06 | mutant_combined | CHEMBL6109044 | 13 | biochemical:11; cellular:2 | -0.343823 | 0.041482 | DESCRIPTIVE ONLY |
| blend | WT | CHEMBL5543120 | 32 | biochemical:32 | -1.592182 | 0.261159 | DESCRIPTIVE ONLY |
| blend | WT | CHEMBL3351739 | 18 | biochemical:18 | -1.341384 | 0.107239 | DESCRIPTIVE ONLY |
| blend | WT | CHEMBL3351667 | 23 | biochemical:23 | -1.089558 | 0.094437 | DESCRIPTIVE ONLY |
| blend | WT | CHEMBL3870325 | 12 | biochemical:12 | -1.547176 | 0.090110 | DESCRIPTIVE ONLY |
| blend | WT | CHEMBL6127025 | 15 | cellular:15 | -1.254028 | 0.083265 | DESCRIPTIVE ONLY |
| blend | mutant_combined | CHEMBL4665812 | 8 | cellular:8 | -1.299413 | 0.069960 | DESCRIPTIVE ONLY |
| blend | mutant_combined | CHEMBL4765304 | 3 | biochemical:3 | 3.047755 | 0.069839 | DESCRIPTIVE ONLY |
| blend | mutant_combined | CHEMBL5143652 | 27 | cellular:27 | -0.794313 | 0.056833 | DESCRIPTIVE ONLY |
| blend | mutant_combined | CHEMBL3817746 | 19 | biochemical:9; cellular:10 | -0.065758 | 0.048182 | DESCRIPTIVE ONLY |
| blend | mutant_combined | CHEMBL5247618 | 25 | unknown_or_mixed:25 | 0.481323 | 0.044246 | DESCRIPTIVE ONLY |

OBSERVATION: Table C10 source and denominator: `h1_test_predictions.csv`; WT subset has 262 rows / 34 papers and mutant-combined subset has 472 rows / 55 papers. Metrics after removing the five largest squared-error-share papers are descriptive only, not revised test results.

| model | row_group | removed_top5_sq_error_papers | n_rows_remaining | n_papers_remaining | mae_after_removing_top5 | bias_after_removing_top5 | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U10 | WT | CHEMBL5543120; CHEMBL3351739; CHEMBL3870325; CHEMBL3351667; CHEMBL6127025 | 162 | 29 | 0.731553 | -0.094975 | DESCRIPTIVE ONLY; not a re-score |
| U10 | mutant_combined | CHEMBL5143652; CHEMBL4765304; CHEMBL4665812; CHEMBL3817746; CHEMBL4312015 | 406 | 50 | 0.685422 | 0.010990 | DESCRIPTIVE ONLY; not a re-score |
| M06 | WT | CHEMBL5543120; CHEMBL3351667; CHEMBL3351739; CHEMBL3870325; CHEMBL6127025 | 162 | 29 | 0.791926 | 0.192203 | DESCRIPTIVE ONLY; not a re-score |
| M06 | mutant_combined | CHEMBL4665812; CHEMBL4765304; CHEMBL5247618; CHEMBL3817746; CHEMBL6109044 | 404 | 50 | 0.662819 | 0.044307 | DESCRIPTIVE ONLY; not a re-score |
| blend | WT | CHEMBL5543120; CHEMBL3351739; CHEMBL3351667; CHEMBL3870325; CHEMBL6127025 | 162 | 29 | 0.722867 | 0.048614 | DESCRIPTIVE ONLY; not a re-score |
| blend | mutant_combined | CHEMBL4665812; CHEMBL4765304; CHEMBL5143652; CHEMBL3817746; CHEMBL5247618 | 390 | 50 | 0.664555 | 0.046534 | DESCRIPTIVE ONLY; not a re-score |

OBSERVATION: Table C11 source and denominator: `h1_test_predictions.csv`, `CHEMBL5726142` has 4 rows. The four `Ex19del+L858R+T790M` rows share the same true value check shown below; report uses saved metadata only.

| document_key | ex19_rows | ex19_unique_true_values | ex19_all_true_6_522879 | paper_total_rows | paper_unique_true_values | other_rows_in_paper_share_same_true |
| --- | --- | --- | --- | --- | --- | --- |
| CHEMBL5726142 | 4 | 6.522879 | True | 4 | 6.522879 | 0 |


### Stage G: trace large errors

OBSERVATION: Declared selection rule before row inspection: use blend absolute error; include the 15 rows with largest `abs(blend - true)`, plus the 5 largest per class not already included, plus all rows of `CHEMBL4765304`, plus a paper-level summary of `CHEMBL5543120`. Source file is `h3_selectivity/outputs/models_run1/h1_final_prep/final_test_eval/h1_test_predictions.csv`, 734 rows / 69 papers. Flags use saved metadata only; no rows were excluded or relabeled.

OBSERVATION: Table G1 source and denominator: `h1_test_predictions.csv`, selected trace set has 35 rows. `other_rows_same_error_sign_in_paper` counts other rows in the same paper whose blend error has the same sign.

| row_id | document_key | ik14 | genotype_label | class | assay_format | pIC50 | U10 | M06 | blend_U10_M06_w0.5 | blend_error | abs_blend_error | seen_unseen | other_rows_same_error_sign_in_paper | other_rows_in_paper | provenance_flags_saved_metadata_only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 432 | CHEMBL4765304 | ZNMSKFVKBVCPAJ | T790M | T790M-like-3S | biochemical | 3.363843 | 6.885004 | 6.520178 | 6.702591 | 3.338748 | 3.338748 | unseen | 2 | 2 | none |
| 611 | CHEMBL5625196 | DFSDQJWWAXBBHO | L858R | Classical-Like | biochemical | 11.045757 | 7.388872 | 8.389585 | 7.889228 | -3.156529 | 3.156529 | unseen | 0 | 0 | none |
| 434 | CHEMBL4765304 | UXZDJRJJDCBSLW | T790M | T790M-like-3S | biochemical | 3.335706 | 6.596127 | 6.322867 | 6.459498 | 3.123792 | 3.123792 | unseen | 2 | 2 | same ik14 different genotype in same paper |
| 722 | CHEMBL6177958 | GYJPCEDNEKOEBM | L858R | Classical-Like | cellular | 9.744727 | 6.887976 | 6.636482 | 6.762229 | -2.982498 | 2.982498 | unseen | 1 | 1 | none |
| 408 | CHEMBL4665812 | FFMBLUIQUJAMEE | L858R | Classical-Like | cellular | 10.000000 | 6.725362 | 7.468395 | 7.096879 | -2.903121 | 2.903121 | unseen | 6 | 7 | same ik14 different genotype in same paper; identical true value across compounds in paper |
| 588 | CHEMBL5543120 | XHZSUEXQZOQCLO | WT | WT | biochemical | 9.795880 | 6.840863 | 7.037946 | 6.939405 | -2.856476 | 2.856476 | unseen | 31 | 31 | identical true value across compounds in paper |
| 410 | CHEMBL4665812 | GOAJIFLFYKGQGD | L858R | Classical-Like | cellular | 10.000000 | 6.971993 | 7.318335 | 7.145164 | -2.854836 | 2.854836 | unseen | 6 | 7 | same ik14 different genotype in same paper; identical true value across compounds in paper |
| 254 | CHEMBL3870325 | PCKCQQLBJXBCNU | WT | WT | biochemical | 9.920819 | 6.495322 | 7.739293 | 7.117308 | -2.803511 | 2.803511 | unseen | 11 | 11 | none |
| 433 | CHEMBL4765304 | UXZDJRJJDCBSLW | L858R | Classical-Like | biochemical | 3.988853 | 6.789147 | 6.550010 | 6.669579 | 2.680726 | 2.680726 | unseen | 2 | 2 | same ik14 different genotype in same paper |
| 449 | CHEMBL4831496 | XMVXGVTWJVDQPK | L858R+T790M | T790M-like-3S | biochemical | 9.611544 | 6.895015 | 7.209380 | 7.052198 | -2.559346 | 2.559346 | unseen | 16 | 28 | same ik14 different genotype in same paper |
| 583 | CHEMBL5543120 | FMZRZFFJJZHENK | WT | WT | biochemical | 9.795880 | 7.628878 | 6.972793 | 7.300836 | -2.495044 | 2.495044 | unseen | 31 | 31 | identical true value across compounds in paper |
| 582 | CHEMBL5543120 | RPEVJAKUNSLTDG | WT | WT | biochemical | 9.267606 | 6.714127 | 6.966054 | 6.840090 | -2.427516 | 2.427516 | unseen | 31 | 31 | none |
| 575 | CHEMBL5543120 | PHBABPPOPBBETK | WT | WT | biochemical | 9.124939 | 6.621255 | 6.951007 | 6.786131 | -2.338808 | 2.338808 | unseen | 31 | 31 | none |
| 147 | CHEMBL3351667 | LHHLPNVJMCVRGH | WT | WT | biochemical | 9.744727 | 7.251321 | 7.620374 | 7.435847 | -2.308880 | 2.308880 | unseen | 29 | 36 | same ik14 different genotype in same paper; replicate spread same key=0.694118 |
| 406 | CHEMBL4665812 | ZVCRDGKVDBJYMB | L858R | Classical-Like | cellular | 10.000000 | 7.928841 | 7.490557 | 7.709699 | -2.290301 | 2.290301 | unseen | 6 | 7 | same ik14 different genotype in same paper; identical true value across compounds in paper |
| 412 | CHEMBL4665812 | CBHNKMDPARMMCD | L858R | Classical-Like | cellular | 9.698970 | 7.343390 | 7.487929 | 7.415660 | -2.283310 | 2.283310 | unseen | 6 | 7 | same ik14 different genotype in same paper |
| 253 | CHEMBL3870325 | YBLBBOHIJOJAPV | WT | WT | biochemical | 9.568636 | 6.874165 | 7.738254 | 7.306209 | -2.262427 | 2.262427 | unseen | 11 | 11 | none |
| 590 | CHEMBL5543120 | PBOJUVGISNLNHX | WT | WT | biochemical | 9.154902 | 6.862344 | 7.048444 | 6.955394 | -2.199508 | 2.199508 | unseen | 31 | 31 | none |
| 723 | CHEMBL6177958 | XGODHKAQKVGYSQ | L858R | Classical-Like | cellular | 9.580044 | 7.455741 | 7.343360 | 7.399550 | -2.180494 | 2.180494 | unseen | 1 | 1 | none |
| 675 | CHEMBL6109044 | KMBMYNDPNVGEFI | WT | WT | biochemical | 9.036212 | 6.794518 | 6.922536 | 6.858527 | -2.177685 | 2.177685 | unseen | 10 | 14 | same ik14 different genotype in same paper |
| 186 | CHEMBL3351739 | CWFMGPWYOACYBH | WT | WT | biochemical | 9.301030 | 6.638015 | 7.674652 | 7.156333 | -2.144697 | 2.144697 | unseen | 17 | 17 | none |
| 668 | CHEMBL6109044 | SYTVDTWRIZNVEW | C797S+L858R+T790M | T790M-like-3R | biochemical | 10.080922 | 7.603478 | 8.297609 | 7.950544 | -2.130378 | 2.130378 | unseen | 10 | 14 | same ik14 different genotype in same paper |
| 551 | CHEMBL5252660 | IQJPWAAWPFBLPZ | Ex19del+T790M | T790M-like-3S | biochemical | 9.397940 | 7.132810 | 7.435553 | 7.284182 | -2.113758 | 2.113758 | unseen | 2 | 4 | replicate spread same key=2.443263 |
| 584 | CHEMBL5543120 | NXVZNVMICNOVJM | WT | WT | biochemical | 9.091515 | 7.159330 | 6.799892 | 6.979610 | -2.111905 | 2.111905 | unseen | 31 | 31 | identical true value across compounds in paper |
| 276 | CHEMBL4017490 | QXIOZIFTPMAING | Ex19del | Classical-Like | cellular | 9.397940 | 6.897069 | 7.696809 | 7.296939 | -2.101001 | 2.101001 | unseen | 1 | 2 | same ik14 different genotype in same paper |
| 552 | CHEMBL5329204 | NABZOYHCDFBNPB | C797S+L858R+T790M | T790M-like-3R | cellular | 4.906578 | 6.971874 | 7.015003 | 6.993439 | 2.086860 | 2.086860 | unseen | 0 | 0 | none |
| 2 | 10.7270/Q2FN199B | NDPDENJSSNGRDR | L858R | Classical-Like | unknown_or_mixed | 10.000000 | 8.191747 | 7.952636 | 8.072191 | -1.927809 | 1.927809 | unseen | 0 | 2 | none |
| 529 | CHEMBL5247618 | ZNKKGRMRTKXYDS | C797S+L858R+T790M | T790M-like-3R | unknown_or_mixed | 5.425506 | 7.205377 | 7.409647 | 7.307512 | 1.882006 | 1.882006 | unseen | 16 | 24 | none |
| 658 | CHEMBL6103626 | JRFADJDPVCNRHK | L858R+T790M | T790M-like-3S | biochemical | 6.727462 | 8.726007 | 8.420174 | 8.573091 | 1.845629 | 1.845629 | unseen | 13 | 17 | none |
| 651 | CHEMBL6103626 | GIASXNFZIKRCOM | L858R+T790M | T790M-like-3S | biochemical | 6.485054 | 8.207800 | 8.372299 | 8.290050 | 1.804996 | 1.804996 | unseen | 13 | 17 | none |
| 368 | CHEMBL4321840 | QWYLFZROSUGBFJ | C797S+Ex19del+T790M | T790M-like-3R | cellular | 9.000000 | 7.365945 | 7.077461 | 7.221703 | -1.778297 | 1.778297 | unseen | 9 | 17 | same ik14 different genotype in same paper; same ik14 different assay in same paper; identical true value across compounds in paper |
| 241 | CHEMBL3817746 | PABOJZLNADUBBE | T790M | T790M-like-3S | biochemical | 6.478078 | 8.648989 | 7.852014 | 8.250502 | 1.772424 | 1.772424 | unseen | 12 | 28 | same ik14 different genotype in same paper; same ik14 different assay in same paper |
| 357 | CHEMBL4312015 | UUCKDCIVSFGIHI | L858R+T790M | T790M-like-3S | biochemical | 6.004365 | 7.829904 | 7.686878 | 7.758391 | 1.754027 | 1.754027 | unseen | 11 | 12 | same ik14 different genotype in same paper |
| 217 | CHEMBL3817746 | APEBZRPPOOOJJN | L858R | Classical-Like | cellular | 9.420216 | 7.611535 | 7.808294 | 7.709914 | -1.710302 | 1.710302 | unseen | 15 | 28 | same ik14 different genotype in same paper; same ik14 different assay in same paper |
| 674 | CHEMBL6109044 | KMBMYNDPNVGEFI | C797S+L858R+T790M | T790M-like-3R | biochemical | 9.602060 | 7.895013 | 7.895513 | 7.895263 | -1.706797 | 1.706797 | unseen | 10 | 14 | same ik14 different genotype in same paper |

OBSERVATION: Table G2 source and denominator: `h1_test_predictions.csv`, paper summaries for the requested papers. `blend_sq_error_share` is the paper's share of total blend squared error over all 734 rows.

| document_key | n_rows | n_papers | class_mix | assay_format_mix | blend_mae | blend_bias | blend_sq_error_share | same_sign_rows_positive | same_sign_rows_negative | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CHEMBL4765304 | 3 | 1 | Classical-Like:1; T790M-like-3S:2 | biochemical:3 | 3.047755 | 3.047755 | 0.036903 | 3 | 0 | DESCRIPTIVE ONLY |
| CHEMBL5543120 | 32 | 1 | WT:32 | biochemical:32 | 1.592182 | -1.592182 | 0.123162 | 0 | 32 | DESCRIPTIVE ONLY |


### Stage H: synthesis and limitations

OBSERVATION: Ranked descriptive failure patterns are listed below; they are ranked by their contribution to squared-error interpretation and by whether they affect broad denominators.

| rank | pattern | table_reference | denominator | evidence | label |
| --- | --- | --- | --- | --- | --- |
| 1 | paper-level offsets | Stage A offset table; Stage C6 | 734 H1 rows / 69 papers; WT 262 rows / 34 papers; mutant 472 rows / 55 papers | Paper-mean centering removes SSE share U10=0.575, M06=0.552, blend=0.567; blend WT=0.797, blend mutant=0.479. | OBSERVATION |
| 2 | chemistry familiarity/Tanimoto is entangled with paper shifts | Stage B Tanimoto table | 734 H1 rows / 69 papers | Blend raw MAE decreases from 1.049 (<0.5) to 0.412 (>=0.9), while paper-mean-centered MAE ranges 0.509, 0.552, 0.578, 0.281 across bins; overall raw gradient is reduced after paper centering but not eliminated in every bin. | OBSERVATION |
| 3 | squared error concentrated in papers | Stage A concentration table | 734 H1 rows / 69 papers | Blend needs 11 papers for 50% of squared error and 26 papers for 80%. | OBSERVATION |
| 4 | large absolute errors dominate SSE | Stage D5 | 734 H1 rows / 69 papers | Blend |error|>1.0 rows are 245/734 and contribute 0.829 of total squared error; |error|>1.5 rows are 110/734 and contribute 0.555. | OBSERVATION |

HYPOTHESIS: Untested explanations and competing explanations are listed below; these are not causal claims.

| untested_explanation | competing_explanation | saved_data_discriminator | label |
| --- | --- | --- | --- |
| Paper-specific assay calibration or paper-level label scale shift | Compound/genotype distribution differs by paper; centering on the same rows can overstate removable error | Compare Stage A paper-offset table with Stage C class composition in top-10 papers and Stage D WT/mutant bins | HYPOTHESIS |
| Training-compound familiarity contributes to lower error | Seen compounds are concentrated in specific papers/classes/assays | Stage B mixed-paper table and Tanimoto paper-mean-centered table | HYPOTHESIS |
| WT rows have paper-level offset patterns | WT rows are concentrated in high-error papers and high true-pIC50 bins | Stage C6 WT offset share, Stage C7 top-10 composition, Stage D4 WT true-bin table | HYPOTHESIS |

OBSERVATION: Negative findings and non-claims.

| finding | basis | label |
| --- | --- | --- |
| No blend advantage over Morgan on final H1 potency | Stage 0 and Stage A: final-test M06 MAE 0.801170 vs blend MAE 0.804889; blend-M06 paired diff interval includes zero in audit | OBSERVATION |
| No established class-vs-exon effect in matched grouping controls | Stage F7/F9 saved intervals include zero for H1 and H3 class-vs-exon comparisons | OBSERVATION |
| No PACC final-test subgroup claim | Stage C1 has 0 PACC rows | OBSERVATION |
| No unseen-mutation claim from Ex19del+L858R+T790M | Stage C8 has 4 rows / 1 paper with zero-genotype-vector caveat | OBSERVATION |
| Table F3 blend beats one/loses to both is arithmetic for a 50/50 average | Stage F3; do not use as evidence of complementarity | OBSERVATION |

OBSERVATION: Limitations of this post-test descriptive failure analysis.

| limitation | consequence |
| --- | --- |
| Post-test descriptive analysis with subgroup multiplicity | Associations are exploratory and not confirmatory |
| Small cells and paper dependence | n<10 or <3 papers marked DESCRIPTIVE ONLY; paper rows are not independent evidence |
| Validation row-count ambiguity | Earlier validation results mix 733 capped and 1,002 raw validation rows; source/row count must be stated |
| CV coverage gap | CV OOF covers 6,615/6,670 rows; missing 55 S768I/PACC rows |
| Category-map qualification | Some category maps include validation categories; numeric scalers remain fit-only where reported |
| Paper-centering computed on same rows it scores | Offset removal is an upper-bound diagnostic, not an operational correction |

OBSERVATION: Results paragraph. On the fixed held-out H1 final test set, the dominant descriptive pattern is paper dependence: subtracting each paper's mean signed error removes about 0.55-0.57 of total squared error overall (Stage A) and about 0.80 of WT squared error versus about 0.48 of mutant-combined squared error for the blend (Stage C6). Error is also concentrated in papers and large-error rows: for the blend, 11 papers account for 50% of squared error and 26 papers account for 80% (Stage A), while rows with |error|>1.0 contribute 0.829 of squared error (Stage D5). Chemistry-neighborhood similarity is associated with raw error in Stage B Tanimoto bins, but the paper-mean-centered view reduces that gradient, so this remains a descriptive association rather than evidence of a chemistry-only mechanism.

HYPOTHESIS: Discussion paragraph. A cautious interpretation is that multiple paper-linked factors, compound/genotype composition, and potency range/calibration patterns jointly describe where the fixed models fail; saved metadata can discriminate some of these alternatives, but not assay-condition mechanisms such as ATP concentration because those columns are absent from the final prediction files. The WT bias and selectivity behavior are compatible with paper-offset and WT-specific distribution patterns in the appended tables, but no cause is established. These diagnostics should therefore be reported as post-test descriptive evidence, not as justification for changing the fixed models or selecting a new blend.

OBSERVATION: Unresolved issues and minimal repairs, without sweeps.

| issue | minimal_repair |
| --- | --- |
| CV OOF missing rows | If CV is used quantitatively, recompute saved-checkpoint CV inference with the approved unknown-genotype fallback; no retraining or sweeps |
| Report clutter / duplicated diagnostics risk | Keep one canonical failure-analysis section and cite raw ignored CSVs for detail |
| Validation source ambiguity | Annotate every validation table with raw 1,002 vs capped 733 source path and row count |
| Paper dependence | Where intervals are needed, use preapproved paper-level bootstrap only; do not select models from subgroups |


### Stage H addendum

OBSERVATION: Censoring / relation metadata check uses saved files only. The checked files were `h1_test_predictions.csv` (734 rows), `h1_train_final.csv` (6670 rows), and `h1_test_final_capped_15pct.csv` (734 rows).

| file | rows | relation_or_censoring_columns |
| --- | --- | --- |
| h1_test_predictions.csv | 734 | relation |
| h1_train_final.csv | 6670 | relation |
| h1_test_final_capped_15pct.csv | 734 | relation |

OBSERVATION: Relation/censoring summary for `h1_test_predictions.csv`, denominator 734 rows / 69 papers.

| relation_group | n_rows | n_papers | fraction_rows | blend_mae | note |
| --- | --- | --- | --- | --- | --- |
| exact | 734 | 69 | 1.000000 | 0.804889 |  |
| not_exact | 0 | 0 | 0.000000 | not applicable | DESCRIPTIVE ONLY |

OBSERVATION: For Stage G1 selected rows, the saved `seen_in_h1_train_ik14` flag and the count of same-paper rows sharing the blend-error sign are shown below.

| row_id | document_key | ik14 | seen_in_train_ik14 | other_rows_same_error_sign_in_paper | other_rows_in_paper |
| --- | --- | --- | --- | --- | --- |
| 432 | CHEMBL4765304 | ZNMSKFVKBVCPAJ | False | 2 | 2 |
| 611 | CHEMBL5625196 | DFSDQJWWAXBBHO | False | 0 | 0 |
| 434 | CHEMBL4765304 | UXZDJRJJDCBSLW | False | 2 | 2 |
| 722 | CHEMBL6177958 | GYJPCEDNEKOEBM | False | 1 | 1 |
| 408 | CHEMBL4665812 | FFMBLUIQUJAMEE | False | 6 | 7 |
| 588 | CHEMBL5543120 | XHZSUEXQZOQCLO | False | 31 | 31 |
| 410 | CHEMBL4665812 | GOAJIFLFYKGQGD | False | 6 | 7 |
| 254 | CHEMBL3870325 | PCKCQQLBJXBCNU | False | 11 | 11 |
| 433 | CHEMBL4765304 | UXZDJRJJDCBSLW | False | 2 | 2 |
| 449 | CHEMBL4831496 | XMVXGVTWJVDQPK | False | 16 | 28 |
| 583 | CHEMBL5543120 | FMZRZFFJJZHENK | False | 31 | 31 |
| 582 | CHEMBL5543120 | RPEVJAKUNSLTDG | False | 31 | 31 |
| 575 | CHEMBL5543120 | PHBABPPOPBBETK | False | 31 | 31 |
| 147 | CHEMBL3351667 | LHHLPNVJMCVRGH | False | 29 | 36 |
| 406 | CHEMBL4665812 | ZVCRDGKVDBJYMB | False | 6 | 7 |
| 412 | CHEMBL4665812 | CBHNKMDPARMMCD | False | 6 | 7 |
| 253 | CHEMBL3870325 | YBLBBOHIJOJAPV | False | 11 | 11 |
| 590 | CHEMBL5543120 | PBOJUVGISNLNHX | False | 31 | 31 |
| 723 | CHEMBL6177958 | XGODHKAQKVGYSQ | False | 1 | 1 |
| 675 | CHEMBL6109044 | KMBMYNDPNVGEFI | False | 10 | 14 |
| 186 | CHEMBL3351739 | CWFMGPWYOACYBH | False | 17 | 17 |
| 668 | CHEMBL6109044 | SYTVDTWRIZNVEW | False | 10 | 14 |
| 551 | CHEMBL5252660 | IQJPWAAWPFBLPZ | False | 2 | 4 |
| 584 | CHEMBL5543120 | NXVZNVMICNOVJM | False | 31 | 31 |
| 276 | CHEMBL4017490 | QXIOZIFTPMAING | False | 1 | 2 |
| 552 | CHEMBL5329204 | NABZOYHCDFBNPB | False | 0 | 0 |
| 2 | 10.7270/Q2FN199B | NDPDENJSSNGRDR | False | 0 | 2 |
| 529 | CHEMBL5247618 | ZNKKGRMRTKXYDS | False | 16 | 24 |
| 658 | CHEMBL6103626 | JRFADJDPVCNRHK | False | 13 | 17 |
| 651 | CHEMBL6103626 | GIASXNFZIKRCOM | False | 13 | 17 |
| 368 | CHEMBL4321840 | QWYLFZROSUGBFJ | False | 9 | 17 |
| 241 | CHEMBL3817746 | PABOJZLNADUBBE | False | 12 | 28 |
| 357 | CHEMBL4312015 | UUCKDCIVSFGIHI | False | 11 | 12 |
| 217 | CHEMBL3817746 | APEBZRPPOOOJJN | False | 15 | 28 |
| 674 | CHEMBL6109044 | KMBMYNDPNVGEFI | False | 10 | 14 |

OBSERVATION: Relation/censoring status for Stage G1 rows is shown below from saved metadata only.

| row_id | document_key | ik14 | relation |
| --- | --- | --- | --- |
| 432 | CHEMBL4765304 | ZNMSKFVKBVCPAJ | = |
| 611 | CHEMBL5625196 | DFSDQJWWAXBBHO | = |
| 434 | CHEMBL4765304 | UXZDJRJJDCBSLW | = |
| 722 | CHEMBL6177958 | GYJPCEDNEKOEBM | = |
| 408 | CHEMBL4665812 | FFMBLUIQUJAMEE | = |
| 588 | CHEMBL5543120 | XHZSUEXQZOQCLO | = |
| 410 | CHEMBL4665812 | GOAJIFLFYKGQGD | = |
| 254 | CHEMBL3870325 | PCKCQQLBJXBCNU | = |
| 433 | CHEMBL4765304 | UXZDJRJJDCBSLW | = |
| 449 | CHEMBL4831496 | XMVXGVTWJVDQPK | = |
| 583 | CHEMBL5543120 | FMZRZFFJJZHENK | = |
| 582 | CHEMBL5543120 | RPEVJAKUNSLTDG | = |
| 575 | CHEMBL5543120 | PHBABPPOPBBETK | = |
| 147 | CHEMBL3351667 | LHHLPNVJMCVRGH | = |
| 406 | CHEMBL4665812 | ZVCRDGKVDBJYMB | = |
| 412 | CHEMBL4665812 | CBHNKMDPARMMCD | = |
| 253 | CHEMBL3870325 | YBLBBOHIJOJAPV | = |
| 590 | CHEMBL5543120 | PBOJUVGISNLNHX | = |
| 723 | CHEMBL6177958 | XGODHKAQKVGYSQ | = |
| 675 | CHEMBL6109044 | KMBMYNDPNVGEFI | = |
| 186 | CHEMBL3351739 | CWFMGPWYOACYBH | = |
| 668 | CHEMBL6109044 | SYTVDTWRIZNVEW | = |
| 551 | CHEMBL5252660 | IQJPWAAWPFBLPZ | = |
| 584 | CHEMBL5543120 | NXVZNVMICNOVJM | = |
| 276 | CHEMBL4017490 | QXIOZIFTPMAING | = |
| 552 | CHEMBL5329204 | NABZOYHCDFBNPB | = |
| 2 | 10.7270/Q2FN199B | NDPDENJSSNGRDR | = |
| 529 | CHEMBL5247618 | ZNKKGRMRTKXYDS | = |
| 658 | CHEMBL6103626 | JRFADJDPVCNRHK | = |
| 651 | CHEMBL6103626 | GIASXNFZIKRCOM | = |
| 368 | CHEMBL4321840 | QWYLFZROSUGBFJ | = |
| 241 | CHEMBL3817746 | PABOJZLNADUBBE | = |
| 357 | CHEMBL4312015 | UUCKDCIVSFGIHI | = |
| 217 | CHEMBL3817746 | APEBZRPPOOOJJN | = |
| 674 | CHEMBL6109044 | KMBMYNDPNVGEFI | = |

OBSERVATION: Papers where at least three rows share an identical true `pIC50` are listed below. This is a FLAG for possible capped/thresholded or repeated labels, not a conclusion.

| document_key | pIC50_value | n_rows_sharing_value | n_unique_compounds | class_mix | assay_format_mix | note |
| --- | --- | --- | --- | --- | --- | --- |
| 10.7270/Q2NK3HD3 | 8.259637 | 10 | 10 | T790M-like-3S:10 | unknown_or_mixed:10 | FLAG; saved metadata only |
| CHEMBL5726142 | 6.522879 | 4 | 4 | T790M-like-3S:4 | biochemical:4 | FLAG; saved metadata only |
| 10.7270/Q2NK3HD3 | 7.698970 | 3 | 3 | T790M-like-3S:3 | unknown_or_mixed:3 | FLAG; saved metadata only |
| CHEMBL4665812 | 10.000000 | 3 | 3 | Classical-Like:3 | cellular:3 | FLAG; saved metadata only |
| CHEMBL5143652 | 9.045757 | 3 | 3 | T790M-like-3S:3 | cellular:3 | FLAG; saved metadata only |
| CHEMBL5725704 | 7.187087 | 3 | 3 | T790M-like-3S:3 | biochemical:3 | FLAG; saved metadata only |

OBSERVATION: Specific paper checks requested for shared true values.

| document_key | n_rows | shared_values_counts | max_rows_sharing_one_value |
| --- | --- | --- | --- |
| CHEMBL4665812 | 8 | 10.000000:3 | 3 |
| CHEMBL5726142 | 4 | 6.522879:4 | 4 |
| CHEMBL4321840 | 18 | 9.000000:2 | 2 |
| CHEMBL4765304 | 3 | none >=2 | 1 |

OBSERVATION: Fraction of all 734 final-test rows with selected exact/shared true values.

| criterion | n_rows | n_papers | fraction_rows |
| --- | --- | --- | --- |
| true pIC50 exactly 10.0 | 7 | 4 | 0.009537 |
| true pIC50 exactly 9.0 | 4 | 3 | 0.005450 |
| true pIC50 value shared by >=3 rows within at least one paper | 41 | 15 | 0.055858 |

OBSERVATION: `ik14` length check for row 675 and any non-14-character `ik14` values.

| row_id | document_key | ik14 | ik14_length | assessment |
| --- | --- | --- | --- | --- |
| 675 | CHEMBL6109044 | KMBMYNDPNVGEFI | 14 | printing issue in prior reply if shown with 13 characters; saved file has 14-character ik14 |

OBSERVATION: Addendum flags and whether Stage H synthesis needs amendment.

| item | needs_amending | exact_sentence_to_change | replacement_sentence |
| --- | --- | --- | --- |
| Results paragraph | yes | Chemistry-neighborhood similarity is associated with raw error in Stage B Tanimoto bins, but the paper-mean-centered view reduces that gradient, so this remains a descriptive association rather than evidence of a chemistry-only mechanism. | Chemistry-neighborhood similarity is associated with raw error in Stage B Tanimoto bins, but the paper-mean-centered view reduces rather than eliminates that gradient, so this remains a descriptive association rather than evidence of a chemistry-only mechanism. |
| Stage D5 citation | no | Rows with |error|>1.0 contribute 0.829 of squared error for blend. | No change; Stage D5 citation matches appended table. |
| ranking | no | Paper-level offsets ranked first; Tanimoto second; squared-error concentration third; large errors fourth. | No change required by addendum tables. |
