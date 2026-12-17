# EGFR Mutant-Selectivity

**Mechanism-Aware Deep Learning for Mutant-Selective EGFR Inhibitor Prediction**

**Group members:** Anisha Jaiswal and Srish Maulik (UCSF AICD3 final project)

Predicting experimental EGFR inhibitor potency and mutant-versus-wild-type selectivity using molecular representations and curated mutation groups.

## 1. The gap we address

**The clinical problem.** Mutations in EGFR (a protein that drives growth signals in cells) cause many lung cancers. Different EGFR mutations respond very differently to the same drug. A good drug blocks the mutant protein strongly while mostly sparing normal ("wild-type") EGFR, which limits side effects.

**What is missing.**
- Mutations are usually grouped by exon. This works poorly for rare mutations.
- Robichaux et al. (*Nature* 2021) showed that grouping mutations by their **structural effect** on the protein predicts drug response better.
- To our knowledge, that structural class had not been tested as an input to a machine-learning model that predicts drug potency.
- The public potency data is also very noisy. In our data, the source paper alone explains about 54% of the label variance, while structural class explains about 14%. Measurements of the same type of assay from different papers disagree often enough that a naive model mostly learns "which paper is this".

**Our questions.**
- **H1 (potency):** does giving the model a mutation's Robichaux class improve prediction of potency (pIC50; higher means more potent)?
- **H3 (selectivity):** can a model predict mutant pIC50 minus wild-type pIC50 for a drug?
- (H2, a Cheng-Prusoff correction for ATP concentration, was dropped because fewer than 4% of rows had ATP data.)

## 2. Approach at a glance

```mermaid
flowchart LR
    A["ChEMBL + BindingDB<br/>10,906 measurements<br/>349 papers, 4,875 compounds,<br/>19 EGFR genotypes"] --> B["Preprocessing<br/>genotype to Robichaux class<br/>assay-type flags<br/>paper-held-out split"]
    B --> C["Molecule features<br/>Morgan fingerprint (2,048 bits)<br/>or frozen Uni-Mol (512-d)<br/>+ 7 RDKit descriptors"]
    C --> D["Trainable encoder<br/>drug embedding<br/>+ assay flags<br/>+ genotype embedding"]
    D --> E["Shared MLP<br/>one output per group"]
    F["Class label<br/>(supplied, not predicted)"] --> G
    E --> G["Gate: class picks<br/>the prediction"]
    G --> H["Predicted pIC50<br/>10-seed ensemble,<br/>50/50 Morgan + Uni-Mol blend"]
    H --> I["Evaluation<br/>vs. mean baseline<br/>Robichaux vs. exon vs. random<br/>paper-level bootstrap CIs"]
```

**Key design choices, in one line each.**
- The model sees the mutation's **class** as an input, so we can test whether class helps by swapping the grouping (Robichaux, exon, random) and keeping everything else fixed.
- Data is split **by paper**, so the model cannot memorize a paper's lab habits.
- Confidence intervals come from **resampling whole papers**, because rows from one paper are not independent.

**How the project evolved.**

| Step | What we tried | What we learned |
|---|---|---|
| Take 1 | Ridge regression on raw labels | No class benefit |
| Take 2 | Within-paper demeaning | Still none with a linear model |
| Take 3 | PCA(50) + small MLP | First real class effect, but one seed and a looser split |
| Take 5 | Gated network, re-implemented in NumPy with a gradient check | Effect checked over seeds |
| Take 6 | Class-balanced split fix | Fixed class imbalance and wild-type identifiability |
| Final | Tuned PyTorch pipeline (M06 Morgan, U10 Uni-Mol) | Main results below |

## 3. Method in detail

**Data.** Literature potency measurements from ChEMBL and BindingDB: 10,906 usable rows, 349 documents, 4,875 compounds, 19 genotypes. Four genotypes could not be mapped to a class by our rules. Each row also carries an assay-format category (biochemical, cellular, unknown).

**Class mapping.** `egfr_clean/genotype_to_class.csv` maps each genotype to a Robichaux structural class. Class order affects predictions, so do not edit it.

**Splits.** Frozen split files (`h1_real_data/split_assignments.csv`, `row_splits.csv`) split by source paper into train/validation/test. Main validation has 1,002 rows. Main test has 734 rows from 69 papers. The primary PyTorch split is paper-held-out and permits some compound overlap. The supporting NumPy experiments (`h1_real_data/`) used a stricter compound-aware, class-balanced split in which a few widely tested reference compounds are exempt.

**Molecular features.**
- Morgan fingerprint: 2,048 bits, radius 2 (RDKit).
- Uni-Mol: frozen 512-dimensional `cls_repr` vector (`unimol_tools==0.1.6`), cached to disk.
- Seven RDKit physicochemical descriptors, scaled on training data.

**Model (gated class head).**
1. A trainable encoder combines the molecular features with the descriptors into a drug embedding.
2. Assay-format indicators are concatenated. In the `class_delta` configuration, a learned 16-dimensional genotype embedding is added too (zero-initialized).
3. A shared MLP produces one linear output per group.
4. The supplied class index selects which output is the prediction.

The class is **given, not predicted**. Genotype embeddings are lookup tables, not protein-structure encoders.

**Training.** AdamW, He initialization, batch size 64, early stopping on validation with best-weight restoration. Ten seeds per recipe (seeds 10 to 19); predictions are averaged within each representation, then the Morgan and Uni-Mol ensembles are blended 50/50.

| Setting | Morgan (M06) | Uni-Mol (U10) |
|---|---|---|
| Loss | MSE | Huber |
| Learning rate | 3e-4 | 1e-3 |
| Weight decay | 1e-3 | 1e-2 |
| Scheduler | none | plateau |
| Early-stopping patience | 50 epochs | 30 epochs |
| Max epochs | 400 | 300 |

**Grouping controls.** To test whether class helps, only the genotype-to-group assignment changes: Robichaux, exon, or random (assignment seeds 0, 1, 2). Five model seeds per condition, genotype embeddings off. The common supported subset is 730 test rows from 68 papers (four `Ex19del+L858R+T790M` rows are excluded because the random maps do not cover them). Paired paper-level bootstrap: 2,000 draws, seed 0.

**Supporting NumPy cross-check.** An independent NumPy implementation (PCA + MLP, fingerprint encoder + gated head, Uni-Mol encoder + gated head) was run with real, random and no class information. This is a separate track from the PyTorch results and should not be pooled with them.

## 4. Results

**Potency (H1), main test set, 734 rows from 69 papers.**

| Predictor | Val MAE | Test MAE | Test MSE | Test r |
|---|---:|---:|---:|---:|
| Training-mean baseline | 0.961 | 0.940 | 1.292 | n/a |
| Morgan (M06) | 0.796 | 0.801 | 1.000 | 0.482 |
| Frozen Uni-Mol (U10) | 0.781 | 0.853 | 1.201 | 0.382 |
| 50/50 blend | 0.767 | 0.805 | 1.037 | 0.468 |

The blend was chosen on validation and cut test MAE by about 14% against the mean baseline. On test, Morgan alone was slightly better numerically.

**Does structural class help? (730-row common subset, test MAE).**

| Encoder | Robichaux | Exon | Random |
|---|---:|---:|---:|
| Morgan | 0.820 | 0.857 | 0.830 |
| Uni-Mol | 0.851 | 0.888 | 0.863 |

Robichaux has the lowest error in every comparison, but every 95% interval for the difference includes zero (for example, exon minus Robichaux with Morgan: 0.037, interval [-0.003, 0.086]). We read this as a **favorable trend, not a statistically established effect**. These grouping tests were run after the primary test evaluation, so they are follow-up analyses.

**Error analysis (descriptive, not causal).**
- 11 papers account for half of the blend's squared error.
- Wild-type is hardest: wild-type test MAE 0.972 versus 0.665 to 0.829 for mutant classes, and wild-type is predicted too low on average.
- Seen compounds (68 test rows) versus unseen (666 rows): the error gap narrows inside the nine papers that contain both.

**Selectivity (H3).** The paired-training experiment (1,106 train, 251 validation and 208 test pairs) reports test MSE 0.790 for inference only and 0.776 after fine-tuning on the gap, with test correlation 0.718 and 0.771. It starts from the NumPy encoder with gated head and is implemented in `h1_real_data/train_delta_direct.py`; its saved output is `delta_direct_training_results.json`. Rerunning it needs the locally generated H3 validation/test CSVs. The PyTorch subtraction-only evaluation on 196 matched pairs is a different population.

**Limitations.** Only our own models were compared, not published predictors. The main test set has no PACC rows. Assay conditions such as ATP concentration are missing. Class labels are curated by hand. Different experiments use different data subsets.

**Future work.** Test H3 on mutations held out of training; repeat the Uni-Mol comparison with a larger tuning budget; add compound-side features such as binding mode; run the M0 to M3 ladder on real data (so far verified on synthetic fixtures only).

## 5. Where the code is and how to run it

### Code map (branch `AI203`)

| What | File (from repo root) | How to use it |
|---|---|---|
| **Settings and paths** | `h3_selectivity/models/config.py` | Read first. Holds all paths, class order and expected row counts (checked by `data.py`). |
| **Data loading and cleaning** | `h3_selectivity/models/data_h1.py`, `data.py` | Imported by the other scripts. Builds the H1 table from `modeling_prep_mtl_20261108_204359 2/measurements_genotype_named.csv`. |
| **Features** | `features.py`, `features_unimol.py` | Morgan fingerprints, 7 RDKit descriptors, cached frozen Uni-Mol vectors. |
| **Model** | `nn_models.py`, `nn_models_unimol.py` | Encoder, genotype embedding, shared MLP, class-gated output. |
| **Training loop** | `train.py` | AdamW, early stopping, best-weight restore. |
| **Grouping (Robichaux / exon / random)** | `groupings.py` | Defines the group maps used in the class tests. |
| **Metrics and bootstrap** | `metrics.py` | MAE, MSE, Pearson r, paired paper-level bootstrap. |
| **Hyperparameter search** | `tune_h1_v2.py`, `tune_h1_ens.py`, `tune_h1_arms.py`, `tune_h1_arms2.py` | Historical search code; results are in `h3_selectivity/outputs/models/h1_embeddings/h1_search_v2.csv`. |
| **Final ensembles** | `prepare_h1_final_stage3_ensembles.py` | `python -m h3_selectivity.models.prepare_h1_final_stage3_ensembles` trains the 20 final models (10 Morgan + 10 Uni-Mol). |
| **Validation check** | `prepare_h1_final_stage4_validation_check.py` | Run after Stage 3. Must match `h1_ensemble.csv` within 0.001. |
| **Final test scoring** | `run_h1_final_test_eval.py` | Produces the test predictions behind Table 1. |
| **Class controls** | `run_h1_random_noclass_control_test.py`, `run_h1_random_common_subset_test.py` | Random-group controls and the 730-row Robichaux/exon/random comparison. |
| **Cross-validation** | `run_h1_cv_part_a.py` | Five-fold paper-grouped CV inside the training data. |
| **Selectivity (H3) pairs** | `h3_selectivity/build_delta_pic50.py`, `selectivity_builder.py` | Builds mutant-minus-WT pairs (run from inside `h3_selectivity/`). |
| **Class mapping** | `egfr_clean/genotype_to_class.csv` | Genotype to Robichaux class. Do not edit. |
| **Frozen split** | `h1_real_data/split_assignments.csv`, `row_splits.csv` | Paper-level train/val/test assignments. Do not edit. |
| **Detailed experiment log** | `h1_cv_and_test.md` | Every experiment, population, and caveat. |
| **Full reproduction notes** | `REPRODUCIBILITY.md` | Longer technical guide with all caveats. |

### Supporting NumPy cross-check (`h1_real_data/`)

An independent NumPy implementation, used to check that the class effect does not depend on one framework. These files were first committed on `main` (commit `f6e193c4412d75c5a5045bccd3d1a3a59ba21fb3`) and are copied onto this branch unchanged, except that the hard-coded input paths in `train_delta_direct.py` were replaced (see the H3 note below). It uses a stricter leakage-aware split (`row_splits_leakage_aware.csv`, built by `make_split_leakage_aware.py`; a few widely tested reference compounds are exempt) and fingerprint-only features (no RDKit descriptors). Its results are a separate track from the PyTorch results above and should not be pooled with them.

| What | File | Output |
|---|---|---|
| Ridge, real vs. random vs. no class (Take 1) | `train_h1_comparison.py` | `h1_comparison_results.json` |
| Within-paper demeaning (Take 2) | `train_h1_within_doc.py` | `h1_within_doc_results.json` |
| PCA(50) + MLP (Take 3 and 4) | `train_h1_pca_mlp.py` | `h1_pca_mlp_results.json` |
| Fingerprint encoder + gated head | `train_h1_embed_mlp.py`, `nn_models_np.py` | `h1_embed_mlp_results.json` |
| Uni-Mol encoder + gated head | `featurize_unimol.py`, `train_h1_unimol_mlp.py` | `h1_unimol_mlp_results.json` |
| Gradient check of the NumPy backward pass | `grad_check.py` | printed |
| H3: inference-only vs. fine-tuned on the gap | `train_delta_direct.py` | `delta_direct_training_results.json` |
| Class mapping rules used here | `class_map_rulebased.py` | n/a |

To rerun it, first build the fingerprint file and place it next to the scripts, then run from `h1_real_data/`:

```bash
cd "modeling_prep_mtl_20261108_204359 2" && python3 compute_fingerprints.py && cp mgn_eligible_fingerprints.npz ../h1_real_data/ && cd ../h1_real_data
python3 train_h1_pca_mlp.py        # needs numpy and pandas only
python3 train_h1_embed_mlp.py
python3 grad_check.py
```

**H3 provenance (`train_delta_direct.py`, 1,106 / 251 / 208 pairs).** The script and its saved result (`delta_direct_training_results.json`) are committed and report the expected counts and scores. The original run read the pair table from `/tmp/pairs_v2.csv` and the validation/test files from `/mnt/user-data/uploads/`. The script now points to `h3_selectivity/outputs/delta_pic50_pairs_v2.csv` (committed) and `h3_selectivity/outputs/models/h1_embeddings/h3_{val,test}_unpivoted_exact.csv`. Two caveats: the two `h3_*_unpivoted_exact.csv` files are **not in the repo**, and the result JSON does not store the exact pair IDs. We have not confirmed that a rerun reproduces the exact split, so treat this experiment as partly verified. The saved JSON can be checked without rerunning.

### Setup

```bash
git clone -b AI203 https://github.com/srishmaulik/EFGR_Mutant_Selectivity.git
cd EFGR_Mutant_Selectivity
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # includes unimol_tools, needed only to rebuild the Uni-Mol cache
```

`requirements.txt` lists the packages without pinned versions, because we did not record a lock file. If you need the exact numbers, match the original environment (see `REPRODUCIBILITY.md`).

### Choose a route

| Goal | What you need | Training? |
|---|---|---|
| **Read the results** | This repo only. Open `h1_cv_and_test.md`, `h3_selectivity/models/H1_SEARCH_V2_SUMMARY.md`, `h1_search_v2.csv`, `h1_ensemble.csv`. | No |
| **Run the unit tests** | Python packages above | No |
| **Re-score saved models** | Uni-Mol caches and the 20 Stage 3 checkpoints (large, not committed) | No |
| **Rebuild the final models** | Prepared train/val/test CSVs, selected recipes, Uni-Mol cache | Yes (20 fits) |

### Run the tests

Test files are included. We have **not** recorded a passing result for these exact commands as written, so run them yourself. Tests that touch the neural network need `torch` and `rdkit`:

```bash
python -m pytest h3_selectivity/models/tests/test_data.py h3_selectivity/models/tests/test_metrics.py h3_selectivity/models/tests/test_baselines.py
python -m pytest h3_selectivity/tests h3_selectivity/data_checks/tests
python -m pytest h3_selectivity/models/tests          # full model tests, needs torch and rdkit
```

### Run the pipeline, in order

Run from the repository root. Read each script first. Warnings:

- Step 1's final-sweep also runs a regularization sweep. Historical sweeps are optional and are not needed to reuse the fixed final models.
- Step 2 **retrains** all 20 models.
- Step 3 appends to the results report.
- Step 4 writes prediction files and appends text to the report.

Back up or commit your working tree before running them.

```bash
# 1. (once) prepared train/val/test CSVs are written by export_final_h1_splits in run_h1.py
#    (called by the final-sweep step; it also runs a regularization sweep)
python -m h3_selectivity.models.run_h1 --step final-sweep

# 2. train the 20 final models (10 seeds x Morgan and Uni-Mol)
python -m h3_selectivity.models.prepare_h1_final_stage3_ensembles

# 3. gate: validation MAE/MSE must match h1_ensemble.csv within 0.001
python -m h3_selectivity.models.prepare_h1_final_stage4_validation_check

# 4. test predictions (Table 1)
python -m h3_selectivity.models.run_h1_final_test_eval

# 5. class controls (Robichaux vs exon vs random)
python -m h3_selectivity.models.run_h1_random_noclass_control_test
python -m h3_selectivity.models.run_h1_random_common_subset_test
```

**Pass/fail gate.** After step 3, the validation MAE should be 0.7812 for U10, 0.7961 for M06 and 0.7670 for the blend. If not, stop and diagnose before running step 4.

**Selectivity pairs (H3 data).**

```bash
cd h3_selectivity
python build_delta_pic50.py
python coverage_report.py
```

**Inputs and what is not in the repo.** Committed: the active measurements file (`modeling_prep_mtl_20261108_204359 2/measurements_genotype_named.csv`), some `Data/` package files, the class map, the frozen split files, the H3 pair table and the model-selection ledgers. Not committed: specific final input CSVs, Uni-Mol caches, trained checkpoints and some diagnostic files. `REPRODUCIBILITY.md` lists the input paths.

**What a fresh clone can and cannot do.** You can inspect the code, saved results and ledgers, and run the unit tests. You cannot currently rerun every final table, because the missing artifacts above, or the exact steps that regenerate them, are not recorded here.

**Using the model.** The model needs a SMILES string, an assay-format category, and a **class label** for the mutation (from `egfr_clean/genotype_to_class.csv`). It does not predict the class of an unknown mutation.

## 6. Contributions

- **Anisha Jaiswal:** H1 experimental design, assay-noise diagnosis, leakage-aware split, the Take 1 to 6 experiments, H3 model training and evaluation, report drafting.
- **Srish Maulik:** architecture design, genotype-to-class mapping, identification of compound-overlap leakage, H3 dataset construction and validation, the tuned PyTorch Morgan/Uni-Mol comparison and grouping ablation, report drafting.

**AI use.** Claude was used as a coding assistant. Experimental design and conclusions are the students' own.

## References

1. Cichonska et al., *Nat. Commun.* 12:3307 (2021).
2. Kingma and Ba, Adam. *ICLR* (2015).
3. Robichaux et al., *Nature* 597:732-737 (2021).
4. Schifferstein et al., *J. Chem. Inf. Model.* 64:9196-9204 (2024).
