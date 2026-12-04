# EGFR Mutant-Selectivity

Predicting mutant-selective EGFR inhibitor potency from structural mutation
class. Stanford CS230 project (Anisha Jaiswal, Srish Maulik).

## Repo layout

- `Data/` — raw source data packages (not code)
- `dataset/` — the real dataset currently in use (`measurements_genotype_named.csv`) and `compute_fingerprints.py`, which builds molecular fingerprints from it
- `egfr_clean/` — `genotype_to_class.csv`, the genotype-to-Robichaux-class mapping used throughout
- `h1_real_data/` — the leakage-aware, class-balanced train/val/test split, and all H1 (class-sharing) model training/evaluation/plotting scripts
- `h3_selectivity/` — the mutant-minus-WT selectivity (ΔpIC50) dataset builder, its checks, and the direct-delta training/scoring scripts
- `batch2_curation_tools/` — the genotype-to-Robichaux-class catalog validator and comparability engine (pure Python stdlib, with its own tests)
- `m0_baseline/`, `m1_baseline/`, `m3_class_aware/` — the M0 (mean), M1 (per-genotype ridge), and M3 (class-aware shared model) rungs of the M0-M3 architecture ladder. **Built and verified on synthetic fixtures only — not yet run on the real dataset.**
- `fingerprint_model.py` — M2's training script (shared MLP, no class input)
- `baseline.py` / `baseline_results.txt` — Srish's early ΔpIC50 (selectivity) baseline

See the "CS230 Project Plan" doc for the current task list and 3-day plan.

## Setup

Requires Python 3.10+ (developed on 3.10.12). There's no `requirements.txt`
yet — install what each step below needs.

**Core deps** (needed almost everywhere): `numpy`, `pandas`, `matplotlib`

```
pip install numpy pandas matplotlib
```

**Heavier deps**, needed only for specific steps (see each section below):
`rdkit`, `torch`, `unimol_tools`, `huggingface_hub`, `networkx`, `scikit-learn`,
`openpyxl`, `pdfplumber`.

```
pip install rdkit torch unimol_tools huggingface_hub networkx scikit-learn openpyxl pdfplumber
```

If you're on a Mac with both a Homebrew `python3` and a conda `python`,
make sure you install into and run with the same interpreter — `python3 -m pip install ...`
followed by `python script.py` can silently use two different environments.

## Data you need before running anything

The curated CSVs (`dataset/measurements_genotype_named.csv`,
`egfr_clean/genotype_to_class.csv`, `h1_real_data/row_splits_leakage_aware.csv`,
etc.) are already committed to this repo, so a fresh clone has what it needs
to start.

What is **not** committed (gitignored, since they're large and derived):
`mgn_eligible_fingerprints.npz` and `unimol_embeddings.npz`. You have to
regenerate these yourself (see below) before running anything that depends
on them.

## Reproducing the H1 results (Table 1 in the report)

Run in this order from the repo root:

1. **Compute molecular fingerprints** (needs `rdkit`):
   ```
   cd dataset
   python3 compute_fingerprints.py
   ```
   Reads `measurements_genotype_named.csv` in the same folder, writes
   `mgn_eligible_fingerprints.npz` next to it.

2. **Train and evaluate the PCA(50)+MLP architecture** (only needs numpy/pandas):
   ```
   cd h1_real_data
   python train_h1_pca_mlp.py
   ```
   Uses the existing `row_splits_leakage_aware.csv` split. Overwrites
   `h1_pca_mlp_results.json` with fresh A (real class) / C (random class,
   control) / D (no class) numbers.

3. **(Optional) Get Uni-Mol embeddings** for the Uni-Mol ablation row (needs
   `torch`, `rdkit`, `unimol_tools`, `huggingface_hub`, and network access to
   download a pretrained checkpoint from Hugging Face):
   ```
   cd h1_real_data
   python featurize_unimol.py
   ```
   Writes `unimol_embeddings.npz`. Then:
   ```
   python train_h1_unimol_mlp.py
   ```
   This training script itself only needs numpy — the heavy deps are only
   needed for the featurization step above.

4. **Train the fingerprint-encoder architecture** (only needs numpy/pandas):
   ```
   python train_h1_embed_mlp.py
   ```

5. **Regenerate the figures**:
   ```
   python plot_h1_results.py
   python plot_h1_final_comparison.py
   ```
   Produces `h1_results_comparison.png` (the one figure actually used in the
   report) and `h1_final_architecture_comparison.png`.

Other scripts in `h1_real_data/`: `grad_check.py` is a numerical gradient
check for the shared encoder (sanity-checks backprop, not part of the main
pipeline); `sweep_h1_embed_mlp.py` sweeps hyperparameters for the fingerprint
encoder; `train_delta_direct.py` / `score_h3_predict_delta.py` train/evaluate
a model that predicts ΔpIC50 directly rather than through the H1 route.

## Reproducing the H3 selectivity pipeline

`h3_selectivity/selectivity_builder.py` is a shared library (no CLI entry
point) imported by the scripts below — run these directly, in this order:

```
cd h3_selectivity
python build_delta_pic50.py     # builds the mutant-minus-WT ΔpIC50 pairs
python coverage_report.py       # reports how much of the data the pairing covers
python mapping_sensitivity.py   # checks sensitivity to the genotype->class mapping
python join_split_report.py     # reports how the pairs land across train/val/test
```

`data_checks/` holds additional one-off validation scripts (`similarity_audit.py`
needs `rdkit`, optional). `DECISIONS.md` is a dated historical decision log —
left as-is, including an old folder name it references.

## M0-M3 baseline ladder

`m0_baseline/`, `m1_baseline/`, `fingerprint_model.py` (M2), and
`m3_class_aware/` implement a ladder of increasingly expressive architectures
(trivial mean -> per-genotype ridge -> shared MLP -> shared MLP + class
one-hot). **These are currently verified only against synthetic fixtures**
(each baseline folder has a `make_synthetic_fixture.py` that builds a
fake dataset with the same shape as the real one) **and have not yet been
run on the real dataset.** See each folder's own README for exact commands.

## batch2_curation_tools

Validates the genotype-to-Robichaux-class catalog and checks comparability
rules. Pure Python stdlib, no extra deps. Has its own tests:

```
cd batch2_curation_tools/task1_catalog_validator
python -m unittest test_catalog_validator -v
cd ../task2_comparability_rules
python -m unittest test_comparability -v
```

See `batch2_curation_tools/README.md` for details.

## Known gotchas

- On a Mac with conda, `python3` may resolve to a bare Homebrew install with
  none of the project's packages, while `python` resolves to the working
  conda environment — always check `which python` / `python -c "import numpy"`
  if something fails with `ModuleNotFoundError` that seems like it shouldn't happen.
- `mgn_eligible_fingerprints.npz` and `unimol_embeddings.npz` are gitignored
  and must be regenerated locally (see "Data you need before running
  anything" above) — they will not appear on a fresh clone.
