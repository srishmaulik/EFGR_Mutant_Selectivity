# EGFR Mutant-Selectivity — repo layout

**Active (what the project actually uses):**

- `Data/` — raw source data
- `dataset/` — the real dataset currently in use (`measurements_genotype_named.csv`), plus the fingerprinting script
- `egfr_clean/` — the genotype-to-Robichaux-class mapping (`genotype_to_class.csv`) used by H3
- `h1_real_data/` — the document-grouped, compound-leakage-aware, class-balanced train/val/test split, the genotype class mapping, and all H1 (class-sharing) model training/evaluation/plotting scripts
- `h3_selectivity/` — the mutant-minus-WT selectivity (ΔpIC50) dataset builder, its checks, and the direct-delta training/scoring scripts
- `batch2_curation_tools/` — the genotype-to-Robichaux-class catalog validator and comparability engine
- `m0_baseline/`, `m1_baseline/`, `m3_class_aware/` — the M0 (mean), M1 (per-genotype ridge), and M3 (class-aware shared model) baselines (the M0--M3 ladder; built and verified on synthetic fixtures, not yet run on the real dataset)
- `fingerprint_model.py` — M2's training script (shared MLP, no class input)
- `baseline.py` / `baseline_results.txt` — Srish's early ΔpIC50 (selectivity) baseline

See the "CS230 Project Plan" doc for the current task list and 3-day plan.
