# EGFR Mutant-Selectivity — repo layout

**Active (what the project actually uses right now):**

- `Data/` — raw source data
- `modeling_prep_mtl_20261108_204359 2/` — the real dataset currently in use (`measurements_genotype_named.csv`), plus the fingerprinting script
- `h1_real_data/` — the document-grouped train/val/test split + genotype class mapping built on top of that dataset, for the H1 (class-sharing) experiment
- `batch2_curation_tools/` — the genotype-to-Robichaux-class catalog validator and comparability engine
- `m0_baseline/`, `m1_baseline/`, `m3_class_aware/` — the M0 (mean), M1 (per-genotype ridge), and M3 (class-aware shared model) baselines
- `fingerpprint_model.py` — M2's training script (shared MLP, no class input)
- `baseline.py` / `baseline_results.txt` — Srish's early ΔpIC50 (selectivity) baseline

**`archive/`** — earlier exploration and superseded work, kept for reference but not part of the current pipeline: old cohort-audit outputs, the frozen 135-task split and its evaluation setup (superseded once we moved to the document-grouped real-data split), inventory/integration review runs, and a few loose utility/scratch files. Nothing in here is imported by the active code above.

See the "CS230 Project Plan" doc for the current task list and 3-day plan.
