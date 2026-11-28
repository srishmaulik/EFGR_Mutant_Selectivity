# H1 embed-MLP + delta-training (Srish's H3 architecture, ported to H1)

What this adds on top of the original `train_h1_pca_mlp.py` (take-4):
instead of PCA(50) + a small MLP, the fingerprint goes through a learned
encoder (same architecture as `h3_selectivity/models/nn_models.py`'s
`DeepMorganPhyschemEncoder` + `GatedHeadMLP`, arm="class_delta"), retrained
here on H1's own leakage-aware split and rule-based class map.

**Why it's a from-scratch numpy port, not his torch code directly:** this
was built in an environment with no `torch`, no `rdkit`, and no network
access to install them. So the architecture (encoder + gated class head +
per-genotype delta embedding) is hand-implemented in plain numpy, extending
the existing Adam-trained MLP style already used elsewhere in this repo.
One real gap from this: **the physchem branch (7 RDKit molecular
descriptors) is missing** — only the 2048-bit Morgan fingerprint branch is
used. Whoever has torch+rdkit available should either re-add that branch,
or export the (N,7) physchem array so it can be joined in. The gradient
check (`grad_check.py`) numerically verifies the numpy backward pass is
correct independent of this gap.

## Files

- `nn_models_np.py` — the model itself: `EncoderGatedMLP` (encoder + gated
  head + per-genotype delta embedding), `AdamState` (generic Adam), and
  `forward_delta`/`backward_delta`/`fine_tune_on_deltas` for training
  directly on mutant-minus-WT deltas (shared-encoder, two forward passes
  per step, gradients from both add since weights are shared).
- `grad_check.py` — numerical gradient check against finite differences.
  Run this after any change to `nn_models_np.py`'s forward/backward.
- `train_h1_embed_mlp.py` — trains/evaluates the embed-MLP on H1 alone
  (conditions A: real class, C: random-grouping control, D: no class),
  5-seed ensembles, directly comparable to `h1_pca_mlp_results.json`.
- `sweep_h1_embed_mlp.py` — small hyperparameter search (encoder width,
  dropout, lr, lam) on val MSE only, then re-runs the full A/C/D ensemble
  with the winner. Writes `h1_embed_mlp_results.json`.
- `score_h3_predict_delta.py` — baseline: scores the H1-trained model's
  *inferred* delta (mutant pred minus WT pred, no delta training) against
  Srish's `h3_val/test_unpivoted_exact.csv` pairs. Writes
  `h3_predict_delta_sanity_check.json`.
- `train_delta_direct.py` — fine-tunes the H1-pretrained model directly on
  paired delta loss (from `delta_pic50_pairs_v2.csv`), and compares
  before/after against the inference-only baseline above. Writes
  `delta_direct_training_results.json`.

## Results so far

| | take-4 (PCA+MLP) | embed-MLP (tuned) |
|---|---|---|
| A: real class | MSE 1.369 | **MSE 1.230** |
| C: random class | MSE 1.403 | MSE 1.297 |
| D: no class | MSE 1.526 | MSE 1.412 |

Delta prediction (mutant-minus-WT), test set: Pearson 0.72 (infer-only) ->
**0.77 (trained directly on delta)**; val set: Pearson 0.65 -> **0.68**.
Training on the delta directly also closed most of the val/test gap the
inference-only approach had.

## Known limitations (see individual scripts' docstrings for more)

- No physchem features (rdkit unavailable here).
- Delta training used only "usable_exact" (non-censored) pairs from
  `delta_pic50_pairs_v2.csv` — ~1,100 training pairs, not a lot.
- Pairs/rows are only usable if the molecule's fingerprint could be found
  in H1's own table (via `measurement_key`/inchikey) — no fresh fingerprint
  computation is possible without rdkit.
- Val/test document assignment reuses Srish's own
  `h3_val/test_unpivoted_exact.csv` splits. This does **not** resolve the
  earlier H1/H3 train-row-overlap question (set aside separately) — it's
  just reusing whatever split was already agreed as "the test set" for
  evaluation purposes here.
