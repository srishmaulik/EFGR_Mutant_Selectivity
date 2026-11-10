# Existing Pipeline Notes

existing .venv used read-only; rdkit, numpy, and pandas import successfully; no packages installed

The existing scripts were read as text only. They were never executed, imported, modified, moved, or deleted.

## fingerprint.py

Read only. It was not executed or imported.

Actual observed convention: reads `modeling_prep_v3/modeling_pairs_primary.csv`; uses train and val rows only; builds Morgan fingerprints with `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)`; stores arrays as `np.int8`; writes `fingerprint_matrix.npy` and `fingerprint_matrix_val.npy` in the current working directory.

Key write statements found:
- line 39: `with open("fingerprint_matrix.npy", "wb") as f:`
- line 40: `np.save(f, fp_matrix) #save fingerprint matrix to file`
- line 42: `with open("fingerprint_matrix_val.npy", "wb") as f:`
- line 43: `np.save(f, fp_matrix_val) #save validation fingerprint matrix to file`

## one_hot_encoder.py

Read only. It was not executed or imported.

Actual observed convention: reads `modeling_prep_v3/modeling_pairs_primary.csv`; fits `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` on train genotypes only; transforms val genotypes, so unseen genotypes become all-zero rows; combines fingerprints with one-hot genotypes; writes `train_genotype_onehot.npy`, `val_genotype_onehot.npy`, `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy` in the current working directory.

Key write statements found:
- line 17: `np.save("train_genotype_onehot.npy", encoded_genes)`
- line 18: `np.save("val_genotype_onehot.npy", encoded_val_genes)`
- line 39: `np.save("X_train.npy", X_train)`
- line 40: `np.save("y_train.npy", y_train)`
- line 41: `np.save("X_val.npy", X_val)`
- line 42: `np.save("y_val.npy", y_val)`

## baseline.py

Read only. It was not executed or imported.

Actual observed convention: reads `modeling_prep_v3/modeling_pairs_primary.csv`; computes train-mean `delta_pchembl`; scores validation MAE/RMSE only; writes `baseline_results.txt` in the current working directory.

Key write statements found:
- line 22: `with open("baseline_results.txt", "w") as f:`
- line 23: `f.write(f"Average training delta score: {avg_training_delta_score}\n")`
- line 24: `f.write(f"Validation mean absolute error: {mean_abs_error}\n")`
- line 25: `f.write(f"Validation root mean squared error: {rmse}\n")`
- line 26: `f.write("Predictor: training mean; target: delta_pchembl\n")`
- line 27: `f.write("Split counts: train=1176, val=71, test=70; test not evaluated\n")`
