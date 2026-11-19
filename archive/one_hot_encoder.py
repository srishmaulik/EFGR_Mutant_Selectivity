from sklearn.preprocessing import OneHotEncoder
import pandas as pd
import numpy as np

primary_pairs = pd.read_csv("modeling_prep_v3/modeling_pairs_primary.csv")

train = primary_pairs[primary_pairs["split"] == 'train']
val = primary_pairs[primary_pairs["split"] == 'val']

print(train['genotype'].value_counts(dropna=False))

one_hot_encoder = OneHotEncoder(sparse_output = False, handle_unknown = "ignore")

encoded_genes = one_hot_encoder.fit_transform(train[["genotype"]])
encoded_val_genes = one_hot_encoder.transform(val[["genotype"]])

np.save("train_genotype_onehot.npy", encoded_genes)
np.save("val_genotype_onehot.npy", encoded_val_genes)

fingerprints = np.load("fingerprint_matrix.npy", allow_pickle=False)
assert fingerprints.shape[0] == encoded_genes.shape[0] == len(train) #Number of rows in fingerprint matrix and one-hot encoded genes must match

fingerprints_val = np.load("fingerprint_matrix_val.npy", allow_pickle=False)
assert fingerprints_val.shape[0] == encoded_val_genes.shape[0] == len(val) #Number of rows in fingerprint matrix and one-hot encoded genes must match

X_train = np.hstack((fingerprints, encoded_genes)) 
y_train = train["delta_pchembl"].to_numpy()

X_val = np.hstack((fingerprints_val, encoded_val_genes))
y_val = val["delta_pchembl"].to_numpy()

print(X_val.shape)
print(y_val.shape)

unknown = ~val["genotype"].isin(one_hot_encoder.categories_[0])
print("Unseen validation genotypes:")
print(val.loc[unknown, "genotype"].value_counts(dropna=False))

np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)
np.save("X_val.npy", X_val)
np.save("y_val.npy", y_val)

print(X_train.shape)
print(y_train.shape)
print(X_val.shape)
print(y_val.shape)
