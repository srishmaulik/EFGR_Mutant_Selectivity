from rdkit import Chem
from rdkit.Chem import AllChem
import pandas as pd
import sys
import numpy as np 
from rdkit.Chem import rdFingerprintGenerator

primary_pairs = pd.read_csv("modeling_prep_v3/modeling_pairs_primary.csv")

train = primary_pairs[primary_pairs["split"] == "train"]
validation = primary_pairs[primary_pairs["split"] == "val"]

fp_matrix = np.zeros((len(train), 2048), dtype=np.int8) #initialize empty fingerprint matrix
fp_matrix_val = np.zeros((len(validation), 2048), dtype=np.int8) #initialize empty fingerprint matrix for validation set

for i in range(len(train)):
    row = train.iloc[i]

    mol = Chem.MolFromSmiles(row["canonical_smiles"]) # make molecule
    if mol is None:
        raise ValueError(f"Invalid SMILES at row {row.name}")
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048) #morgan fingerprint generator
    fingerprint_array = fpgen.GetFingerprintAsNumPy(mol) #numpy array of bit vecotr
    fp_matrix[i] = fingerprint_array #add to matrix

for i in range(len(validation)):
    row = validation.iloc[i]

    mol = Chem.MolFromSmiles(row["canonical_smiles"]) # make molecule
    if mol is None:
        raise ValueError(f"Invalid SMILES at row {row.name}")
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048) #morgan fingerprint generator
    fingerprint_array = fpgen.GetFingerprintAsNumPy(mol) #numpy array of bit vecotr
    fp_matrix_val[i] = fingerprint_array #add to matrix

print(fp_matrix.shape)
print(fp_matrix_val.shape)

with open("fingerprint_matrix.npy", "wb") as f:
    np.save(f, fp_matrix) #save fingerprint matrix to file

with open("fingerprint_matrix_val.npy", "wb") as f:
    np.save(f, fp_matrix_val) #save validation fingerprint matrix to file

   


