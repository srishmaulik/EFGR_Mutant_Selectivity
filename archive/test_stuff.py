import pandas as pd

primary_pairs = pd.read_csv("modeling_prep_v3/modeling_pairs_primary.csv")

train = primary_pairs[primary_pairs["split"] == 'train']
print(train['genotype'].value_counts(dropna=False))
