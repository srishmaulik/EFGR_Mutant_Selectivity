import sys
import pandas as pd
import math
import numpy as np

primary_pairs = pd.read_csv("modeling_prep_v3/modeling_pairs_primary.csv")
print(primary_pairs.shape)
print(primary_pairs["split"].value_counts()) #number of pairs in each train-test-validation split
print([c for c in primary_pairs.columns if "delta" in c.lower() or "pchembl" in c.lower()])

avg_training_delta_score = primary_pairs[primary_pairs["split"] == 'train']["delta_pchembl"].mean()
print(f"{avg_training_delta_score} is the average training delta score")

mean_abs_error = np.abs(primary_pairs[primary_pairs["split"] == "val"]["delta_pchembl"]-avg_training_delta_score).mean()
print(f"{mean_abs_error} is the validation mean absolute error")

rmse = np.sqrt(((primary_pairs[primary_pairs["split"] == "val"]["delta_pchembl"]-avg_training_delta_score)**2).mean())
print(f"{rmse} is the validation root mean squared error")



with open("baseline_results.txt", "w") as f:
    f.write(f"Average training delta score: {avg_training_delta_score}\n")
    f.write(f"Validation mean absolute error: {mean_abs_error}\n")
    f.write(f"Validation root mean squared error: {rmse}\n")
    f.write("Predictor: training mean; target: delta_pchembl\n")
    f.write("Split counts: train=1176, val=71, test=70; test not evaluated\n")