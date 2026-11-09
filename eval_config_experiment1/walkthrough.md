# Experiment 1 Learning Walkthrough

## Split Trace

The split is compound-group based: every row with the same `compound_group_key` is assigned to exactly one split. This prevents the same molecule from appearing in both train and evaluation, even if it has WT, mutant, biochemical, cellular, IC50, Ki, or other task measurements.

Heavily measured train compound example: `CHEMBL:CHEMBL3353410`

Rows/tasks sampled from train:

| original index | retained position | measurement_key | task_key | split |
| --- | --- | --- | --- | --- |
| 6204 | 6204 | chembl37:15073016:IC50:1 | MUTANT\|L858R+T790M\|IC50\|cellular | train |
| 6205 | 6205 | chembl37:15073017:IC50:1 | MUTANT\|Ex19del\|IC50\|cellular | train |
| 6206 | 6206 | chembl37:15073018:IC50:1 | WT\|WT\|IC50\|cellular | train |
| 7021 | 7021 | chembl37:16444026:IC50:1 | MUTANT\|L858R+T790M\|IC50\|biochemical | train |
| 7040 | 7040 | chembl37:16444055:IC50:1 | WT\|WT\|IC50\|biochemical | train |

This compound hits many tasks, so moving it to evaluation would carry a large within-compound cluster out of training. The greedy split keeps many high-task-count or rare-task-supporting compounds in train to protect coverage.

Sparse train compound example: `CHEMBL:CHEMBL1009`

| original index | retained position | measurement_key | task_key | split |
| --- | --- | --- | --- | --- |
| 18 | 18 | chembl37:34051:IC50:1 | UNANNOTATED\|UNANNOTATED\|IC50\|biochemical | train |
| 4738 | 4738 | chembl37:7765934:IC50:1 | UNANNOTATED\|UNANNOTATED\|IC50\|cellular | train |

This sparse compound has only two retained rows. It still cannot cross splits: both rows stay in train because split assignment is by `compound_group_key`, not by measurement row.

## Label Example

Real TRAIN row: `chembl37:16444026:IC50:1`

- Original array index: `7021`
- Retained position: `7021`
- Task: `MUTANT|L858R+T790M|IC50|biochemical`
- value_nM: `7.0`
- stored pActivity: `8.154902`

The preparation output defines pActivity as `-log10(value_nM * 1e-9)`, so `-log10(7.0e-9) = 8.154902`. I did not find a data-package document that independently defines this new `pActivity` column; package-doc provenance for the column name is therefore `UNKNOWN`. The convention is verified against the prepared manifest values.

## Masked Loss Worked Example

Synthetic 3-row x 4-task target matrix:

```text
Y = [[1.0, NaN, NaN, NaN],
     [NaN, 3.0, NaN, NaN],
     [2.0, NaN, NaN, 4.0]]

M = [[1, 0, 0, 0],
     [0, 1, 0, 0],
     [1, 0, 0, 1]]

pred = [[2.0, 9.0, 9.0, 9.0],
        [9.0, 1.0, 9.0, 9.0],
        [1.0, 9.0, 9.0, 5.0]]
```

Observed residuals:

- Task 0: rows 0 and 2, residuals `1.0` and `-1.0`, squared errors `1` and `1`, mean `1.0`
- Task 1: row 1, residual `-2.0`, squared error `4`, mean `4.0`
- Task 2: no observed entries, ignored
- Task 3: row 2, residual `1.0`, squared error `1`, mean `1.0`

Per-task-normalized masked loss = `(1.0 + 4.0 + 1.0) / 3 = 2.0`.

Why `Y * M` fails: `NaN * 0 = NaN`, so multiplying targets by the mask leaves NaNs in masked positions. The safe implementation first replaces masked targets with zero using `where(mask, Y, 0)`, then masks residuals with `where(mask, pred - Y_safe, 0)` before squaring.

## Index Map Worked Example

Real TRAIN row:

| field | value |
| --- | --- |
| original array index | `7021` |
| retained position | `7021` |
| split | `train` |
| task | `MUTANT|L858R+T790M|IC50|biochemical` |
| measurement_key | `chembl37:16444026:IC50:1` |

The explicit mapping is recovered from the AMBIGUOUS_PANEL drop mask. Original indices are not assumed to equal retained positions in general; they happen to match here because this row occurs before the dropped rows in the retained-order map.

No test-row target values, predictions, or performance are shown in this walkthrough.
