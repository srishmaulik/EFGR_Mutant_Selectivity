"""
H1 results figure: held-out test MSE across all three takes, grouped by
condition (no class / random grouping / real class), so the report can show
the full arc in one picture -- noise swamps the effect (take 1), removing
noise alone isn't enough (take 2), a non-linear model finds it (take 3).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

take1 = json.load(open(HERE / "h1_comparison_results.json"))
take2 = json.load(open(HERE / "h1_within_doc_results.json"))
take3 = json.load(open(HERE / "h1_pca_mlp_results.json"))

conditions = ["No class", "Random grouping\n(control)", "Real class"]
takes = {
    "Take 1: linear,\nraw data": [
        take1["D_no_class_ridge"]["mse"],
        take1["C_random_grouping_ridge"]["mse"],
        take1["A_class_aware_ridge"]["mse"],
    ],
    "Take 2: linear,\nnoise removed": [
        take2["D2_no_class_within_doc"]["mse"],
        take2["C2_random_grouping_within_doc"]["mse"],
        take2["A2_class_aware_within_doc"]["mse"],
    ],
    "Take 3: non-linear,\nnoise removed": [
        take3["D3_no_class_pca_mlp"]["mse"],
        take3["C3_random_grouping_pca_mlp"]["mse"],
        take3["A3_class_aware_pca_mlp"]["mse"],
    ],
}

colors = {"No class": "#9ca3af", "Random grouping\n(control)": "#f59e0b", "Real class": "#2563eb"}

fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
n_takes = len(takes)
n_cond = len(conditions)
bar_w = 0.24
x = np.arange(n_takes)

for i, cond in enumerate(conditions):
    vals = [takes[t][i] for t in takes]
    offset = (i - (n_cond - 1) / 2) * bar_w
    bars = ax.bar(x + offset, vals, width=bar_w, label=cond, color=colors[cond],
                   edgecolor="white", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8, color="#374151")

ax.set_xticks(x)
ax.set_xticklabels(list(takes.keys()), fontsize=9)
ax.set_ylabel("Held-out test MSE (lower is better)", fontsize=10)
ax.set_title("H1: does the real mutation class improve potency prediction?",
              fontsize=12, fontweight="bold", pad=14)
ax.set_ylim(0, max(max(v) for v in takes.values()) * 1.18)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper right")
ax.axhline(1.3005, color="#9ca3af", linestyle=":", linewidth=1)
ax.text(x[-1] + 0.42, 1.3005, "test-set\nmean-only\nbaseline", fontsize=7.5,
         color="#6b7280", va="center")

fig.tight_layout()
out_path = HERE / "h1_results_comparison.png"
fig.savefig(out_path, bbox_inches="tight")
print(f"Saved {out_path}")
