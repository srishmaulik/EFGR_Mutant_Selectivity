"""
H1 final comparison figure: test MSE for real class (A) vs. random-grouping
control (C) vs. no class (D), across the three architectures in Table 1 of
the report, all evaluated on the final, class-balanced, leakage-aware split
(with the WT class-delta fix applied where relevant). This is the "Take 6"
headline result -- complements plot_h1_results.py, which shows the PCA-only
arc across takes 1-4.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

pca = json.load(open(HERE / "h1_pca_mlp_results.json"))
embed = json.load(open(HERE / "h1_embed_mlp_results.json"))
unimol = json.load(open(HERE / "h1_unimol_mlp_results.json"))

conditions = ["No class", "Random grouping\n(control)", "Real class"]
colors = {"No class": "#9ca3af", "Random grouping\n(control)": "#f59e0b", "Real class": "#2563eb"}

groups = {
    "PCA(50) + MLP": {
        "No class": (pca["D_no_class_pca_mlp_assay"]["mse_mean"], pca["D_no_class_pca_mlp_assay"]["mse_std"]),
        "Random grouping\n(control)": (pca["C_random_grouping_pca_mlp_assay"]["mse_mean"], pca["C_random_grouping_pca_mlp_assay"]["mse_std"]),
        "Real class": (pca["A_class_aware_pca_mlp_assay"]["mse_mean"], pca["A_class_aware_pca_mlp_assay"]["mse_std"]),
    },
    "Fingerprint encoder\n+ gated head": {
        "No class": (embed["D_no_class_embed_mlp"]["mse_mean"], embed["D_no_class_embed_mlp"]["mse_std"]),
        "Random grouping\n(control)": (embed["C_random_grouping_embed_mlp"]["mse_mean"], embed["C_random_grouping_embed_mlp"]["mse_std"]),
        "Real class": (embed["A_class_aware_embed_mlp"]["mse_mean"], embed["A_class_aware_embed_mlp"]["mse_std"]),
    },
    "Uni-Mol embedding\n+ gated head": {
        "No class": (unimol["D_no_class_unimol_mlp"]["mse_mean"], unimol["D_no_class_unimol_mlp"]["mse_std"]),
        "Random grouping\n(control)": (unimol["C_random_grouping_unimol_mlp"]["mse_mean"], unimol["C_random_grouping_unimol_mlp"]["mse_std"]),
        "Real class": (unimol["A_class_aware_unimol_mlp"]["mse_mean"], unimol["A_class_aware_unimol_mlp"]["mse_std"]),
    },
}

group_names = list(groups.keys())
n_groups = len(group_names)
n_cond = len(conditions)
bar_w = 0.24
x = np.arange(n_groups)

fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)

for i, cond in enumerate(conditions):
    vals = [groups[g][cond][0] for g in group_names]
    errvals = [groups[g][cond][1] for g in group_names]
    offset = (i - (n_cond - 1) / 2) * bar_w
    bars = ax.bar(x + offset, vals, width=bar_w, yerr=errvals, capsize=3,
                   label=cond, color=colors[cond], edgecolor="white", linewidth=0.5,
                   error_kw={"elinewidth": 1, "ecolor": "#374151"})
    for b, v, e in zip(bars, vals, errvals):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.015, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8, color="#374151")

ax.set_xticks(x)
ax.set_xticklabels(group_names, fontsize=9.5)
ax.set_ylabel("Held-out test MSE (lower is better)", fontsize=10)
ax.set_title("H1 final result: real class vs. controls, by architecture\n(class-balanced, leakage-aware split; WT class-delta frozen where used)",
              fontsize=11, fontweight="bold", pad=12)
ax.set_ylim(0, max(v[0] + v[1] for g in groups.values() for v in g.values()) * 1.18)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper right")

fig.tight_layout()
out_path = HERE / "h1_final_architecture_comparison.png"
fig.savefig(out_path, bbox_inches="tight")
print(f"Saved {out_path}")
