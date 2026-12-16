"""Writes the tuning report: regime labels, verdicts and leaderboard tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


THRESH = 0.015


def regime(train_mse, val_mse):
    r = float(train_mse / val_mse) if val_mse else float("nan")
    if r < 0.5:
        label = "OVERFIT"
    elif r <= 0.8:
        label = "BALANCED"
    else:
        label = "UNDERFIT"
    return r, label


def jaggedness(val_mae):
    vals = np.asarray(val_mae, dtype=float)
    if len(vals) < 2:
        return 0.0
    return float(np.median(np.abs(np.diff(vals))))


def mean_se(vals):
    vals = np.asarray(vals, dtype=float)
    se = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return float(vals.mean()), se


def verdict(candidate, incumbent, seed_maes_candidate=None, seed_maes_incumbent=None, noninferiority=False):
    m = float(candidate["M"])
    inc = float(incumbent["M"])
    mse = float(candidate.get("val_mse", np.nan))
    inc_mse = float(incumbent.get("val_mse", np.nan))
    if noninferiority and m <= inc + 0.01:
        return "IMPROVED"
    if m >= inc + THRESH:
        return "WORSE"
    if m <= inc - THRESH:
        better = True
        if seed_maes_candidate is not None and seed_maes_incumbent is not None:
            better = int(np.sum(np.asarray(seed_maes_candidate) < np.asarray(seed_maes_incumbent))) >= 2
        if better and (not np.isfinite(mse) or not np.isfinite(inc_mse) or mse <= inc_mse + 0.02):
            return "IMPROVED"
        if better:
            return "MIXED"
    if m < inc and np.isfinite(mse) and np.isfinite(inc_mse) and mse > inc_mse + 0.02:
        return "MIXED"
    return "NEUTRAL"


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True))


def update_outputs(report_dir, ledger_rows, run_sections):
    report_dir.mkdir(parents=True, exist_ok=True)
    ledger = pd.DataFrame(ledger_rows)
    ledger.to_csv(report_dir / "ledger.csv", index=False)
    if len(ledger):
        board = ledger.sort_values(["M", "run_id"])
        cols = ["run_id", "encoder", "M", "SE", "val_mse", "pearson", "WT_mae", "unseen_mae", "r", "J", "verdict"]
        existing = [c for c in cols if c in board.columns]
        lines = ["| " + " | ".join(existing) + " |",
                 "| " + " | ".join(["---"] * len(existing)) + " |"]
        for _, row in board[existing].iterrows():
            lines.append("| " + " | ".join(str(row[c]) for c in existing) + " |")
        md = "\n".join(lines)
    else:
        md = "no runs"
    (report_dir / "leaderboard.md").write_text(md + "\n")
    text = ["# H1 tuning report", "", "## Leaderboard", "", md, ""]
    text.extend(run_sections)
    (report_dir / "h1_tuning_report.md").write_text("\n".join(text) + "\n")
