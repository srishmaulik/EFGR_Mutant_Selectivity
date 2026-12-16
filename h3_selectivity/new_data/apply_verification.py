from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def filter_verified(input_path: Path, output_path: Path) -> None:
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    if "verification_status" not in df.columns:
        raise ValueError(f"{input_path} has no verification_status column")
    out = df[df["verification_status"].eq("VERIFIED")].copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter generated new-data rows/pairs to VERIFIED records.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    filter_verified(args.input, args.output)


if __name__ == "__main__":
    main()
