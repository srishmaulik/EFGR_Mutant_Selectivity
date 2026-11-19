#!/usr/bin/env python3
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Ready-to-run training script; not executed during setup.")
    parser.add_argument("--data", default="../modeling_prep_mtl_20261108_204359")
    parser.add_argument("--splits", default="splits/split_assignments.csv")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    if args.final_test and not args.eval_only:
        raise SystemExit("--final-test is allowed only with --eval-only and a checkpoint; no retraining is permitted for final test.")
    if args.eval_only and not args.checkpoint:
        raise SystemExit("--eval-only requires --checkpoint")
    # Implementation intentionally deferred to later execution. It must: train on TRAIN only,
    # choose checkpoint by VAL only, and score TEST exactly once only under --eval-only --final-test.
    print("Training script scaffold is ready. This setup task does not train or evaluate real data.")


if __name__ == "__main__":
    main()
