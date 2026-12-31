"""Command-line entry point: python -m peripheral_neuropathy.cli"""

from __future__ import annotations

import argparse

from .pipeline import run_experiment, summarise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the synthetic NCS classifier and write results.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-patients", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    results = run_experiment(seed=args.seed, n_patients=args.n_patients,
                             epochs=args.epochs, output_dir=args.output_dir,
                             make_plots=not args.no_plots)
    print(summarise(results))


if __name__ == "__main__":
    main()
