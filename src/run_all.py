"""
run_all.py
----------
Convenience entry point that executes the full reproducible analysis pipeline:
  1. Analysis 1: Counter-Strike 2 Fourier Spectral Analysis (`src/analysis_fourier.py`)
  2. Analysis 2: Elden Ring First-Order Linear ODE Decay (`src/analysis_ode.py`)

By default, runs against the frozen CSV snapshots in `data/` so all numbers and
figures are 100% reproducible. Pass `--refetch` to download fresh SteamCharts
snapshots first (`src/fetch_data.py`).
"""

from __future__ import annotations

import argparse

import analysis_fourier
import analysis_ode
import fetch_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Steam Player Dynamics analyses.")
    parser.add_argument(
        "--refetch",
        action="store_true",
        help="Re-download fresh SteamCharts data before running analyses (overwrites frozen CSVs).",
    )
    args = parser.parse_args()

    if args.refetch:
        fetch_data.main()
        print()

    analysis_fourier.main()
    print()
    analysis_ode.main()


if __name__ == "__main__":
    main()
