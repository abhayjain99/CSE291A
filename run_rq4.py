#!/usr/bin/env python3
"""
RQ4: Strategic Horizon Analysis — Standalone runner.
Independent of RQ1–RQ3. Compares Global vs Local Efficiency in trap scenarios.

Usage:
    python run_rq4.py                    # Run experiment + generate plot
    python run_rq4.py --seeds 3         # Use 3 seeds per condition
    python run_rq4.py --save-frames     # Also save trap scenario frames
    python run_rq4.py --visualize       # Only regenerate plots from existing results
"""

import argparse
import os
import sys

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(
        description='RQ4: Strategic Horizon Analysis — Global vs Local Efficiency'
    )
    parser.add_argument(
        '--seeds',
        type=int,
        default=5,
        help='Number of seeds per condition (default: 5)',
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Only generate plots from existing rq4_results.json',
    )
    parser.add_argument(
        '--save-frames',
        action='store_true',
        help='Save trap scenario frames at key steps (9, 10, 11, 20, final)',
    )
    parser.add_argument(
        '--results-dir',
        default='results',
        help='Directory for results and plots (default: results)',
    )
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    plots_dir = os.path.join(args.results_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    if args.visualize:
        from rq4.analysis import run_rq4_analysis
        results_path = os.path.join(args.results_dir, 'rq4_results.json')
        if not os.path.exists(results_path):
            print(f"Error: {results_path} not found. Run experiment first.")
            sys.exit(1)
        run_rq4_analysis(results_path, plots_dir)
    else:
        from rq4.experiment import run_rq4_experiment
        from rq4.analysis import run_rq4_analysis

        print("=" * 60)
        print("RQ4: Strategic Horizon Analysis")
        print("Comparing Hierarchical (Global) vs Decentralized (Local)")
        print("=" * 60)

        results_path = run_rq4_experiment(
            num_seeds=args.seeds,
            results_dir=args.results_dir,
            save_frames=args.save_frames,
        )
        run_rq4_analysis(results_path, plots_dir)

        print("\n" + "=" * 60)
        print("RQ4 complete.")
        print(f"Results: {results_path}")
        print(f"Plots: {plots_dir}")
        print("=" * 60)


if __name__ == '__main__':
    main()
