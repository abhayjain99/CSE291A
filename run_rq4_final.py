#!/usr/bin/env python3
"""
RQ4 Final: Hierarchical-only experiment with Second-Order Thinking metrics.

Usage:
  python run_rq4_final.py              # Run experiment (5 seeds)
  python run_rq4_final.py --seeds 10    # Run with 10 seeds
  python run_rq4_final.py --visualize    # Generate plots from existing results
  python run_rq4_final.py --save-frames # Save trap scenario frames
  python run_rq4_final.py --log-file out_rq4_final.log  # Save step-by-step logs (first seed)
  python run_rq4_final.py --results-dir results  # Custom results directory
"""

import argparse
import os
import sys

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rq4_final.experiment import run_rq4_final_experiment
from rq4_final.analysis import run_rq4_final_analysis


def main():
    parser = argparse.ArgumentParser(
        description='RQ4 Final: Hierarchical-only with Second-Order Thinking metrics'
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
        help='Generate plots from existing rq4_final_results.json',
    )
    parser.add_argument(
        '--save-frames',
        action='store_true',
        help='Save trap scenario frames (steps 9, 10, 11, 20)',
    )
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results',
        help='Directory for results and plots (default: results)',
    )
    parser.add_argument(
        '--log-file',
        type=str,
        default=None,
        metavar='PATH',
        help='Save step-by-step logs for first seed to file (like out_visual.log)',
    )
    args = parser.parse_args()

    results_path = os.path.join(args.results_dir, 'rq4_final_results.json')
    plots_dir = os.path.join(args.results_dir, 'plots')

    if args.visualize:
        run_rq4_final_analysis(results_path, plots_dir)
    else:
        run_rq4_final_experiment(
            num_seeds=args.seeds,
            results_dir=args.results_dir,
            save_frames=args.save_frames,
            log_file=args.log_file,
        )
        run_rq4_final_analysis(results_path, plots_dir)


if __name__ == '__main__':
    main()
