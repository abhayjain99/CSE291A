"""
RQ4 Final Analysis: Second-Order Thinking metrics visualization.

Generates plots for:
- Task-following ratio (commander-directed vs. autonomous actions)
- Rescue breakdown (task-assigned vs. opportunistic)
- Survivor rate (hierarchical-only)
"""

import json
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def run_rq4_final_analysis(
    results_path: str,
    plots_dir: str,
) -> Optional[str]:
    """
    Generate RQ4 Final plots from rq4_final_results.json.
    Returns path to generated plot, or None if results file not found.
    """
    if not os.path.exists(results_path):
        print(f"RQ4 Final analysis: {results_path} not found. Run experiment first.")
        return None

    with open(results_path) as f:
        results = json.load(f)

    conditions = results.get('conditions', {})
    if not conditions:
        print("RQ4 Final analysis: No conditions in results.")
        return None

    os.makedirs(plots_dir, exist_ok=True)
    out_paths = []

    h = conditions.get('hierarchical', {})
    if not h:
        print("RQ4 Final analysis: No hierarchical condition.")
        return None

    # 1. Second-Order Thinking: Task-following vs Autonomous
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Task-following ratio
    ax1 = axes[0]
    mean_tf = h.get('task_following_ratio_mean', 0)
    std_tf = h.get('task_following_ratio_std', 0)
    bars = ax1.bar(
        ['Task-following\n(Commander-directed)', 'Autonomous\n(Opportunistic)'],
        [mean_tf, 1 - mean_tf],
        color=['#3498db', '#e74c3c'],
        edgecolor='black',
        linewidth=1.2,
    )
    ax1.set_ylabel('Fraction of goal-directed actions', fontsize=11)
    ax1.set_title('Task-Following vs. Autonomous Behavior', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 1.1)
    ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax1.grid(axis='y', alpha=0.3)
    for bar in bars:
        hgt = bar.get_height()
        ax1.annotate(f'{hgt:.2%}', xy=(bar.get_x() + bar.get_width() / 2, hgt),
                     xytext=(0, 5), textcoords='offset points', ha='center', va='bottom',
                     fontsize=10, fontweight='bold')
    ax1.annotate(f'Task-following ratio: {mean_tf:.2%} ± {std_tf:.2%}',
                 xy=(0.5, -0.15), xycoords='axes fraction', ha='center', fontsize=9)

    # Right: Rescue breakdown (task-assigned vs opportunistic)
    ax2 = axes[1]
    task_rescues = h.get('task_related_rescues_mean', 0)
    auto_rescues = h.get('autonomous_rescues_mean', 0)
    total = task_rescues + auto_rescues
    if total > 0:
        task_pct = task_rescues / total
        auto_pct = auto_rescues / total
    else:
        task_pct = auto_pct = 0
    bars2 = ax2.bar(
        ['Commander-assigned\ntargets', 'Opportunistic\n(nearest)'],
        [task_rescues, auto_rescues],
        color=['#2ecc71', '#f39c12'],
        edgecolor='black',
        linewidth=1.2,
    )
    ax2.set_ylabel('Mean rescues (over seeds)', fontsize=11)
    ax2.set_title('Rescues: Commander-Assigned vs. Opportunistic', fontsize=12, fontweight='bold')
    ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax2.grid(axis='y', alpha=0.3)
    for bar in bars2:
        hgt = bar.get_height()
        ax2.annotate(f'{hgt:.1f}', xy=(bar.get_x() + bar.get_width() / 2, hgt),
                     xytext=(0, 5), textcoords='offset points', ha='center', va='bottom',
                     fontsize=10, fontweight='bold')

    fig.suptitle(
        'RQ4 Final: Second-Order Thinking in Hierarchical Coordination (Trap Scenario)',
        fontsize=14,
        fontweight='bold',
        y=1.02,
    )
    plt.tight_layout()
    p1 = os.path.join(plots_dir, 'rq4_final_second_order_thinking.png')
    fig.savefig(p1, dpi=150, bbox_inches='tight')
    plt.close(fig)
    out_paths.append(p1)

    # 2. Survivor rate (single-condition summary)
    fig2, ax = plt.subplots(figsize=(6, 5))
    sr_mean = h.get('survivor_rate_mean', 0)
    sr_std = h.get('survivor_rate_std', 0)
    ax.bar(
        ['Hierarchical\n(Global/Strategic)'],
        [sr_mean],
        yerr=[sr_std],
        capsize=8,
        color='#3498db',
        edgecolor='black',
        linewidth=1.2,
    )
    ax.set_ylabel('Survivor Rate', fontsize=12)
    ax.set_title('RQ4 Final: Hierarchical Survivor Rate (Trap Scenario)', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax.grid(axis='y', alpha=0.3)
    ax.annotate(f'{sr_mean:.2%} ± {sr_std:.2%}', xy=(0, sr_mean), xytext=(0, sr_mean + 0.05),
                ha='center', fontsize=11, fontweight='bold')
    plt.tight_layout()
    p2 = os.path.join(plots_dir, 'rq4_final_survivor_rate.png')
    fig2.savefig(p2, dpi=150, bbox_inches='tight')
    plt.close(fig2)
    out_paths.append(p2)

    print(f"RQ4 Final plots saved to {plots_dir}")
    return p1 if out_paths else None
