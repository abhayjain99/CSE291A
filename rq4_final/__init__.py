"""
RQ4 Final: Hierarchical-only experiment with Second-Order Thinking metrics.

Focus: Does hierarchical coordination exhibit Second-Order Thinking?
- Task-following vs. opportunistic (autonomous) behavior
- Rescues from commander-assigned targets vs. nearest (autonomous) targets
"""

from rq4_final.experiment import run_rq4_final_experiment
from rq4_final.analysis import run_rq4_final_analysis

__all__ = ['run_rq4_final_experiment', 'run_rq4_final_analysis']
