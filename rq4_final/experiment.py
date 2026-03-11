"""
RQ4 Final Experiment: Hierarchical-only with Second-Order Thinking instrumentation.

Runs only the hierarchical condition in the trap scenario. Instruments each step
to measure:
- Task-following vs. autonomous behavior (agents following commander vs. acting greedily)
- Rescues from commander-assigned targets vs. opportunistic (nearest) rescues

Does NOT modify controller, agents, or env. Uses step-by-step execution and
pre-step agent state capture to infer task vs. autonomous actions.
"""

import copy
import io
import json
import os
import sys
from contextlib import redirect_stdout, nullcontext
from typing import Dict, List, Any, Tuple, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import numpy as np

from controller import SimulationController
from metrics import compute_final_metrics


# Action types that advance toward a goal (move, rescue, extinguish)
GOAL_ACTIONS = frozenset({'move', 'rescue', 'extinguish'})


def _capture_agent_task_state(ctrl: SimulationController) -> Dict[str, bool]:
    """
    Capture, for each medic/firefighter, whether they have an active commander task.
    State is captured BEFORE the step so we can correlate with actions taken.
    """
    state = {}
    for aid, agent in ctrl.field_agents.items():
        if agent.agent_type not in ('medic', 'firefighter'):
            continue
        state[aid] = agent.current_task is not None
    return state


def _run_single_seed_instrumented(
    config: dict,
    max_steps: int,
    verbose: bool = False,
    log_file: Optional[str] = None,
) -> Tuple[Dict[str, Any], SimulationController]:
    """
    Run one hierarchical simulation step-by-step, capturing Second-Order Thinking metrics.
    Returns (metrics_dict, controller).
    """
    ctrl = SimulationController(config)
    ctrl.setup()

    assert ctrl.mode == 'hierarchical', "RQ4 Final runs only hierarchical"
    assert ctrl.commander is not None, "Hierarchical requires commander"

    task_following_count = 0
    autonomous_count = 0
    task_related_rescues = 0
    autonomous_rescues = 0
    total_goal_actions = 0  # move + rescue + extinguish by medics/firefighters

    medic_firefighter_ids = [
        aid for aid, a in ctrl.field_agents.items()
        if a.agent_type in ('medic', 'firefighter')
    ]

    def run_one_step():
        pre_state = _capture_agent_task_state(ctrl)
        step_data = ctrl.run_step()
        return pre_state, step_data

    # Choose stdout context: log file, verbose (stdout), or suppressed
    if log_file:
        f = open(log_file, 'w')
        f.write(
            f"{'='*60}\n"
            f"RQ4 Final: Hierarchical trap scenario (seed {config.get('seed')})\n"
            f"{'='*60}\n\n"
        )
        f.flush()
        outer_ctx = redirect_stdout(f)
    elif verbose:
        outer_ctx = nullcontext()
        f = None
    else:
        outer_ctx = redirect_stdout(io.StringIO())
        f = None

    try:
        with outer_ctx:
            for _ in range(max_steps):
                pre_state, step_data = run_one_step()

                for aid in medic_firefighter_ids:
                    if aid not in step_data['actions']:
                        continue
                    action_type = step_data['actions'].get(aid, 'noop')
                    if action_type not in GOAL_ACTIONS:
                        continue

                    had_task = pre_state.get(aid, False)
                    total_goal_actions += 1

                    if had_task:
                        task_following_count += 1
                        if action_type == 'rescue':
                            task_related_rescues += 1
                    else:
                        autonomous_count += 1
                        if action_type == 'rescue':
                            autonomous_rescues += 1

                if step_data.get('done'):
                    break
    finally:
        if f is not None:
            f.close()

    # Compute final metrics (survivor rate, etc.)
    ctrl.final_metrics = compute_final_metrics(
        ctrl,
        output_path=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'results', 'rq4_final_temp_metrics.json'
        )
    )

    # Post-collapse rescues (trap scenario: collapse at step 10)
    trap_step = 10
    rescued_at_collapse = 0
    if len(ctrl.trajectory) >= trap_step:
        rescued_at_collapse = ctrl.trajectory[trap_step - 1]['metrics'].get('rescued', 0)
    sr = ctrl.final_metrics['survivor_rate']
    rescued_post_collapse = sr['rescued'] - rescued_at_collapse

    total_rescues = task_related_rescues + autonomous_rescues
    task_following_ratio = (
        task_following_count / (task_following_count + autonomous_count)
        if (task_following_count + autonomous_count) > 0 else 0.0
    )
    task_rescue_ratio = (
        task_related_rescues / total_rescues if total_rescues > 0 else 0.0
    )

    metrics = {
        'seed': config.get('seed'),
        'survivor_rate': sr['survivor_rate'],
        'rescued': sr['rescued'],
        'rescued_at_collapse': rescued_at_collapse,
        'rescued_post_collapse': rescued_post_collapse,
        'total_victims': sr['total_victims'],
        'dead': sr['dead'],
        'alive_unrescued': sr['alive_unrescued'],
        'simulation_steps': ctrl.step_count,
        # Second-Order Thinking metrics
        'task_following_count': task_following_count,
        'autonomous_count': autonomous_count,
        'task_following_ratio': task_following_ratio,
        'task_related_rescues': task_related_rescues,
        'autonomous_rescues': autonomous_rescues,
        'task_rescue_ratio': task_rescue_ratio,
        'total_goal_actions': total_goal_actions,
    }
    return metrics, ctrl


def run_rq4_final_experiment(
    num_seeds: int = 5,
    results_dir: str = 'results',
    save_frames: bool = False,
    log_file: Optional[str] = None,
) -> str:
    """
    Run RQ4 Final: hierarchical-only with Second-Order Thinking metrics.
    Returns path to rq4_final_results.json.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(project_root, 'configs', 'trap_scenario.yaml')
    with open(config_path) as f:
        base_config = yaml.safe_load(f)

    base_config = copy.deepcopy(base_config)
    base_config['controller_mode'] = 'hierarchical'
    base_seed = base_config.get('seed', 123)
    max_steps = base_config.get('max_steps', 50)

    results: Dict[str, Any] = {
        'experiment': 'RQ4_Final',
        'focus': 'hierarchical_only',
        'metric': 'Second-Order Thinking',
        'scenario': 'trap_scenario',
        'conditions': {
            'hierarchical': {
                'per_seed': [],
                'survivor_rate_mean': 0.0,
                'survivor_rate_std': 0.0,
                'task_following_ratio_mean': 0.0,
                'task_following_ratio_std': 0.0,
                'task_related_rescues_mean': 0.0,
                'autonomous_rescues_mean': 0.0,
                'task_rescue_ratio_mean': 0.0,
            },
        },
        'metadata': {
            'num_seeds': num_seeds,
            'trap_collapse_step': 10,
            'config_path': config_path,
            'description': (
                'Hierarchical-only. Metrics: task-following vs autonomous actions, '
                'rescues from commander-assigned vs opportunistic targets.'
            ),
        },
    }

    per_seed: List[Dict[str, Any]] = []

    for seed_idx in range(num_seeds):
        seed = base_seed + seed_idx
        config = copy.deepcopy(base_config)
        config['seed'] = seed

        # Log first seed only to avoid huge files
        seed_log = log_file if (log_file and seed_idx == 0) else None
        metrics, _ = _run_single_seed_instrumented(
            config, max_steps, verbose=False, log_file=seed_log
        )
        per_seed.append(metrics)

    # Aggregate
    survivor_rates = [s['survivor_rate'] for s in per_seed]
    task_ratios = [s['task_following_ratio'] for s in per_seed]
    task_rescues = [s['task_related_rescues'] for s in per_seed]
    auto_rescues = [s['autonomous_rescues'] for s in per_seed]
    task_rescue_ratios = [s['task_rescue_ratio'] for s in per_seed]

    h = results['conditions']['hierarchical']
    h['per_seed'] = per_seed
    h['survivor_rate_mean'] = float(np.mean(survivor_rates))
    h['survivor_rate_std'] = float(np.std(survivor_rates)) if len(survivor_rates) > 1 else 0.0
    h['task_following_ratio_mean'] = float(np.mean(task_ratios))
    h['task_following_ratio_std'] = float(np.std(task_ratios)) if len(task_ratios) > 1 else 0.0
    h['task_related_rescues_mean'] = float(np.mean(task_rescues))
    h['autonomous_rescues_mean'] = float(np.mean(auto_rescues))
    h['task_rescue_ratio_mean'] = float(np.mean(task_rescue_ratios))

    # Optional: save frames (one run, seed 0)
    if save_frames:
        frames_dir = os.path.join(results_dir, 'plots', 'rq4_final_trap_frames')
        os.makedirs(frames_dir, exist_ok=True)
        config = copy.deepcopy(base_config)
        config['seed'] = base_seed
        ctrl = SimulationController(config)
        ctrl.setup()
        frame_steps = [9, 10, 11, 20]
        for _ in range(max_steps):
            with redirect_stdout(io.StringIO()):
                step_data = ctrl.run_step()
            step_num = step_data['step']
            if step_num in frame_steps or step_data['done']:
                save_path = os.path.join(frames_dir, f'hierarchical_step{step_num:02d}.png')
                ctrl.env.render(show=False, save_path=save_path)
                if ctrl.commander and ctrl.commander.mental_map:
                    mental_path = os.path.join(frames_dir, f'hierarchical_mental_step{step_num:02d}.png')
                    ctrl.env.render_mental_map(ctrl.commander.mental_map, show=False, save_path=mental_path)
            if step_data['done']:
                break

    out_path = os.path.join(results_dir, 'rq4_final_results.json')
    os.makedirs(results_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Clean up temp metrics file if it exists
    temp_path = os.path.join(project_root, 'results', 'rq4_final_temp_metrics.json')
    if os.path.exists(temp_path):
        try:
            os.remove(temp_path)
        except OSError:
            pass

    print(f"RQ4 Final experiment complete. Results saved to {out_path}")
    return out_path
