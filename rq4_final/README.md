# RQ4 Final: Hierarchical-Only Experiment with Second-Order Thinking Metrics

## Overview

The RQ4 Final module implements a focused research experiment that runs only the hierarchical coordination mode in the urban seismic disaster simulation. Unlike the original RQ4 experiment, which compared hierarchical versus decentralized conditions, RQ4 Final drops the decentralized condition entirely and instead measures whether hierarchical coordination exhibits **Second-Order Thinking**—the ability of agents to prioritize distant, higher-value targets assigned by the commander over nearby, lower-value targets that would be chosen by greedy local behavior.

This document provides a comprehensive explanation of the conceptual logic, implementation details, and code structure of the RQ4 Final experiment.

---

## 1. Conceptual Background: Second-Order Thinking

### 1.1 Definition

Second-Order Thinking, in the context of multi-agent disaster response, refers to the capacity of field agents to defer immediate gratification (rescuing a nearby victim) in favor of a higher strategic payoff (reaching a distant cluster of victims assigned by the commander). This is analogous to the concept in game theory and decision-making where an agent considers not just the immediate consequences of an action but also the longer-term consequences of following a coordinated plan.

The term contrasts with **greedy** or **first-order** behavior, wherein an agent always chooses the nearest victim or fire. Greedy behavior is locally optimal at each step but may be globally suboptimal in scenarios where the environment changes (e.g., a path becomes blocked) or where the commander has better global information.

### 1.2 Why This Matters in the Trap Scenario

The trap scenario is specifically designed to test this distinction. A building collapses at step 10, blocking what might have been the "easy" path to victims. The scenario description states that "greedy approach is suboptimal; detours save more." In such a setting, agents who blindly follow commander assignments (which may route them around the future collapse) may outperform agents who greedily head toward the nearest victim. The RQ4 Final experiment does not compare hierarchical to decentralized; instead, it asks: within hierarchical mode, do agents exhibit Second-Order Thinking? That is, do they follow commander tasks, or do they frequently revert to autonomous behavior?

### 1.3 Operationalization

We operationalize Second-Order Thinking through two families of metrics:

1. **Task-following vs. autonomous behavior (actions):** For each goal-directed action (move, rescue, extinguish) taken by a medic or firefighter, we classify it as either task-following (the agent had an active commander task at the start of that step) or autonomous (the agent had no task and acted on local observation). A high task-following ratio indicates that agents are deferring to the commander's strategic plan.

2. **Rescues from commander-assigned vs. opportunistic targets:** When a rescue occurs, we classify it as task-related (the agent had a commander task when the rescue was performed) or autonomous (the agent had no task). This captures whether rescues come from strategic assignments or from opportunistic encounters while the agent was acting autonomously or en route.

---

## 2. How Agent Behavior Works (Underlying System)

The RQ4 Final experiment does not modify the core simulation engine, controller, or agent logic. It relies entirely on the existing architecture. Understanding how agents decide between task-following and autonomous behavior is therefore essential.

### 2.1 The Decision Logic in Field Agents

In `agents/field_agents.py`, the `FieldAgent.decide()` method implements a simple branching logic. For each step, the agent first processes any incoming task assignments from the commander. If the agent receives a message of type `TASK_ASSIGNMENT` and is not already busy with another task, it accepts the task by calling `_accept_task()`, which sets `self.current_task` and `self.path` (the path to the target position).

Then, the agent chooses its action:

- **If `self.current_task` is set and contains a `target_pos`:** The agent calls `_follow_task(env)`. This method moves the agent along the path toward the commander-assigned target. If the agent is a medic or firefighter and is adjacent to victims in danger, it may perform an "opportunistic rescue" while still following the task—it stops and rescues before continuing. If the agent arrives at the target or encounters an obstacle (e.g., a blocked road), it clears the task and either performs the target action (rescue, extinguish). So long as the agent is moving toward the target or performing an action while on the path, we consider it task-following.

- **If `self.current_task` is not set or has no target:** The agent calls `_autonomous_action(obs, env)`. For medics and firefighters, this method uses `_find_nearest_target()` to locate the nearest victim or fire and then moves toward it. This is purely greedy behavior.

### 2.2 The Key Insight for Instrumentation

The critical observation is that `agent.current_task` is a reliable indicator of whether the agent is acting under commander direction. When `current_task` is not `None`, the agent is following a commander-assigned target. When it is `None`, the agent is acting autonomously. The RQ4 Final experiment exploits this by capturing the value of `current_task` for each medic and firefighter **before** each simulation step executes. After the step runs, we can correlate the action taken with the pre-step state: if the agent had a task and performed a goal-directed action, we count it as task-following; otherwise, we count it as autonomous.

---

## 3. How Second-Order Thinking Was Implemented: Code and Logic

This section explains in detail how Second-Order Thinking is implemented both in terms of the logical flow and the actual code. It bridges the conceptual definition (Section 1) and the underlying agent behavior (Section 2) with the concrete implementation in `rq4_final/experiment.py`.

### 3.1 Logical Flow: The Inference Chain

The implementation does **not** add new decision logic to the agents. Instead, it **infers** Second-Order Thinking from observable state and actions. The logical flow is:

1. **Before each step:** We observe whether each medic/firefighter has `current_task != None`. This tells us: "At the moment of decision, was this agent committed to a commander-assigned target?"

2. **The step executes:** The controller runs `run_step()`, which calls each agent's `decide()`. The agent either follows its task (if it has one) or acts autonomously (if it does not). The resulting action is recorded in `step_data['actions']`.

3. **After the step:** We correlate the pre-step state with the action. If the agent had a task and performed a goal-directed action (move, rescue, extinguish), we infer: "This agent exhibited Second-Order Thinking—it followed the commander's assignment instead of acting greedily." If the agent had no task and performed such an action, we infer: "This agent acted autonomously (greedy).

4. **For rescues specifically:** If the action was `rescue`, we additionally classify it as task-related (agent had a task) or autonomous (agent had no task). This captures whether rescues come from strategic assignments or opportunistic encounters.

The key insight is that **we never modify the agent's decision**. We only observe and classify. The agent's behavior is determined entirely by the existing `field_agents.py` logic; our instrumentation is purely observational.

### 3.2 Code Implementation: The Constants and Data Structures

At the top of `experiment.py`, we define:

```python
GOAL_ACTIONS = frozenset({'move', 'rescue', 'extinguish'})
```

**Logic:** Only these three action types represent "goal-directed" behavior toward rescues or fire suppression. A `move` advances toward a target; a `rescue` or `extinguish` directly accomplishes a rescue or fire-out. Actions like `noop` (idle) or `scan` (exploration) do not directly advance toward a rescue and are excluded from Second-Order Thinking metrics. We use a `frozenset` for fast membership checks.

### 3.3 Code Implementation: Capturing Pre-Step State

```python
def _capture_agent_task_state(ctrl: SimulationController) -> Dict[str, bool]:
    state = {}
    for aid, agent in ctrl.field_agents.items():
        if agent.agent_type not in ('medic', 'firefighter'):
            continue
        state[aid] = agent.current_task is not None
    return state
```

**Logic:** We iterate over all field agents in the controller. For each medic and firefighter, we record whether `current_task` is non-None. Scouts are skipped because they do not rescue; their "tasks" are exploration commands, which are not the focus of Second-Order Thinking (we care about rescue vs. greedy rescue). The returned dictionary maps agent IDs to booleans: `True` means "had a commander task at capture time."

**Why this works:** The `current_task` attribute is set by `_accept_task()` when the agent receives a task assignment and is cleared when the agent completes the task, abandons it (e.g., due to an obstacle), or arrives at the target. It is the single source of truth for "is this agent following a commander assignment?"

### 3.4 Code Implementation: The Step-by-Step Loop and Classification

The core logic is inside `_run_single_seed_instrumented`:

```python
def run_one_step():
    pre_state = _capture_agent_task_state(ctrl)
    ctx = nullcontext() if verbose else redirect_stdout(io.StringIO())
    with ctx:
        step_data = ctrl.run_step()
    return pre_state, step_data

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
```

**Logic, step by step:**

1. **`run_one_step()`:** We capture the pre-step state **before** calling `ctrl.run_step()`. The order is critical: if we captured after the step, the state would reflect the *post*-step condition (e.g., task completed), not the pre-step condition that led to the action. We use `redirect_stdout` when not verbose to suppress print output during batch runs.

2. **`pre_state` and `step_data`:** `pre_state` is the dictionary from `_capture_agent_task_state`. `step_data` is the return value of `run_step()`, which includes `step_data['actions']`—a dict mapping agent IDs to action type strings (e.g., `'move'`, `'rescue'`, `'noop'`).

3. **Per-agent loop:** For each medic and firefighter, we check if the agent took a goal-directed action. If the action is not in `GOAL_ACTIONS`, we skip (e.g., `noop` and `scan` are ignored).

4. **`had_task`:** We look up `pre_state.get(aid, False)`. If the agent had a task at the start of the step, `had_task` is True.

5. **Classification:** If `had_task` is True, we increment `task_following_count` and, if the action was `rescue`, we also increment `task_related_rescues`. If `had_task` is False, we increment `autonomous_count` and, if the action was `rescue`, we increment `autonomous_rescues`.

6. **Termination:** The loop breaks when `step_data['done']` is True (simulation ended).

### 3.5 Code Implementation: Computing the Ratios

After the step loop, we compute the derived metrics:

```python
total_rescues = task_related_rescues + autonomous_rescues
task_following_ratio = (
    task_following_count / (task_following_count + autonomous_count)
    if (task_following_count + autonomous_count) > 0 else 0.0
)
task_rescue_ratio = (
    task_related_rescues / total_rescues if total_rescues > 0 else 0.0
)
```

**Logic:**

- **task_following_ratio:** The fraction of all goal-directed actions (move/rescue/extinguish) that were taken while the agent had a commander task. A value of 0.72 means 72% of such actions were task-following. This is the primary measure of Second-Order Thinking at the action level.

- **task_rescue_ratio:** The fraction of all rescues (counted as action events, not victim counts) that occurred while the agent had a commander task. This distinguishes rescues from strategic assignments versus opportunistic rescues.

- **Edge cases:** If both denominators are zero or total_rescues is zero, we return 0.0 to avoid division by zero.

### 3.6 Logic Summary: Why This Measures Second-Order Thinking

| Concept | How we measure it | Code |
|--------|-------------------|------|
| Agent had a commander task | `agent.current_task is not None` before step | `_capture_agent_task_state` |
| Agent took a goal-directed action | Action in `{'move','rescue','extinguish'}` | `step_data['actions']` + `GOAL_ACTIONS` |
| Task-following action | Had task AND goal-directed action | `had_task` + `action_type in GOAL_ACTIONS` |
| Autonomous action | No task AND goal-directed action | `not had_task` + `action_type in GOAL_ACTIONS` |
| Task-related rescue | Had task AND action was rescue | `had_task` + `action_type == 'rescue'` |
| Autonomous rescue | No task AND action was rescue | `not had_task` + `action_type == 'rescue'` |
| Task-following ratio | task_following_count / total_goal_actions | `task_following_count / (task_following_count + autonomous_count)` |
| Task rescue ratio | task_related_rescues / total_rescues | `task_related_rescues / total_rescues` |

The implementation is thus a **pure observation layer**: it does not change agent behavior, only records and classifies it. Second-Order Thinking is inferred from the correlation between pre-step state (`current_task`) and post-step action type.

---

## 4. Experiment Architecture

### 4.1 Design Principles

The RQ4 Final experiment adheres to several design principles:

1. **No modification of core code:** The controller, agent, and environment modules remain unchanged. All instrumentation is contained within the `rq4_final` package.

2. **Step-by-step execution:** Instead of calling `ctrl.run()` (which runs the full simulation in one go), the experiment runs a loop that calls `ctrl.run_step()` for each step. This allows us to capture agent state before each step and correlate it with the resulting actions.

3. **Pre-step state capture:** We capture agent state before the step because the step itself modifies the state (e.g., agents may complete tasks, abandon them, or receive new ones). The pre-step state reflects the decision context that led to the action.

4. **Medics and firefighters only:** Scouts do not perform rescues; they explore and report. Second-Order Thinking metrics are meaningful only for agents that can choose between following commander assignments and rescuing victims autonomously. Therefore, we only instrument medics and firefighters.

5. **Goal-directed actions only:** We consider only actions of type `move`, `rescue`, and `extinguish`. Actions like `noop` or `scan` do not directly advance toward a rescue target and are excluded from the metrics.

### 4.2 File Structure

The RQ4 Final package consists of the following files:

- **`rq4_final/__init__.py`:** Package exports; exposes `run_rq4_final_experiment` and `run_rq4_final_analysis`.

- **`rq4_final/experiment.py`:** Core experiment logic. Contains the `_capture_agent_task_state` helper, `_run_single_seed_instrumented` for running one simulation with instrumentation, and `run_rq4_final_experiment` for orchestrating multiple seeds and aggregating results.

- **`rq4_final/analysis.py`:** Visualization logic. Reads `rq4_final_results.json` and generates bar charts for task-following vs. autonomous behavior, rescue breakdown, and survivor rate.

- **`run_rq4_final.py`:** Command-line entry point at the project root. Parses arguments (e.g., `--seeds`, `--visualize`, `--save-frames`, `--results-dir`) and invokes the experiment and analysis modules.

---

## 5. Detailed Logic: Instrumentation and Metric Computation

### 5.1 The `_capture_agent_task_state` Function

The `_capture_agent_task_state` function takes a `SimulationController` instance and returns a dictionary mapping each medic and firefighter agent ID to a boolean indicating whether that agent has an active commander task. Specifically, for each agent in `ctrl.field_agents`, if the agent type is `medic` or `firefighter`, we set `state[aid] = agent.current_task is not None`. This captures the state of the agent at the moment we call the function—before any step logic executes.

The function is intentionally minimal: it only reads the `current_task` attribute. No core logic is modified.

### 5.2 The `_run_single_seed_instrumented` Function

This function runs one complete simulation for a given configuration and seed. It performs the following steps:

**Initialization:** A `SimulationController` is created with the provided config and `setup()` is called. The config is guaranteed to be hierarchical (the experiment asserts this). We initialize counters for `task_following_count`, `autonomous_count`, `task_related_rescues`, and `autonomous_rescues`, and we collect the list of medic and firefighter agent IDs.

**Step loop:** For each step (up to `max_steps`), we execute a helper `run_one_step()`. This helper first calls `_capture_agent_task_state(ctrl)` to capture the pre-step state. Then it calls `ctrl.run_step()` (with stdout optionally suppressed if verbose is False). The `run_step()` method performs the full simulation step: commander phase (if hierarchical), field agent phase (observe, decide, act), environment step, and trajectory logging. The helper returns both the pre-step state and the step data.

**Action classification:** For each medic and firefighter, we check the action type from `step_data['actions']`. If the action is `move`, `rescue`, or `extinguish` (the `GOAL_ACTIONS` set), we count it. If the agent had a task in the pre-step state (`had_task`), we increment `task_following_count` and, if the action was `rescue`, we also increment `task_related_rescues`. If the agent did not have a task, we increment `autonomous_count` and, if the action was `rescue`, we increment `autonomous_rescues`.

**Termination:** The loop continues until `step_data['done']` is True (e.g., max steps reached or all victims accounted for).

**Post-simulation metrics:** After the loop, we call `compute_final_metrics()` to obtain the standard survivor rate and other metrics from the simulation. We also compute trap-specific metrics: `rescued_at_collapse` (number of victims rescued by the end of step 10, i.e., before the collapse) and `rescued_post_collapse` (rescues after step 10). We then compute derived ratios: `task_following_ratio` = task_following_count / (task_following_count + autonomous_count), and `task_rescue_ratio` = task_related_rescues / total_rescues.

**Return:** The function returns a metrics dictionary containing all the above values and the controller instance.

### 5.3 The `run_rq4_final_experiment` Function

This function orchestrates the full experiment:

**Configuration loading:** It loads the trap scenario configuration from `configs/trap_scenario.yaml` and ensures `controller_mode` is set to `hierarchical`. It reads `base_seed` and `max_steps` from the config.

**Results structure:** It initializes a results dictionary with the experiment metadata (experiment name, focus, metric, scenario), an empty `conditions.hierarchical` dict with placeholder aggregates, and metadata (num_seeds, trap_collapse_step, config_path, description).

**Seed loop:** For each seed (e.g., base_seed, base_seed+1, ..., base_seed+num_seeds-1), it creates a config copy with the new seed, calls `_run_single_seed_instrumented`, and appends the returned metrics to a `per_seed` list.

**Aggregation:** After all seeds complete, it computes the mean and standard deviation of survivor_rate, task_following_ratio, task_related_rescues, autonomous_rescues, and task_rescue_ratio across seeds. These are stored in `results['conditions']['hierarchical']`.

**Optional frame saving:** If `save_frames` is True, it runs an additional simulation (with the base seed) and saves rendered frames at steps 9, 10, 11, and 20, along with the commander's mental map at those steps, to `results/plots/rq4_final_trap_frames/`.

**Output:** The results are written to `results/rq4_final_results.json` (or the specified results_dir). A temporary metrics file is cleaned up if it exists.

---

## 6. The Trap Scenario Configuration

The RQ4 Final experiment uses the trap scenario exclusively. Key parameters from `configs/trap_scenario.yaml`:

- **Grid:** 50×50 cells with building density 0.35, creating narrow corridors and clustered victims.
- **Victims and fires:** 40 victims initially placed, 15 fires. Victim decay rate: 2.5.
- **Seismic events:** Initial earthquake at epicenter (10, 10), magnitude 7.0. Aftershocks at steps 6 and 18. A black swan event at step 10: building 3 collapses, blocking a path.
- **Agents:** 3 scouts, 3 firefighters, 4 medics.
- **Controller:** Hierarchical mode with heuristic commander.

The collapse at step 10 is the defining feature: the scenario is designed so that a greedy approach (heading toward the nearest victim) may lead agents down a path that becomes blocked, whereas a more strategic approach (following commander assignments that may route around the collapse) could yield better outcomes.

---

## 6. Analysis and Visualization

The `run_rq4_final_analysis` function in `rq4_final/analysis.py` reads the results JSON and generates two plots:

### 7.1 Second-Order Thinking Plot (Two Panels)

**Left panel:** Task-following vs. autonomous behavior. Two bars show the fraction of goal-directed actions that were commander-directed (task-following) versus opportunistic (autonomous). The bars sum to 1.0. An annotation displays the task-following ratio with mean and standard deviation.

**Right panel:** Rescue breakdown. Two bars show the mean number of rescues from commander-assigned targets versus opportunistic rescues. This illustrates whether rescues come primarily from strategic assignments or from agents encountering victims while acting autonomously or en route.

### 7.2 Survivor Rate Plot

A single bar showing the hierarchical survivor rate (mean ± std) in the trap scenario. This provides a baseline outcome metric alongside the Second-Order Thinking metrics.

---

## 8. Interpretation of Results

The results JSON structure (e.g., `results/rq4_final_results.json`) contains:

- **Per-seed metrics:** For each seed, survivor_rate, rescued, rescued_at_collapse, rescued_post_collapse, total_victims, dead, alive_unrescued, simulation_steps, task_following_count, autonomous_count, task_following_ratio, task_related_rescues, autonomous_rescues, task_rescue_ratio, total_goal_actions.

- **Aggregated metrics:** survivor_rate_mean, survivor_rate_std, task_following_ratio_mean, task_following_ratio_std, task_related_rescues_mean, autonomous_rescues_mean, task_rescue_ratio_mean.

**Interpretation guidelines:**

- **High task_following_ratio (e.g., > 0.7):** Agents are predominantly following commander assignments. This suggests strong Second-Order Thinking—agents defer to the commander's strategic plan rather than acting greedily.

- **Low task_following_ratio (e.g., < 0.5):** Agents frequently act autonomously. This could indicate that the commander assigns few tasks, that agents often reject or complete tasks quickly, or that the scenario leads to many agents without assignments.

- **High task_rescue_ratio:** Most rescues come from commander-assigned targets. Strategic coordination is driving rescues.

- **Low task_rescue_ratio:** Most rescues are opportunistic. Agents may be rescuing victims they encounter while on the path or while acting autonomously.

- **Task-related rescues vs. autonomous rescues:** If autonomous_rescues exceeds task_related_rescues, it suggests that many rescues occur when agents are not following a commander task—either when they have no task or when they opportunistically rescue while en route (which we still count as task-related if they had a task). The distinction is nuanced: a rescue during task-following is task-related if the agent had a task at the start of that step.

---

## 9. Usage

**Run the experiment (default 5 seeds):**
```bash
python run_rq4_final.py
```

**Run with more seeds:**
```bash
python run_rq4_final.py --seeds 10
```

**Generate plots from existing results:**
```bash
python run_rq4_final.py --visualize
```

**Save trap scenario frames:**
```bash
python run_rq4_final.py --save-frames
```

**Custom results directory:**
```bash
python run_rq4_final.py --results-dir my_results
```

---

## 10. Results JSON Structure

The output file `results/rq4_final_results.json` has the following structure:

```json
{
  "experiment": "RQ4_Final",
  "focus": "hierarchical_only",
  "metric": "Second-Order Thinking",
  "scenario": "trap_scenario",
  "conditions": {
    "hierarchical": {
      "per_seed": [
        {
          "seed": 123,
          "survivor_rate": 0.25,
          "rescued": 6,
          "rescued_at_collapse": 2,
          "rescued_post_collapse": 4,
          "total_victims": 24,
          "dead": 16,
          "alive_unrescued": 2,
          "simulation_steps": 50,
          "task_following_count": 287,
          "autonomous_count": 62,
          "task_following_ratio": 0.82,
          "task_related_rescues": 7,
          "autonomous_rescues": 11,
          "task_rescue_ratio": 0.39,
          "total_goal_actions": 349
        }
      ],
      "survivor_rate_mean": 0.21,
      "survivor_rate_std": 0.03,
      "task_following_ratio_mean": 0.71,
      "task_following_ratio_std": 0.11,
      "task_related_rescues_mean": 4.33,
      "autonomous_rescues_mean": 6.0,
      "task_rescue_ratio_mean": 0.43
    }
  },
  "metadata": {
    "num_seeds": 5,
    "trap_collapse_step": 10,
    "config_path": "...",
    "description": "..."
  }
}
```

Each field in `per_seed` is documented in Section 8. The aggregated fields are the mean and standard deviation across seeds.

---

## 11. Documented Results: Detailed Analysis

This section presents a comprehensive documentation of the results obtained from running the RQ4 Final experiment. The results below are from a run with three seeds (123, 124, 125) using the trap scenario configuration. All metrics are explained in long-form paragraphs to provide a thorough understanding of what the experiment produced and how to interpret the findings.

### 11.1 Overall Experiment Summary

The RQ4 Final experiment was conducted under the hierarchical-only condition in the trap scenario. The experiment ran three simulations with seeds 123, 124, and 125, each for up to 50 steps. The trap scenario is characterised by a building collapse at step 10 that blocks a path, creating a situation where greedy local behaviour may be suboptimal. The experiment measured Second-Order Thinking by tracking how often medics and firefighters followed commander-assigned tasks versus acted autonomously (choosing the nearest victim or fire). Across the three seeds, the hierarchical coordination achieved a mean survivor rate of approximately 21.4%, with a standard deviation of about 2.8%. This indicates that roughly one in five victims in hazardous buildings were successfully rescued before dying. The survivor rate varied modestly across seeds, suggesting that the scenario produces somewhat consistent but challenging outcomes under the current agent and commander policies.

### 11.2 Survivor Rate and Rescue Outcomes

The survivor rate is the fraction of victims (people in hazardous buildings) who were rescued by the end of the simulation. For seed 123, the simulation ran for the full 50 steps and achieved a survivor rate of 25.0%, rescuing 6 out of 24 total victims. Sixteen victims died, and two remained alive but unrescued when the simulation ended. For seed 124, the simulation terminated early at step 45, achieving a survivor rate of 21.1%, with 4 rescues out of 19 victims, 15 dead, and none alive and unrescued. For seed 125, the simulation ran 49 steps and achieved a survivor rate of 18.2%, with 4 rescues out of 22 victims, 18 dead, and none alive and unrescued. The total number of victims varies by seed because the environment places victims and applies damage stochastically; only people in cells with fire, debris, or collapsed hazards count as victims. The low rescue counts (4–6 per run) reflect the difficulty of the trap scenario: victim decay, discovery delays, long travel times on the 50×50 grid, and the path-blocking collapse at step 10 all contribute to limiting how many victims can be reached in time.

### 11.3 Pre-Collapse and Post-Collapse Rescues

A key aspect of the trap scenario is the collapse at step 10. Rescues that occur before or at step 10 are classified as pre-collapse; rescues after step 10 are post-collapse. For seed 123, 2 victims were rescued by the end of step 10, and 4 were rescued after the collapse. For seed 124, 3 were rescued before the collapse and 1 after. For seed 125, 3 were rescued before the collapse and 1 after. These numbers show that a substantial portion of rescues can occur after the collapse, indicating that agents are able to adapt and continue rescuing even after the path-blocking event. However, post-collapse rescues are generally fewer than pre-collapse rescues in these runs, which may reflect the disruption caused by the collapse (blocked paths, need to replan) and the continued victim decay over time.

### 11.4 Task-Following vs. Autonomous Behaviour (Second-Order Thinking at the Action Level)

The primary Second-Order Thinking metric at the action level is the task-following ratio: the fraction of goal-directed actions (move, rescue, extinguish) that were taken while the agent had an active commander task. For seed 123, agents performed 287 task-following actions and 62 autonomous actions, yielding a task-following ratio of approximately 82.2%. This indicates that the vast majority of goal-directed behaviour was commander-directed rather than greedy. For seed 124, the ratio dropped to approximately 55.9% (176 task-following, 139 autonomous), suggesting that in this run, agents spent more time acting autonomously—perhaps because they received fewer assignments, completed tasks quickly, or encountered obstacles that forced them to abandon tasks. For seed 125, the ratio was approximately 75.5% (259 task-following, 84 autonomous), again showing a predominance of task-following. Across the three seeds, the mean task-following ratio was approximately 71.2%, with a standard deviation of about 11.2%. This indicates that, on average, hierarchical coordination leads to agents following commander assignments for roughly seven out of ten goal-directed actions, with notable variation across seeds. A high task-following ratio is interpreted as evidence of Second-Order Thinking: agents are deferring to the commander's strategic plan rather than always choosing the nearest target.

### 11.5 Task-Related vs. Autonomous Rescues (Second-Order Thinking at the Rescue Level)

Beyond action counts, we classify rescues as task-related (the agent had a commander task when the rescue was performed) or autonomous (the agent had no task). For seed 123, there were 7 task-related rescues and 11 autonomous rescues, yielding a task rescue ratio of approximately 38.9%. This means that fewer than half of the rescues came from commander-assigned targets; the majority were opportunistic—either rescues performed while the agent had no task (acting greedily) or rescues performed while en route to a task (opportunistic rescue when adjacent to victims). For seed 124, there were 2 task-related rescues and 4 autonomous rescues (task rescue ratio 33.3%). For seed 125, there were 4 task-related rescues and 3 autonomous rescues (task rescue ratio 57.1%). Across seeds, the mean task-related rescues was approximately 4.3 and the mean autonomous rescues was 6.0, yielding a mean task rescue ratio of approximately 43.1%. The fact that autonomous rescues exceed task-related rescues on average suggests that many rescues occur when agents are not strictly following a commander assignment—either because they have no task or because they opportunistically rescue victims they encounter while moving toward a distant target. This does not contradict Second-Order Thinking at the action level: agents may follow tasks for most of their moves but still perform rescues when they happen to be adjacent to victims (opportunistic rescue within task-following is counted as task-related). The lower task rescue ratio compared to the task-following ratio indicates that rescues are more evenly split between strategic and opportunistic sources than are moves.

### 11.6 Total Goal-Directed Actions

The total number of goal-directed actions (move, rescue, extinguish) performed by medics and firefighters across the simulation provides context for the counts. For seed 123, there were 349 such actions; for seed 124, 315; for seed 125, 343. These numbers reflect the combined activity of 7 rescuers (4 medics, 3 firefighters) over 45–50 steps. The fact that hundreds of actions are performed but only a handful of rescues occur underscores the difficulty of the scenario: agents spend most of their time moving toward targets, and only when they reach a victim (or encounter one opportunistically) do they rescue. The ratio of rescues to total goal actions is low, which is consistent with the long travel times and victim decay described earlier.

### 11.7 Aggregated Metrics and Interpretation

The aggregated metrics across the three seeds are as follows: survivor rate mean 21.4% (std 2.8%), task-following ratio mean 71.2% (std 11.2%), task-related rescues mean 4.3, autonomous rescues mean 6.0, and task rescue ratio mean 43.1%. These results support several conclusions. First, hierarchical coordination in the trap scenario exhibits a moderate to high degree of task-following at the action level: agents follow commander assignments for the majority of their goal-directed actions. Second, rescues are more evenly split between task-related and autonomous sources, with a slight bias toward autonomous rescues. Third, the trap scenario remains challenging: survivor rates are low, and the variation across seeds suggests that outcomes depend on factors such as initial placement, discovery timing, and the impact of the collapse. Fourth, the experiment successfully operationalises Second-Order Thinking through observable metrics without modifying core agent logic, providing a reproducible framework for future research and policy tuning.

---

## 12. Why Rescue Counts May Be Low

The trap scenario is intentionally difficult. Rescue counts of 4–6 out of ~20–24 victims are typical. Contributing factors include:

- **Victim decay:** Victims in danger lose health each step (2.5 in debris, 5.0 in fire). With 100 health, victims in fire die in ~20 steps. Many victims die before agents can reach them.

- **Discovery delay:** The commander's mental map starts empty. Victims are discovered only after scouts or other agents report. By the time distant victims are assigned, they may already be dead.

- **Grid size and travel time:** A 50×50 grid with narrow corridors means agents may need 10–20+ steps to reach distant victims. During that time, decay continues.

- **Trap collapse:** The collapse at step 10 blocks paths. Agents may need to replan; some assignments become invalid.

- **Limited rescuers:** Only 4 medics and 3 firefighters can rescue. Each rescue requires at least one step to move adjacent.

These factors reflect the scenario's difficulty rather than a flaw in the experiment design.

---

## 13. Summary

The RQ4 Final experiment provides a focused, non-invasive way to measure Second-Order Thinking in hierarchical coordination. By capturing agent state before each step and correlating it with actions, we can quantify how often agents follow commander assignments versus act autonomously, and how rescues are distributed between strategic and opportunistic sources. The experiment runs entirely within the `rq4_final` package and does not modify core simulation code, making it suitable for reproducible research and extension. The full logic, metrics, and usage are documented in the sections above.
