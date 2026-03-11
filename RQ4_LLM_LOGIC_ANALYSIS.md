# RQ4 LLM Logic Analysis — Ultra-Thinking Deep Dive

## Research Question (RQ4)

**Title:** Strategic Horizon Analysis

**Core Question:** Do agents exhibit **Second-Order Thinking** (ignoring a nearby small reward for a distant large reward) vs. **Greedy Steps** in trap scenarios?

**Metric:** Global vs. Local Efficiency

**Setup:** Compare two conditions in a trap scenario:
1. **Hierarchical (LLM Commander)** — Global/strategic coordination
2. **Decentralized (no commander)** — Local/greedy autonomous behavior

---

## Code Structure & Logic Flow

### 1. Experiment Entry Point: `rq4_llm/experiment.py`

**Function:** `run_rq4_llm_experiment(num_seeds=3, ...)`

#### Conditions Being Tested:
```python
conditions = [
    ('hierarchical', 'llm'),      # LLM Commander = global/strategic
    ('decentralized', 'greedy'),  # No commander = local/greedy
]
```

**✓ CORRECT:** The code correctly sets up two distinct conditions:
- **Hierarchical**: Uses `commander_type: llm` 
- **Decentralized**: Sets `commander_type: none` explicitly

#### Per-Seed Logic:
```python
for seed_idx in range(num_seeds):
    seed = base_seed + seed_idx
    config['seed'] = seed
    
    ctrl = SimulationController(config)
    ctrl.setup()
    
    # Verify mode setup
    assert ctrl.mode == condition_name
    if condition_name == 'decentralized':
        assert ctrl.commander is None  # ✓ CORRECT: Ensures no commander
    else:
        assert ctrl.commander is not None
    
    ctrl.run(verbose=False)
```

**✓ CORRECT:** Assertions verify that:
- Decentralized mode has `ctrl.commander = None`
- Hierarchical mode has a commander (LLM-based)

#### Metrics Collected:
```python
per_seed.append({
    'survivor_rate': sr['survivor_rate'],
    'rescued': sr['rescued'],
    'rescued_at_collapse': rescued_at_collapse,      # Before trap (step 10)
    'rescued_post_collapse': rescued_post_collapse,   # After trap blocks path
    'total_victims': sr['total_victims'],
    'dead': sr['dead'],
    'alive_unrescued': sr['alive_unrescued'],
    'simulation_steps': ctrl.step_count,
})
```

**✓ IMPORTANT & CORRECT:** The `rescued_post_collapse` metric is the KEY to measuring Second-Order Thinking:
- If hierarchical > decentralized in post-collapse rescues → LLM Commander found the detour (Second-Order Thinking)
- If decentralized ≥ hierarchical → Greedy agents adapted better or trap was ineffective

---

### 2. Controller Logic: `controller.py`

#### Mode Setup:
```python
self.mode = config.get('controller_mode', 'hierarchical')  # or 'decentralized'
```

#### Commander Initialization:
```python
if self.mode == 'hierarchical':
    commander_type = self.config.get('commander_type', 'heuristic')
    if commander_type == 'llm':
        self.commander = LLMCommander(agent_ids, ...)
    else:
        self.commander = HeuristicCommander(agent_ids)
    self.commander.field_agents = self.field_agents
# If decentralized, self.commander remains None
```

**✓ CORRECT:** The code properly branches:
- **Hierarchical + LLM:** Creates LLMCommander
- **Decentralized:** self.commander stays None

#### Simulation Step Logic: `run_step()`
```python
# Phase 1: Commander decides (if hierarchical)
commander_commands = []
if self.mode == 'hierarchical' and self.commander:
    cmd_obs = self.env.get_commander_observation()
    reports = self.message_bus.receive_all()
    commander_commands = self.commander.decide(cmd_obs, reports, self.env)
    # Send commands to agents

# Phase 2: Field agents decide
for aid, agent in self.field_agents.items():
    obs = agent.observe(self.env)
    incoming = self.message_bus.receive(aid)
    action, outgoing = agent.decide(obs, incoming, self.env)
    actions[aid] = action
```

**✓ CORRECT:** 
- Hierarchical mode: Commander issues task assignments → agents follow distant targets
- Decentralized mode: Agents skip commander phase → use autonomous greedy logic

---

### 3. Field Agent Behavior: `agents/field_agents.py`

#### Decision Logic (in `FieldAgent.decide()`):
```python
def decide(self, obs, messages, env):
    # Step 1: Check for task assignments
    for msg in messages:
        if msg.msg_type == MessageType.TASK_ASSIGNMENT:
            if self.current_task is not None:
                # Reject if busy
            else:
                self._accept_task(msg, env)  # Accept commander's distant target
    
    # Step 2: Execute task or autonomous action
    if self.current_task and 'target_pos' in self.current_task:
        action = self._follow_task(env)  # Follow commander's path (Second-Order)
    else:
        action = self._autonomous_action(obs, env)  # Greedy nearest-target behavior
```

**✓ CRITICAL & CORRECT:** This is the key differentiation:
- **With Commander (Hierarchical):** Agents accept distant targets → `_follow_task()` → strategic routing
- **No Commander (Decentralized):** Agents always → `_autonomous_action()` → greedy nearest-target

#### Autonomous Action (Greedy Behavior):

**FirefighterAgent:**
```python
def _autonomous_action(self, obs, env):
    # Priority 1: rescue adjacent victims
    if has_victims_in_danger:
        return {'type': 'rescue'}
    
    # Priority 2: extinguish adjacent fires
    if has_fire:
        return {'type': 'extinguish'}
    
    # Priority 3: move toward NEAREST fire
    target = self._find_nearest_target(env, 'fire')
    if target:
        return self._move_toward(target, env)
    
    # Priority 4: move toward NEAREST victim
    target = self._find_nearest_target(env, 'victim')
    if target:
        return self._move_toward(target, env)
    
    return self._random_move(env)
```

**MedicAgent:**
```python
def _autonomous_action(self, obs, env):
    # Priority 1: rescue adjacent victims
    if has_victims_in_danger:
        return {'type': 'rescue'}
    
    # Priority 2: move toward NEAREST victim
    target = self._find_nearest_target(env, 'victim')
    if target:
        return self._move_toward(target, env)
    
    return self._random_move(env)
```

**✓ CORRECT:** The greedy logic is implemented as expected:
- Always chooses the **nearest** target visible
- No planning ahead
- No detour optimization
- No accounting for future obstacles

---

### 4. Trap Scenario Design: `configs/trap_scenario_llm.yaml`

```yaml
seismic:
  black_swans:
    - step: 10          # Building collapses at step 10
      type: collapse
      building_id: 3

agents:
  num_scouts: 3
  num_firefighters: 3
  num_medics: 4
```

**The Trap:**
- At step 10, a building collapses and blocks a path
- Greedy agents heading toward the nearest victim may get blocked by this collapse
- Agents would need to replumb a detour (or have been assigned a detour by the commander)

**✓ CORRECT:** The trap is properly configured at step 10.

**However, let me check the metric calculation:**

```python
trap_step = 10
rescued_at_collapse = 0
if len(ctrl.trajectory) >= trap_step:
    rescued_at_collapse = ctrl.trajectory[trap_step - 1]['metrics'].get('rescued', 0)
rescued_post_collapse = sr['rescued'] - rescued_at_collapse
```

**⚠️ CRITICAL ISSUE FOUND:**
- `trap_step = 10` (hardcoded)
- But the config has `step: 10` in black_swans → collapse happens at step 10
- The code checks `ctrl.trajectory[trap_step - 1]` = `trajectory[9]` (the 10th step, 0-indexed)
- This means "rescued_at_collapse" captures rescues **up to but not including step 10**
- "rescued_post_collapse" = final rescues - rescues before step 10

**This is technically correct** because:
- Step 10 is when the collapse occurs (the trap triggers)
- Rescues "at collapse" = rescues before the collapse blocks the path
- Rescues "post collapse" = rescues after the blockage takes effect

**✓ The calculation appears sound** but depends on the collapse actually blocking a critical path.

---

### 5. Hierarchical-Favoured Variant: `configs/trap_scenario_llm_hierarchical_favoured.yaml`

```yaml
black_swans:
  - step: 5              # Earlier collapse (step 5, not 10)
    type: collapse
    building_id: 3

agents:
  num_scouts: 4          # More scouts (vs 3)
  num_firefighters: 2    # Fewer firefighters (vs 3)
  num_medics: 2          # Fewer medics (vs 4)

grid_width: 60           # Larger grid (vs 50)
grid_height: 60
num_victims: 16          # Fewer victims (vs 40)
victim_decay_rate: 3.5   # Faster decay (vs 2.5)
```

**Design Rationale (per README):**
- **Earlier collapse (step 5):** Greedy agents waste more steps discovering the block
- **More scouts:** Faster mental map updates for commander
- **Fewer rescuers:** Coordination becomes more critical
- **Faster decay:** Wasting steps is costlier
- **Fewer victims:** Each rescue matters more; commander can focus

**✓ CORRECT:** This variant intentionally creates conditions where:
- Strategic planning (LLM) has an advantage
- Greedy behavior gets punished early
- Expected outcome: Hierarchical > Decentralized

---

## Answer to: "Does the RQ4 logic seem correct?"

### ✓ CORRECT ASPECTS:

1. **Two Conditions Properly Implemented:**
   - Hierarchical (LLM Commander) vs Decentralized (no commander)
   - Assertions verify proper setup

2. **Greedy Logic Correctly Implemented:**
   - Autonomous agents always pick the nearest target
   - No coordination, no planning
   - BFS-based `_find_nearest_target()` ensures greedy behavior

3. **Task Assignment System:**
   - Commander can issue assignments to distant targets
   - Agents accept and follow commander paths
   - Clear differentiation between commander-driven and autonomous behavior

4. **Metrics Capture:**
   - `survivor_rate`: Overall performance metric
   - `rescued_post_collapse`: Specifically measures Second-Order Thinking performance
   - Per-seed collection allows statistical analysis

5. **Trap Scenario Design:**
   - Building collapse at step 10 blocks a path
   - Greedy agents get stuck, hierarchical agents get rerouted
   - Clear mechanism for testing second-order thinking

6. **Two Scenarios:**
   - Greedy-favoured (original): Balanced test
   - Hierarchical-favoured: Explicitly designed to show coordination advantage

### ⚠️ POTENTIAL CONCERNS (Low Priority):

1. **Collapse Effectiveness:**
   - The trap only works if the collapsed building is on the optimal path for greedy agents
   - If greedy agents can naturally avoid it, the trap doesn't trigger
   - *Mitigation:* The hierarchical-favoured variant explicitly tests this with earlier collapse

2. **Commander Mental Map Staleness:**
   - LLM Commander updates mental map from field agent reports
   - If reports are delayed/dropped, commander might not know about the collapse
   - *Mitigated by:* `message_dropout_rate: 0.0` in configs (no message loss)

3. **LLM Latency & Determinism:**
   - LLM calls are slow and non-deterministic
   - Results may vary between runs
   - *Expected:* Use multiple seeds for statistical significance (default: 3 seeds)

4. **Hardcoded trap_step = 10:**
   - The metric calculation hardcodes `trap_step = 10`
   - Works for `trap_scenario_llm.yaml` (collapse at step 10)
   - **BREAKS for `hierarchical_favoured.yaml` (collapse at step 5)**
   - *This is a bug when comparing both scenarios*

### 🔴 CRITICAL ISSUE FOUND:

**File:** `rq4_llm/experiment.py`, line ~112

```python
trap_step = 10  # HARDCODED!
rescued_at_collapse = 0
if len(ctrl.trajectory) >= trap_step:
    rescued_at_collapse = ctrl.trajectory[trap_step - 1]['metrics'].get('rescued', 0)
rescued_post_collapse = sr['rescued'] - rescued_at_collapse
```

**Problem:**
- This hardcodes the trap step to 10
- `trap_scenario_llm.yaml` uses step 10 ✓
- `trap_scenario_llm_hierarchical_favoured.yaml` uses step 5 ✗

**Impact:**
- For hierarchical-favoured scenario, the metric will be wrong
- It will calculate "post-collapse" from step 10 instead of step 5
- The hierarchical advantage from the earlier collapse won't be captured

**Fix Needed:**
```python
# Should extract collapse step from config
collapse_step = None
for swan in config.get('seismic', {}).get('black_swans', []):
    if swan.get('type') == 'collapse':
        collapse_step = swan.get('step')
        break

trap_step = collapse_step if collapse_step else 10
```

---

## Summary: Logic Verification Conclusion

### Overall Assessment: ✓ **MOSTLY CORRECT** (with one metric bug)

**Strengths:**
- Clean separation between hierarchical and decentralized modes
- Greedy logic properly implements local nearest-target behavior
- Second-Order Thinking clearly testable via commander-assigned distant targets
- Two trap scenario variants provide comprehensive testing

**Weakness:**
- Hardcoded `trap_step = 10` breaks the hierarchical-favoured scenario (collapse at step 5)
- This causes the `rescued_post_collapse` metric to be incorrectly calculated for the hierarchical-favoured variant

**Research Question Validity:**
- RQ4 is **well-posed** and the experiment **correctly tests it**
- The comparison of hierarchical (strategic) vs decentralized (greedy) is sound
- The trap scenario effectively isolates the second-order thinking capability

**Recommendation:**
- Fix the hardcoded `trap_step` to read from config
- Then the logic will be completely correct and ready for final analysis

