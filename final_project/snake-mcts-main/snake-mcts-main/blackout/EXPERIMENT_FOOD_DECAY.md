# `spawn_turn`-Aware Exponential Decay Food Belief

- **Agent Script**: `blackout/snake_blackout_food_decay.py` (minimal diff from `blackout/snake_blackout_mcts.py` — search for `# CHANGE [FOOD_DECAY]`)
- **Baseline Script**: `blackout/snake_blackout_mcts.py` (equivalent to `FOOD_DECAY_GAMMA=0.0`)
- **Quick-Test Option**: `food_decay`
- **Environment**: `11×11` `hisss` Battlesnake Blackout (`viewRadius = 5`, newly spawned food globally visible on `spawn_turn`, `500 ms` HTTP deadline)

---

## Hypothesis & Minimal Change

- **What Changed**:
  1. Replaces `Set[Tuple[int, int]]` in `persistent_food_coordinates_by_game_id` with `Dict[Tuple[int, int], Tuple[int, int]]` storing `(spawn_turn, last_seen_turn)`.
  2. Weights each remembered apple by $w(f) = \exp(-\gamma \cdot (t_{\text{now}} - t_{\text{ref}}))$ where $t_{\text{ref}}$ is `max(spawn_turn, last_seen_turn)` (`last_seen`) or `spawn_turn`.
  3. Scales heuristic food attraction and rollout food bonus by $w(f)$. Setting `FOOD_DECAY_GAMMA=0.0` sets $w(f) = 1.0$ (unweighted baseline).
- **Inspect Exact Diff**:
  ```bash
  diff -u blackout/snake_blackout_mcts.py blackout/snake_blackout_food_decay.py
  ```
- **Hypothesis**: Unweighted food memory ($\gamma = 0.00$) wastes turns chasing apples already eaten by hidden opponents. Moderate exponential decay ($\gamma = 0.05$, half-life `~13.9` turns) reduces `wasted_chase_turns` and improves foraging efficiency and win rate while keeping recently spawned apples attractive; pushing $\gamma$ too high risks forgetting distant apples at low health (`health < 40`).
  - **`FOOD_DECAY_GAMMA` ($\gamma$, float — hypothesis values `0.5` and `1.5`, code default `0.05`)**: At $\gamma = 0.5$ (half-life `~1.39` turns), apples lose most attraction within a few turns of leaving view, sharply cutting `wasted_chase_turns` and `vanished_remembered_food` visits while still briefly recalling just-seen food, though risking missed distant apples when `health < 40`. Raising $\gamma$ to `1.5` (half-life `~0.46` turns) decays unseen food almost immediately (`w ≈ 0.22` after 1 turn, `w ≈ 0.05` after 2 turns), virtually eliminating stale chases but behaving nearly like zero memory—reducing apples eaten per game and increasing `out-of-health` risk when visible food is scarce.
  - **`FOOD_DECAY_REFERENCE` ($t_{\text{ref}}$, default `last_seen`, categorical)**: Switching from `last_seen` (`max(spawn_turn, last_seen_turn)`) to `spawn_turn` ages apples from initial creation even if re-spotted later. Expect faster weight drop on old re-observed apples—slightly fewer stale chases, but slightly lower persistence when circling back to a previously confirmed apple.

---

## Parameters & Search Budget

Override via environment variables or edit the `DEFAULT_*` constants at the top of `blackout/snake_blackout_food_decay.py`.

| Parameter | Env Variable | Default | Suggested Values |
| :--- | :--- | :--- | :--- |
| **Decay Rate ($\gamma$)** | `FOOD_DECAY_GAMMA` | `0.05` | `0.0`, `0.05`, `0.15` |
| **Decay Reference ($t_{\text{ref}}$)** | `FOOD_DECAY_REFERENCE` | `last_seen` | `last_seen`, `spawn_turn` |
| **Time Move Budget (s)** | `TOTAL_MOVE_TIME_BUDGET_SECONDS` | `0.25` | `0.15`–`0.35` (stay `< 0.50`s) |
| **Per-Branch Rollout Budget (s)** | `ROLLOUT_BUDGET_PER_CANDIDATE_SECONDS` | `0.040` | `0.020`–`0.060` |
| **Fixed Rollout Cap per Branch** | `MAX_ROLLOUTS_PER_CANDIDATE` | `0` (wall-clock) | `0` for time budget; e.g. `100`, `500` for fixed rollouts |
| **Rollout Horizon ($H$)** | `ROLLOUT_HORIZON_STEPS` | `10` | `10`, `12`, `14` |
| **Enable CSV Logging** | `LOG_TO_CSV` | `1` | `1` (on) or `0` (off) |
| **CSV Output Directory** | `LOG_DIR` | `logs` | Any folder path |

---

## How to Run

### Quick Test (single command)

```bash
# Baseline MCTS (8080) vs. Food Decay gamma=0.05 (8081)
FOOD_DECAY_GAMMA=0.05 OPPONENT_TYPE=food_decay python3 blackout/quick_test_blackout.py

# Swap ports: Food Decay (8080) vs. Baseline MCTS (8081)
FOOD_DECAY_GAMMA=0.05 PRIMARY_TYPE=food_decay OPPONENT_TYPE=mcts python3 blackout/quick_test_blackout.py

# Food Decay gamma=0.15 (8080) vs. Random Baseline (8081)
FOOD_DECAY_GAMMA=0.15 PRIMARY_TYPE=food_decay OPPONENT_TYPE=random python3 blackout/quick_test_blackout.py
```

### Manual 3-Terminal Run

```bash
# Terminal 1 (sweep gamma across 0.0, 0.05, 0.15)
PORT=8080 FOOD_DECAY_GAMMA=0.05 python3 blackout/snake_blackout_food_decay.py

# Terminal 2 (opponent: blackout/snake_blackout_mcts.py or snake_random.py)
PORT=8081 python3 blackout/snake_blackout_mcts.py

# Terminal 3
python3 blackout/run_blackout_hisss.py
```

---

## CSV Log Output

Every completed game automatically appends one row on `/end` to:

```text
logs/blackout_food_decay_g<gamma>_<ref>_<YYYYMMDD_HHMMSS>.csv
```

**Columns**:
`timestamp, game_id, turns, final_length, final_health, elimination_cause, food_decay_gamma, decay_reference, horizon_steps, time_budget_s, rollout_budget_s, max_rollouts_per_candidate, apples_eaten, vanished_remembered_food, wasted_chase_turns, avg_move_ms, max_move_ms, timeouts_over_500ms`

---

## Expected Results

| $\gamma$ | Half-Life (turns) | Expected Apples / Game | Expected Wasted Chase Turns | Expected `out-of-health` | Expected Win Rate |
| :---: | :---: | :--- | :--- | :--- | :--- |
| `0.00` *(unweighted)* | $\infty$ | Baseline | Highest | Moderate | Baseline |
| `0.05` *(expected best)* | `~13.9` | Highest | Significantly lower | Lowest | Highest (`+4 to +10 pp`) |
| `0.15` *(aggressive)* | `~4.6` | Slightly below `0.05` | Lowest | Slightly higher when `health < 40` | Between `0.00` and `0.05` |

---

## Actual Results Form

- **Date**: `YYYY-MM-DD`
- **CSV Log File(s)**: `________________________________________`
- **Reference (`FOOD_DECAY_REFERENCE`)**: `[ ] last_seen` `[ ] spawn_turn`
- **Opponent**: `[ ] snake_random.py` `[ ] snake_blackout_mcts.py` `[ ] Other: ________`
- **Games per $\gamma$**: `____` (half on port `8080`, half on port `8081`)
- **Budget**: `ROLLOUT_BUDGET_PER_CANDIDATE_SECONDS = 0.040` | `MAX_ROLLOUTS_PER_CANDIDATE = ____`

### Summary Table

| $\gamma$ | Ref Mode | Games | Wins | Losses | Draws | Win Rate (%) | $\Delta$pp vs. $\gamma=0$ | Mean Apples | Mean Vanished Food | Mean Wasted Chase Turns | `out-of-health` (%) | Avg / Max Move (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `last_seen` | | | | | | `0.0` | | | | | / |
| `0.05` | `last_seen` | | | | | | | | | | | / |
| `0.15` | `last_seen` | | | | | | | | | | | / |
| `0.05` *(opt.)* | `spawn_turn` | | | | | | | | | | | / |

### Notes
- **Foraging efficiency ($\gamma = 0.05$ vs. `0.00`)**: `Wasted chase turns ___ -> ___; apples/game ___ -> ___.`
- **Starvation at $\gamma = 0.15$**: `out-of-health rate ___% vs. ___% at gamma=0.05.`
- **Observations**: `________________________________________`
