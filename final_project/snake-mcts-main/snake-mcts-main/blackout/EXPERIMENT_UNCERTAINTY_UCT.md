# Uncertainty-Penalized UCT (Conservative vs. Optimistic Assumptions)

- **Agent Script**: `blackout/snake_blackout_uncertainty_uct.py` (minimal diff from `blackout/snake_blackout_mcts.py` — search for `# CHANGE [UNCERTAINTY]`)
- **Baseline Script**: `blackout/snake_blackout_mcts.py`
- **Quick-Test Option**: `uncertainty_uct` (or `uncertainty`)
- **Environment**: `11×11` `hisss` Battlesnake Blackout (`viewRadius = 5`, `500 ms` HTTP deadline, `250 ms` internal cap)

---

## Hypothesis & Minimal Change

- **What Changed**:
  1. Adds an `enemy_tail_mode` toggle (`conservative` = block all visible enemy segments vs. `optimistic` = release visible enemy tail when `health < 100` and `length > 2`).
  2. Discounts flood-fill cells outside Manhattan `viewRadius = 5` by `(1 - lambda)`.
  3. Replaces flat rollouts with UCT where UCB1 subtracts `lambda * U(cell)` (`U(cell) = 1` outside `viewRadius`, else `0`) and rollout survival reward is scaled by `1 - lambda * unobserved_fraction`.
- **Inspect Exact Diff**:
  ```bash
  diff -u blackout/snake_blackout_mcts.py blackout/snake_blackout_uncertainty_uct.py
  ```
- **Hypothesis**: Moderate frontier penalization ($\lambda = 0.25$) with `conservative` enemy tails balances ambush safety and space access better than an unpenalized search ($\lambda = 0.00$), reducing hidden-opponent collisions without causing severe starvation (`out-of-health`). Pushing $\lambda$ much higher than default risks corner-hugging and starvation.
  - **`UNCERTAINTY_LAMBDA` ($\lambda$, default `0.25`, float)**: Lowering $\lambda$ (`0.25` → `0.00`) removes the penalty on unobserved tiles outside `viewRadius = 5`, increasing raw flood-fill space and food access (lower `out-of-health`), but exposing the snake to more blind `snake-collision` / `head-collision` events at the fog boundary.
  - **`ENEMY_TAIL_MODE` (default `conservative`, categorical)**: Switching from `conservative` (block all visible enemy segments) to `optimistic` (release visible enemy tails when `health < 100` and `length > 2`) frees extra tight-space escape tiles and lowers starvation slightly, at the cost of higher collision risk if an enemy eats on the same turn.
  - **`UCT_EXPLORATION_C` ($C$, default `1.414`, float)**: Lowering $C$ (`1.414` → `0.5`) concentrates UCT visits on the highest-scoring known safe move, deepening the primary branch but reducing exploration of alternative corridors and making the agent more sensitive to early rollout noise.

---

## Parameters & Search Budget

Override via environment variables or edit the `DEFAULT_*` constants at the top of `blackout/snake_blackout_uncertainty_uct.py`.

| Parameter | Env Variable | Default | Suggested Values |
| :--- | :--- | :--- | :--- |
| **Frontier Penalty ($\lambda$)** | `UNCERTAINTY_LAMBDA` | `0.25` | `0.0`, `0.25`, `0.5` |
| **Enemy Tail Mode** | `ENEMY_TAIL_MODE` | `conservative` | `conservative`, `optimistic` |
| **Exploration Constant ($C$)** | `UCT_EXPLORATION_C` | `1.414` | `0.5`, `1.414`, `2.0` |
| **Time Search Budget (s)** | `TOTAL_MOVE_TIME_BUDGET_SECONDS` | `0.25` | `0.15`–`0.35` (stay `< 0.50`s) |
| **Fixed UCT Iteration Cap** | `MAX_UCT_ITERATIONS` | `0` (wall-clock) | `0` for time budget; e.g. `100`, `500`, `1000` for fixed iterations |
| **Rollout Horizon ($H$)** | `ROLLOUT_HORIZON_STEPS` | `10` | `10`, `12`, `14` |
| **Enable CSV Logging** | `LOG_TO_CSV` | `1` | `1` (on) or `0` (off) |
| **CSV Output Directory** | `LOG_DIR` | `logs` | Any folder path |

---

## How to Run

### Quick Test (single command)

```bash
# Baseline MCTS (8080) vs. Uncertainty UCT (8081)
ENEMY_TAIL_MODE=conservative UNCERTAINTY_LAMBDA=0.25 OPPONENT_TYPE=uncertainty_uct python3 blackout/quick_test_blackout.py

# Uncertainty UCT (8080) vs. Random Baseline (8081)
ENEMY_TAIL_MODE=optimistic UNCERTAINTY_LAMBDA=0.0 PRIMARY_TYPE=uncertainty_uct OPPONENT_TYPE=random python3 blackout/quick_test_blackout.py
```

### Manual 3-Terminal Run (recommended for Conservative vs. Optimistic head-to-head)

```bash
# Terminal 1
PORT=8080 ENEMY_TAIL_MODE=conservative UNCERTAINTY_LAMBDA=0.25 python3 blackout/snake_blackout_uncertainty_uct.py

# Terminal 2 (e.g., optimistic mode or blackout/snake_blackout_mcts.py)
PORT=8081 ENEMY_TAIL_MODE=optimistic UNCERTAINTY_LAMBDA=0.0 python3 blackout/snake_blackout_uncertainty_uct.py

# Terminal 3
python3 blackout/run_blackout_hisss.py
```

---

## CSV Log Output

Every completed game automatically appends one row on `/end` to:

```text
logs/blackout_uncertainty_uct_<tail_mode>_lam<lambda>_<YYYYMMDD_HHMMSS>.csv
```

**Columns**:
`timestamp, game_id, turns, final_length, final_health, elimination_cause, enemy_tail_mode, uncertainty_lambda, exploration_c, horizon_steps, time_budget_s, max_uct_iters, avg_weighted_space, avg_raw_space, avg_iterations_per_turn, avg_move_ms, max_move_ms, timeouts_over_500ms`

---

## Expected Results

| Tail Mode | $\lambda$ | Expected Win Rate | Expected `out-of-health` | Expected `snake-collision` | Expected Raw Flood-Fill Space |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `optimistic` | `0.00` | Moderate | Low | Higher | High |
| `conservative` | `0.00` | Reference | Low–moderate | Moderate | High |
| `conservative` | `0.25` *(expected best)* | Highest | Moderate | Lower | Balanced |
| `conservative` | `0.50` | Lower | Highest | Lowest | Lower (corner hugging) |
| `optimistic` | `0.25` | Moderate–high | Low–moderate | Moderate | High |

---

## Actual Results Form

- **Date**: `YYYY-MM-DD`
- **CSV Log File(s)**: `________________________________________`
- **Opponent**: `[ ] snake_random.py` `[ ] snake_blackout_mcts.py` `[ ] Optimistic UCT` `[ ] Other: ________`
- **Games per Setting**: `____` (half on port `8080`, half on port `8081`)
- **Budget**: `TOTAL_MOVE_TIME_BUDGET_SECONDS = 0.25` | `MAX_UCT_ITERATIONS = ____`

### Summary Table (2 × 3 Matrix)

| Tail Mode | $\lambda$ | Games | Wins | Losses | Draws | Win Rate (%) | `out-of-health` (%) | `snake-collision` (%) | `head-collision` (%) | Mean `avg_raw_space` | Mean Final Len | Avg / Max Move (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `conservative` | `0.00` | | | | | | | | | | | / |
| `conservative` | `0.25` | | | | | | | | | | | / |
| `conservative` | `0.50` | | | | | | | | | | | / |
| `optimistic` | `0.00` | | | | | | | | | | | / |
| `optimistic` | `0.25` | | | | | | | | | | | / |
| `optimistic` | `0.50` | | | | | | | | | | | / |

### Notes
- **Safety vs. starvation shift ($\lambda = 0.0 \to 0.5$)**: `Collisions ___% -> ___%; starvation ___% -> ___%.`
- **Best setting**: `ENEMY_TAIL_MODE = __________, UNCERTAINTY_LAMBDA = ______`
- **Observations**: `________________________________________`
