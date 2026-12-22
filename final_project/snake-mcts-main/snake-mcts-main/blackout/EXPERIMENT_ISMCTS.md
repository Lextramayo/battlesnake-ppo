# Root-Determinized Information-Set MCTS (ISMCTS)

- **Agent Script**: `blackout/snake_blackout_ismcts.py` (minimal diff from `blackout/snake_blackout_mcts.py` — search for `# CHANGE [ISMCTS]`)
- **Baseline Script**: `blackout/snake_blackout_mcts.py`
- **Quick-Test Option**: `ismcts`
- **Environment**: `11×11` `hisss` Battlesnake Blackout (`viewRadius = 5`, `500 ms` HTTP deadline, `250 ms` internal cap)

---

## Hypothesis & Minimal Change

- **What Changed**: Replaces only the flat 1-ply random rollout block in `select_move` with a shared UCT tree (`_ISMCTSNode`) searched across $K \in \{4, 8, 16\}$ root-sampled board determinizations (`sample_determinized_obstacle_sets`). Each determinization places alive occluded opponents (`head == None` or `(-1, -1)`) into valid unobserved cells beyond Manhattan `viewRadius = 5`.
- **Inspect Exact Diff**:
  ```bash
  diff -u blackout/snake_blackout_mcts.py blackout/snake_blackout_ismcts.py
  ```
- **Hypothesis**: Searching over a single partial board assumes occluded tiles are empty. Aggregating availability-weighted UCT values across $K$ plausible determinizations reduces unexpected boundary collisions and improves Blackout win rate, peaking around $K = 8$ under a `250 ms` time budget.
  - **`ISMCTS_DETERMINIZATIONS` ($K$, default `8`)**: Raising $K$ from `4` to `8` broadens belief coverage over hidden opponents and lowers boundary collisions; raising further to `16` increases sampling overhead (`avg_det_overhead_ms`) and dilutes per-determinization visit counts under a fixed time budget, flattening or slightly reducing win rate.
  - **`ISMCTS_EXPLORATION_C` ($C$, default `1.414`, float)**: Lowering $C$ (e.g., `1.414` → `0.5`) concentrates visits on early high-scoring moves, yielding deeper trees on the top branch but risking missed escape routes or premature commitment under uncertain opponent placements. Higher $C$ broadens search at the cost of shallower tactical depth.

---

## Parameters & Search Budget

Override via environment variables or edit the `DEFAULT_*` constants at the top of `blackout/snake_blackout_ismcts.py`.

| Parameter | Env Variable | Default | Suggested Values |
| :--- | :--- | :--- | :--- |
| **Determinizations ($K$)** | `ISMCTS_DETERMINIZATIONS` | `8` | `4`, `8`, `16` |
| **Exploration Constant ($C$)** | `ISMCTS_EXPLORATION_C` | `1.414` | `0.5`, `1.414`, `2.0` |
| **Time Search Budget (s)** | `TOTAL_MOVE_TIME_BUDGET_SECONDS` | `0.25` | `0.15`–`0.35` (stay `< 0.50`s) |
| **Fixed Iteration Cap per $K$** | `MAX_ITERATIONS_PER_DETERMINIZATION` | `0` (wall-clock) | `0` for time budget; e.g. `50`, `100`, `250` for fixed iterations |
| **Rollout Horizon ($H$)** | `ROLLOUT_HORIZON_STEPS` | `10` | `10`, `12`, `14` |
| **Enable CSV Logging** | `LOG_TO_CSV` | `1` | `1` (on) or `0` (off) |
| **CSV Output Directory** | `LOG_DIR` | `logs` | Any folder path |

---

## How to Run

### Quick Test (single command)

```bash
# Baseline MCTS (8080) vs. ISMCTS (8081)
ISMCTS_DETERMINIZATIONS=8 OPPONENT_TYPE=ismcts python3 blackout/quick_test_blackout.py

# Swap ports: ISMCTS (8080) vs. Baseline MCTS (8081)
ISMCTS_DETERMINIZATIONS=8 PRIMARY_TYPE=ismcts OPPONENT_TYPE=mcts python3 blackout/quick_test_blackout.py

# ISMCTS (8080) vs. Random Baseline (8081)
ISMCTS_DETERMINIZATIONS=8 PRIMARY_TYPE=ismcts OPPONENT_TYPE=random python3 blackout/quick_test_blackout.py
```

### Manual 3-Terminal Run

```bash
# Terminal 1 (change K to 4, 8, or 16)
PORT=8080 ISMCTS_DETERMINIZATIONS=8 python3 blackout/snake_blackout_ismcts.py

# Terminal 2 (opponent: blackout/snake_blackout_mcts.py or snake_random.py)
PORT=8081 python3 blackout/snake_blackout_mcts.py

# Terminal 3
python3 blackout/run_blackout_hisss.py
```

---

## CSV Log Output

Every completed game automatically appends one row on `/end` to:

```text
logs/blackout_ismcts_k<K>_<YYYYMMDD_HHMMSS>.csv
```

**Columns**:
`timestamp, game_id, turns, final_length, final_health, elimination_cause, num_determinizations, exploration_c, horizon_steps, time_budget_s, max_iters_per_det, avg_det_overhead_ms, avg_iterations_per_turn, avg_max_tree_depth, avg_move_ms, max_move_ms, timeouts_over_500ms`

- `elimination_cause` is `"alive"` when the snake survived to the end (win or draw).
- Read `Snakes alive at the end` from `run_blackout_hisss.py` to distinguish wins from draws.

---

## Expected Results

| Configuration | Expected Win Rate vs. Baseline | Expected Boundary Collisions | Expected Det. Overhead (ms/turn) | Expected Iterations / Depth (`250 ms`) |
| :--- | :--- | :--- | :--- | :--- |
| Baseline (`snake_blackout_mcts.py`) | `50%` (reference) | High | `0.00 ms` | Flat 1-ply rollouts |
| ISMCTS ($K = 4$) | `+3 to +8 pp` | Lower | `~0.1–0.3 ms` | Highest visits per determinization |
| ISMCTS ($K = 8$) *(expected best)* | `+6 to +15 pp` | Lowest / balanced | `~0.2–0.6 ms` | Best coverage vs. depth balance |
| ISMCTS ($K = 16$) | Similar or slightly below $K = 8$ | Low | `~0.5–1.5 ms` | Diluted visits per determinization |

---

## Actual Results Form

- **Date**: `YYYY-MM-DD`
- **CSV Log File(s)**: `________________________________________`
- **Opponent**: `[ ] snake_random.py` `[ ] snake_blackout_mcts.py` `[ ] Other: ________`
- **Games per $K$**: `____` (half on port `8080`, half on port `8081`)
- **Budget**: `TOTAL_MOVE_TIME_BUDGET_SECONDS = 0.25` | `MAX_ITERATIONS_PER_DETERMINIZATION = ____`

### Summary Table

| Configuration | Games | Wins | Losses | Draws | Win Rate (%) | $\Delta$pp vs. Baseline | Mean Turns | Avg Det. Overhead (ms) | Avg Iters / Turn | Avg / Max Move (ms) | Timeouts (`>500 ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | | | | | | `0.0` | | `0.00` | — | / | |
| ISMCTS ($K = 4$) | | | | | | | | | | / | |
| ISMCTS ($K = 8$) | | | | | | | | | | / | |
| ISMCTS ($K = 16$) | | | | | | | | | | / | |

### Elimination Cause Counts

| Configuration | `alive` | `snake-collision` | `head-collision` | `snake-self-collision` | `out-of-health` | `wall-collision` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | | | | | | |
| ISMCTS ($K = 4$) | | | | | | |
| ISMCTS ($K = 8$) | | | | | | |
| ISMCTS ($K = 16$) | | | | | | |

### Notes
- **Absolute & relative change (best $K$ vs. Baseline)**: `Win rate changed from ___% to ___% (___ pp, ___% relative).`
- **Observations**: `________________________________________`
