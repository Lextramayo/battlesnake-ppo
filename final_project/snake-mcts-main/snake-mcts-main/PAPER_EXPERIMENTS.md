# MCTS & UCT Experimental Design for Battlesnake and Battlesnake Blackout

This document provides the **10 single-variable experiments** (5 for the standard Battlesnake CLI MCTS snake and 5 for the `hisss` Battlesnake Blackout MCTS snake) structured directly around the **Game AI in Practice — Semester Project Guide** (`11x11` board, `500 ms` response limit, `viewRadius = 5` in Blackout, IEEE 6–8 page paper structure).

---

## 1. Quick-Start 1v1 Execution Protocol (`8080` & `8081`)

Standard CLI snakes and Blackout snakes target **different server JSON schemas and observability models** and do **not** play against each other. Instead, run compatible pairings against themselves, `snake_random.py`, or your separate Deep Reinforcement Learning (DRL) agent:

### Standard Battlesnake CLI Match (`11x11`, Full Observability)
```bash
# Terminal 1: CLI MCTS snake on port 8080
PORT=8080 python3 snake_cli_mcts.py

# Terminal 2: Simple random baseline (or second CLI MCTS / CLI DRL agent) on port 8081
PORT=8081 python3 snake_random.py

# Terminal 3: Run the 11x11 CLI match with terminal visualization (-v)
python3 run_battlesnake_cli.py
```

### Battlesnake Blackout `hisss` Match (`11x11`, `viewRadius = 5`)
```bash
# Terminal 1: Blackout MCTS snake on port 8080
PORT=8080 python3 snake_blackout_mcts.py

# Terminal 2: Simple random baseline (or second Blackout MCTS / Blackout DRL agent) on port 8081
PORT=8081 python3 snake_random.py

# Terminal 3: Run the 11x11 hisss Blackout match with terminal visualization
python3 run_blackout_hisss.py
```

---

## 2. Environment Representation & Transfer Summary (Paper Sections 3.1, 3.4, 3.5)

| Property | Battlesnake CLI (`snake_cli_mcts.py`) | Battlesnake Blackout (`snake_blackout_mcts.py`) |
| :--- | :--- | :--- |
| **Board & Deadline** | `11x11`, `500 ms` total (`250 ms` internal cap) | `11x11`, `500 ms` total (`250 ms` internal cap) |
| **Observability** | Full board state | Manhattan `viewRadius = 5` around own head |
| **Food Visibility** | All food globally visible (`{x, y}`) | Newly spawned food visible on spawn turn (`spawn_turn`), then only within `viewRadius` |
| **Occluded Snakes** | Never occluded | Outside `viewRadius`: `head: (-1, -1)`, `body: [(-1, -1)]`, `health: 0`, `length: 1` (or `None`) |
| **Tail Assumption** | Exact: tail released if `health < 100` and `length > 2` for all snakes | Exact for self; **conservative** (entire visible enemy body treated as obstacle) |
| **Fallback on Timeout** | Best heuristic move if `< 150 ms` left; `up` if trapped | Best heuristic move if `< 150 ms` left; `up` if trapped |

---

## 3. Five Experiments for the Battlesnake CLI MCTS Snake (`snake_cli_mcts.py`)

Per **Section 4.1** of the Project Guide, each experiment modifies **one single component** while keeping board size (`11x11`), time limit (`500 ms`), heuristic weights, and opponent pool constant.

### CLI Experiment 1: Search Budget Scaling (`10, 50, 100, 500, 1000` Rollout Iterations)
- **Project Guide Link**: Chapter 1 (*"How does increasing the search budget affect playing strength and decision time?"*) & Section 4.1 example.
- **Hypothesis**: Increasing fixed rollout budget from `10` to `500` iterations reduces dead-end traps and raises win rate monotonically, but `1000` iterations risks exceeding the `500 ms` HTTP deadline on dense boards or yields diminishing tactical returns beyond `500` iterations.
- **Single Algorithmic Change**: Replace the wall-clock rollout cap (`rollout_budget_per_candidate_seconds = 0.040`) with a deterministic iteration budget $N \in \{10, 50, 100, 500, 1000\}$ split across the top candidate moves.
- **Evaluation Metrics**: Win rate (%), mean survival turns, apples eaten per game, mean/95th-percentile `/move` latency (ms), and timeout violation rate (`> 500 ms`).
- **Expected Outcomes**:
  - Steep win-rate and survival gains between `10 → 100 → 500` iterations as short random rollouts uncover self-enclosure traps missed by 1-step flood fill.
  - Sub-linear improvement from `500 → 1000` iterations paired with higher latency variance, creating a clear Pareto knee around `100–500` iterations (ideal for a *Win Rate vs. Search Budget* figure in Chapter 5).

### CLI Experiment 2: Rollout Horizon Trade-Off (`10, 12, 14` Playout Steps under Fixed Time Budget)
- **Project Guide Link**: Section 4.1 (*"MCTS using a horizon of 10, 12, 14 to evaluate the trade-off between search depth and number of feasible iterations within a given timeframe"*).
- **Hypothesis**: Increasing rollout horizon $H \in \{10, 12, 14\}$ under the fixed `40 ms` per-branch budget improves long-corridor trap detection for longer snakes (`length >= 8`), but reduces total completed simulations per turn, increasing Monte Carlo variance in open-board early game.
- **Single Algorithmic Change**: Vary `rollout_horizon_steps` across `{10, 12, 14}` (and optionally `8` as a shorter reference) while keeping `rollout_budget_per_candidate_seconds = 0.040` fixed.
- **Evaluation Metrics**: Completed simulations per move, win rate, self-collision rate (`snake-self-collision`), and mean final snake length.
- **Expected Outcomes**:
  - Completed simulation count drops roughly inversely with horizon length (`~15–30%` fewer simulations at $H=14$ vs. $H=10$).
  - $H=12$ achieves the best balance—cutting mid/late-game self-enclosure losses compared to $H=10$ without starving early-game sample count like $H=14$.

### CLI Experiment 3: Flat 1-Ply Rollouts → Full UCB1 Tree Search with Exploration Constant ($C$) Sweep
- **Project Guide Link**: Section 3.4 (*selection method, search budget*) & Chapter 1.
- **Hypothesis**: Replacing the baseline's flat 1-ply rollouts (which only evaluate the top-3 root directions via independent random walks) with a multi-ply **UCB1 search tree** focuses search effort on critical tactical continuations and outperforms flat Monte Carlo when $C$ is properly tuned ($C \in \{0.5, \sqrt{2}, 2.0\}$).
- **Single Algorithmic Change**: Build explicit tree nodes storing `(visit_count, total_reward)` and select child branches recursively using:
  $$\text{UCB1}(s, a) = \bar{Q}(s, a) + C \sqrt{\frac{\ln N(s)}{N(s, a)}}$$
  before running a 10-step rollout from the expanded leaf, testing $C \in \{0.5, 1.414, 2.0\}$.
- **Evaluation Metrics**: Win rate vs. baseline, average tree depth reached within `250 ms`, head-to-head / corner survival rate, and branching efficiency.
- **Expected Outcomes**:
  - Too small $C = 0.5$ over-exploits the initial heuristic favorite and misses counter-intuitive escape paths.
  - $C = \sqrt{2}$ (or slightly lower $C \approx 1.0$) outperforms the flat-rollout baseline in tight tactical corridors where a single forced turn at ply 2 or 3 determines survival.
  - Too large $C = 2.0$ spreads visits thinly across suboptimal branches, degrading depth and slightly lowering win rate under the `250 ms` cap.

### CLI Experiment 4: Single-Agent Playouts → Decoupled UCT (DUCT) Simultaneous Opponent Modeling
- **Project Guide Link**: Chapter 2 (*simultaneous moves*) & Section 3.4 (*rollout/simulation function*).
- **Hypothesis**: Because Battlesnake is a **simultaneous-move** game, simulating only our own snake while holding opponent bodies static causes optimistic overestimation of contested food and head-to-head corridors. Modeling opponent moves via **Decoupled UCT (DUCT)** in the tree will significantly reduce `head-collision` and `snake-collision` deaths.
- **Single Algorithmic Change**: Maintain independent UCB1 statistics per joint turn for the ego snake and nearest threat opponent (or sample safe opponent moves simultaneously during tree expansion and rollout steps).
- **Evaluation Metrics**: Elimination cause distribution (`head-collision` vs. `snake-collision` vs. `out-of-health`), overall win rate against aggressive/MCTS opponents, and simulation throughput per `250 ms`.
- **Expected Outcomes**:
  - Dramatic reduction in head-to-head collisions and contested-apple deaths in 1v1 and 4-player CLI matches.
  - Moderate drop in raw tree iterations per second due to simulating opponent legal-move checks, creating a measurable trade-off between **model fidelity** and **search throughput** (ideal for Chapter 5 discussion).

### CLI Experiment 5: Uniform Random Playouts → Flood-Fill-Guided $\epsilon$-Greedy Rollout Policy
- **Project Guide Link**: Section 3.4 (*"rule-based agent rollouts"*).
- **Hypothesis**: Uniform random rollouts frequently step into immediate 1-tile dead ends (`reachable_space == 1`), adding noise to survival estimates. Using an $\epsilon$-greedy playout policy ($\epsilon = 0.2$ random, $0.8$ biased toward moves preserving $> 1$ exit / higher local freedom) reduces estimator variance and improves win rate at fixed iteration budgets.
- **Single Algorithmic Change**: Replace `random.choice(valid_rollout_next_coordinates)` in the simulation loop with a lightweight 1-step degree check (preferring neighbors with $\ge 2$ free onward exits with probability $1 - \epsilon$).
- **Evaluation Metrics**: Rollout variance across identical board states, win rate at fixed `100`-iteration budget, simulation speed (rollouts/ms), and survival duration.
- **Expected Outcomes**:
  - Higher survival signal separation between truly open branches and deceptive dead-end pockets at low iteration counts (`50–100` rollouts).
  - Slightly slower per-rollout execution (`~15–25%` fewer total rollouts under fixed wall-clock time), testing whether **informed playouts** beat **brute-force random playout volume**.

---

## 4. Five Experiments for the Battlesnake Blackout MCTS Snake (`snake_blackout_mcts.py`)

Per **Section 3.5** (*Transfer to Battlesnakes Blackout*) and **Chapter 5** of the Project Guide, these experiments distinguish **necessary transfer changes** from **performance-recovery adaptations** and quantify both absolute and relative performance drops.

### Blackout Experiment 1: Full-to-Blackout Transfer Baseline Quantification (`MCTS_fo` vs. `MCTS_po`)
- **Project Guide Link**: Purpose of the Project & Chapter 5 (*"Report the absolute performance in both environments and the difference. Avoid reporting only a percentage change without its underlying values."*).
- **Hypothesis**: Restricting visibility to `viewRadius = 5` and removing global opponent/tail knowledge causes a measurable win-rate and survival-turn drop relative to full-observability CLI MCTS (`MCTS_fo`), primarily driven by late-game starvation and unexpected collisions at the `viewRadius` boundary.
- **Single Controlled Comparison**: Evaluate the baseline `CliMonteCarloTreeSearchAgent` (`MCTS_fo`) in the CLI environment vs. `BlackoutMonteCarloTreeSearchAgent` (`MCTS_po`) in `hisss` Blackout against identical baseline opponents (`snake_random.py` / self-play), holding `11x11` board size, `250 ms` budget, and `H = 10` constant.
- **Evaluation Metrics**: Absolute win rate in CLI vs. Blackout, percentage-point difference ($\Delta\text{pp}$), relative reduction ($\Delta\%$), mean survival turns, apples eaten, and elimination cause shifts (`out-of-health` vs. `head-collision`).
- **Expected Outcomes**:
  - Clear quantified transfer gap (e.g., an expected drop in win rate and apples per game when food beyond `viewRadius = 5` becomes hidden after its spawn turn), establishing the exact benchmark that Blackout Experiments 2–5 aim to recover.

### Blackout Experiment 2: Flat Heuristic+Rollouts → Root-Determinized Information-Set MCTS (ISMCTS)
- **Project Guide Link**: Section 3.5 (*"Sampling several complete states consistent with the available observations and searching across them (Info Set MCTS)"*).
- **Hypothesis**: Searching over a single partial board assumes occluded tiles outside `viewRadius = 5` are empty, causing overconfident paths into unobservable opponent bodies. Sampling $K \in \{4, 8, 16\}$ plausible complete board determinizations consistent with the `viewRadius = 5` mask and aggregating UCT move values across determinizations will significantly recover Blackout win rate.
- **Single Algorithmic Change**: At the root of each turn, generate $K$ determinized states by placing any unlocated/occluded opponent (`head == (-1, -1)`) in valid unobserved cells outside `viewRadius = 5`, run a shared UCT search across determinizations, and select the move maximizing average root visit count / value.
- **Evaluation Metrics**: Win rate recovery ($\Delta\text{pp}$ relative to Blackout Baseline), unexpected boundary collision rate, determinization overhead (ms), and deadline compliance (`< 500 ms`).
- **Expected Outcomes**:
  - Fewer catastrophic collisions immediately after an opponent enters `viewRadius = 5`.
  - Best recovery at $K = 8$ determinizations; $K = 16$ may dilute per-tree depth under the `250 ms` time budget.

### Blackout Experiment 3: Conservative vs. Optimistic Hidden-Opponent & Frontier Uncertainty Assumptions (Uncertainty-Penalized UCT)
- **Project Guide Link**: Section 3.5 (*"Penalising actions that depend on uncertain cells being empty"* & *"Comparing optimistic and conservative assumptions about hidden opponents"*).
- **Hypothesis**: Adding an explicit uncertainty penalty $\lambda \cdot U(\text{cell})$ in UCB1 selection and flood-fill for unobservable cells beyond `viewRadius = 5` (and comparing conservative enemy-tail blocking vs. optimistic enemy-tail release) exposes a clear trade-off between **ambush safety** and **space starvation**.
- **Single Algorithmic Change**: Parameterize two uncertainty modes under the same UCT framework: (a) conservative obstacle treatment for visible enemy tails + uncertainty penalty $\lambda \in \{0.0, 0.25, 0.5\}$ on rollout steps crossing outside `viewRadius = 5`, versus (b) optimistic tail release and zero frontier penalty.
- **Evaluation Metrics**: Win rate, `out-of-health` starvation rate vs. `snake-collision` rate, average reachable flood-fill space claimed, and final snake length.
- **Expected Outcomes**:
  - Overly conservative penalties ($\lambda = 0.5$) avoid collisions early but cause the snake to hug known safe corners and starve (`out-of-health`) or get boxed in.
  - Moderate uncertainty penalization ($\lambda = 0.25$) with conservative enemy tails outperforms pure optimism in multi-snake Blackout play by preventing blind sprints into unobservable `viewRadius` edges.

### Blackout Experiment 4: Unweighted Persistent Food Memory → `spawn_turn`-Aware Exponential Decay Belief
- **Project Guide Link**: Section 3.5 (*"Remembering previously observed..."* & Project Guide Table: *"Newly spawned food is globally visible for its spawning turn; subsequently subject to visibility limits"*).
- **Hypothesis**: The baseline Blackout agent stores remembered food indefinitely until the snake walks within `viewRadius = 5` to verify it is gone—causing futile long detours toward apples already eaten by hidden opponents. Weighting remembered food utility by exponential temporal decay $w(f) = \exp(-\gamma \cdot (t_{\text{now}} - t_{\text{observed/spawn}}))$ using `spawn_turn` and last-seen turn improves foraging efficiency and reduces starvation deaths.
- **Single Algorithmic Change**: Replace binary presence in `persistent_food_coordinates_by_game_id` with `(spawn_turn, last_seen_turn)` metadata and scale the food heuristic / rollout reward by $w(f) = \exp(-\gamma \cdot \Delta t)$ for $\gamma \in \{0.0, 0.05, 0.15\}$.
- **Evaluation Metrics**: Apples collected per game, wasted turns spent traveling to vanished remembered food, `out-of-health` elimination rate, and overall win rate.
- **Expected Outcomes**:
  - $\gamma = 0.05$ eliminates stale-food chasing loops while still guiding the snake toward recently spawned apples outside `viewRadius = 5`.
  - $\gamma = 0.15$ forgets distant food too aggressively when health is low (`health < 40`), slightly increasing starvation risk.

### Blackout Experiment 5: Static UCT Exploration ($C$) → Information-Gain Scouting Bonus for `viewRadius = 5` Coverage
- **Project Guide Link**: Section 3.5 & Chapter 1 (*information gathering under partial observability*).
- **Hypothesis**: When health is safe (`health >= 50`), augmenting the UCT exploration bonus with an **information-gain term** proportional to newly revealed unobserved cells (`newly_covered_cells_in_view_radius`) helps the snake maintain fresher maps of food and opponent locations, improving mid-game positioning over static $C$.
- **Single Algorithmic Change**: Add an intrinsic exploration term $\beta \cdot \text{InfoGain}(s, a)$ to UCB1 child selection only when `you.health >= 50` (testing $\beta \in \{0.0, 0.1, 0.3\}$), where $\text{InfoGain}$ counts cells entering `viewRadius = 5` that have not been observed for $> K$ turns.
- **Evaluation Metrics**: Average board staleness (turns since cell last observed), apples discovered per 50 turns, win rate, and boundary-ambush rate.
- **Expected Outcomes**:
  - $\beta = 0.1$ improves active board awareness and food discovery without sacrificing tactical safety.
  - Excessive scouting ($\beta = 0.3$) lures the snake away from central safe zones toward empty corners solely for map coverage, reducing late-game survival.

---

## 5. Checklist for Your IEEE Paper (Chapter 5 & 7)

1. **Always report absolute + relative transfer drops**: e.g., *"Win rate decreased from $X\%$ in Battlesnakes CLI to $Y\%$ in Battlesnakes Blackout, a drop of $(X - Y)$ percentage points (a relative reduction of $\frac{X-Y}{X} \times 100\%$)."*
2. **Plot 4 core figures** recommended in the Project Guide:
   - Win rate vs. Search Budget (CLI Exp. 1)
   - Horizon vs. Completed Iterations & Latency (CLI Exp. 2)
   - Full-Observability vs. Blackout Adaptations Comparison (Blackout Exp. 1–5)
   - `/move` Decision-Time Distribution against the `500 ms` deadline
3. **Report repeated runs**: Run multiple games per configuration (switching ports `8080`/`8081` or seeds) and report mean $\pm$ standard error or win-rate confidence intervals rather than single-game anecdotes.
