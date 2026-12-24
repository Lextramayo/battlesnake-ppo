# Battlesnake PPO agent (Battlesnakes and Battlesnakes Blackout)

A deep reinforcement learning snake for the Game AI in Practice semester project. It is trained with
PPO (MaskablePPO from sb3-contrib) on the Project Guide setting: 11x11 board, 4-snake free-for-all against
3 different opponents, 500 ms per move, with the full board visible (**Battlesnakes**) or only cells within
5 tiles of the head (**Battlesnakes Blackout**).

**Battle model (11 Dec):** `ppo:model=final_project/runs_ppo/ppoL_3m_s0/best.zip,safety=2`
**Final result** (500 new games per board on seeds 30000+ against rule, space and random_safe, `--enforce-timeout`):
1.15 points per game and 38% wins on the full board, 1.20 and 47% in Blackout, no timeouts. The same model plays
both boards. (The 200-game round on seeds 20000+, 1.22 / 1.18, was used to choose the model, so it is reported
under model selection, not as the final result.)
Previous battle model: `ppo:model=final_project/runs_ppo/ppo2_po_s0/selfplay/snap_900000.zip,safety=1` (1.03 / 1.20 points).

Every command below runs from this folder (the repository root) with `python -m final_project.<module>`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m unittest discover -s final_project/tests -t .
```

If Windows blocks `.venv\Scripts\activate` (for example a script-signing or certificate error on `Activate.ps1`),
skip it and call the venv's Python directly, e.g. `.venv\Scripts\python.exe -m final_project.evaluate ...`.

## Quick start

```bash
# Play the battle model against the baselines, full board and Blackout, 100 games each
python -m final_project.evaluate --agents "ppo:model=final_project/runs_ppo/ppoL_3m_s0/best.zip,safety=2" rule space random_safe --games 100 --radius full blackout --enforce-timeout

# Serve it over the Battlesnake HTTP API (for the battle or the official CLI)
python -m final_project.serve --agent "ppo:model=final_project/runs_ppo/ppoL_3m_s0/best.zip,safety=2" --port 8000

# Train a new model (version 2 settings; 1M steps take about 45 minutes on 8 CPU processes)
python -m final_project.blackout.train_ppo --name ppo_new_s0 --env course --radius blackout --frames 3 --seed 0 --steps 1000000 --self-play-every 100000 --self-play-prob 0.3 --reward-step 0.002 --reward-space 0.01 --reward-h2h 0.3 --reward-food 0.1

# Learning curves from the saved runs (PNG + PDF in final_project/results/figures/)
python -m final_project.blackout.plot_curves
```

### Watch games live in the browser

1. Download `battlesnake_1.2.3_Windows_x86_64.tar.gz` from
   https://github.com/BattlesnakeOfficial/rules/releases and unpack it (it is git-ignored):
   `mkdir battlesnake; tar -xzf $HOME\Downloads\battlesnake_1.2.3_Windows_x86_64.tar.gz -C battlesnake`
2. Serve the snakes, one terminal each:
   ```bash
   python -m final_project.serve --agent "ppo:model=final_project/runs_ppo/ppoL_3m_s0/best.zip,safety=2" --port 8000
   python -m final_project.serve --agent rule --port 8001
   python -m final_project.serve --agent space --port 8002
   python -m final_project.serve --agent random_safe --port 8003
   ```
3. Play a game; a browser tab shows it:
   ```bash
   battlesnake\battlesnake.exe play -W 11 -H 11 --name ppo --url http://127.0.0.1:8000 --name rule --url http://127.0.0.1:8001 --name space --url http://127.0.0.1:8002 --name random --url http://127.0.0.1:8003 --browser
   ```

The official CLI has no Blackout mode: add `--radius blackout` to the PPO `serve` line so the snake plays with
a 5-tile view while the browser still shows the whole board. Do not watch games while an evaluation runs with
`--enforce-timeout` (they share the CPU).

## Repository layout

| Path | What it is |
| --- | --- |
| `final_project/blackout/` | **The PPO agent** |
| `  common.py` | Reads a /move request into a `View`; `FogMemory`; safe moves, blocked cells, head danger, flood fill |
| `  encode.py` | Network input: head-centred grids (14 channels + 3 per extra frame), `FrameHistory`, action mask |
| `  network.py` | `BlackoutCNN` feature extractor and policy/value heads |
| `  course_env.py` | Gymnasium training env on the course engine (11x11, full or Blackout, 3 different opponents, rewards, self-play seats) |
| `  hisss_env.py` | Older 15x15 env on the hisss simulator (also defines the default rewards) |
| `  opponents.py` | Training opponents and the self-play `OpponentPool` |
| `  train_ppo.py` | Training script (MaskablePPO, 8 parallel envs, checks every 100k steps, self-play snapshots, warm start) |
| `  evaluate_ppo.py` | Quick evaluation inside the training env |
| `  eval_100.py` | 100-game evaluation of saved models (rule, space, random_safe; seeds 10000+; no safety filter), appends to `results/eval100.csv` |
| `  eval_heldout.py` | Plays saved PPO models against opponents they never trained against (default `mcts dqn_fo random`, 50 games per board, seeds 10000+) |
| `  test_h2h_risk.py` | Tests for the head-on risk penalty (run with `python -m pytest`; pytest is not in `requirements.txt`) |
| `  ppo_agent.py` | `PPOAgent` for live play, with the optional play-time safety filter (`safety=1`, or `safety=2` to also look 2 moves ahead) |
| `  plot_curves.py` | Learning-curve figures from `progress.csv` |
| `  README.md` | Step-by-step notes on the PPO design |
| `final_project/agents/` | Agent interface and registry (`make_agent("name:key=value")`); `ppo_agent.py` registers `ppo`; `baselines.py` (random, random_safe, space), `legacy.py` (rule), `mcts_agent.py` and `dqn_agent.py` as opponents; `http_agent.py` plays any Battlesnake server by URL (the MCTS team's snakes) |
| `final_project/core/` | Battlesnake rules engine, Blackout visibility, board helpers, memory and features used by the opponents |
| `final_project/sim/` | Plays one seeded local game between any agents |
| `final_project/rl/network.py` | Loader for the DQN opponent's network |
| `final_project/evaluate.py` | Many-game evaluation: win rate, placement, length, death causes, ms per move, CSV output |
| `final_project/serve.py` | Serves any agent over the Battlesnake HTTP API |
| `final_project/models/` | DQN opponent models (`dqn_fo`, `dqn_po`) for held-out evaluation |
| `final_project/tests/` | `test_blackout.py`: encoder, memory, frames, envs, warm start, safety filter; `test_http_agent.py`: the `http` agent |
| `final_project/runs_ppo/` | Trained models: `best.zip`, `progress.csv`, `args.json` per run |
| `final_project/results/` | Evaluation CSVs and figures |
| `final_project/run_ppo_vs_mcts.ps1` | Windows script: PPO models against the final MCTS snake (edit the paths in its SETTINGS block first) |
| `final_project/snake-mcts-main/` | Copy of the MCTS team's code, used by `run_ppo_vs_mcts.ps1` |
| `1_rule_based/` | The rule-based opponent (`rule`) |

`agents/mcts_agent.py` is an early MCTS opponent, kept for training and held-out tests. The MCTS team's
real agents live in their own repo ([ANicon111/snake-mcts](https://github.com/ANicon111/snake-mcts)) and run
as web servers; play them here with the `http` agent (see *Shared evaluation with the MCTS team*).

## Where to make changes

Testing needs no code changes: training and evaluation are controlled by command-line flags. Code changes
belong in `final_project/blackout/` (plus a test).

| To change | Edit | Notes |
| --- | --- | --- |
| A new kind of reward | `course_env.py` `step()` (where the reward is summed), a new `--reward-...` flag in `train_ppo.py`, its default (0) in `DEFAULT_REWARDS` in `hisss_env.py` | Default 0 keeps old runs reproducible |
| What the snake sees | `encode.py`: `CHANNELS` and `encode()` | Change `ENCODING_VERSION` so old models are not loaded with the wrong input |
| The network | `network.py`: `BlackoutCNN`, `POLICY_KWARGS` | |
| Play-time safety rules | `ppo_agent.py`: `safety_mask()`, `lookahead_mask()` | Add new levels (e.g. `safety=3`); keep `safety=0` and `safety=1` unchanged |
| Opponent types | `opponents.py` (most opponent changes are just `--pool` / self-play flags) | |
| Tests | `tests/test_blackout.py` | One test per new feature; run all tests before pushing |

Flags only, no code: `--steps`, `--frames`, `--reward-food/step/space/h2h`, `--lr`, `--batch`, `--epochs`,
`--ent-coef`, `--gamma`, `--self-play-every/prob/keep`, `--pool`, `--init-from`, `--radius full|blackout`, `--seed`.

Do not edit `core/`, `sim/`, `evaluate.py`, `serve.py` or the other agents: they are the shared rules and the
measuring tool, and changing them makes new results incomparable with earlier ones and with MCTS.

Rules for experiments: give runs your own prefix (`ppoL_...`, `ppoA_...`, `ppoB_...`) and never overwrite `ppo_fo_*` or
`ppo2_*`; change one thing per experiment; train 3 seeds; evaluate with 100 games on seeds 10000+ against
rule, space, random_safe with `--radius full blackout --enforce-timeout --csv <name>.csv`, and compare with
version 2 evaluated on the same computer.

## Trained models

| Run | Trained on | Settings | Seeds |
| --- | --- | --- | --- |
| `ppo_fo_s0..s2` | Full board | Version 1: apple reward 0.02 | 0, 1, 2 |
| `ppo2_fo_s0..s2` | Full board | Version 2: apple reward 0.1, 1 frame | 0, 1, 2 |
| `ppo2_po_s0..s2` | Blackout | Version 2: apple reward 0.1, 3 frames | 0, 1, 2 |
| `ppoL_3m_s0..s2` | Blackout | Version 2 Blackout, only `--steps 3000000` changed | 0, 1, 2 |

Anja's runs (22-23 December). These use their own settings, not version 2: apple reward 0.02, no self-play, and
(except the ablation) no space, survival or head-to-head reward. Compare them only with each other.

| Run | Trained on | Settings | Seeds |
| --- | --- | --- | --- |
| `ppoA_s0..s2` | Blackout | Control for the penalty runs: 750k steps, no head-on risk penalty | 0, 1, 2 |
| `ppoA_h2hrisk_s0..s2` | Blackout | Same as `ppoA_s`, plus `--reward-h2h-risk 0.02` | 0, 1, 2 |
| `ppoA_ft_s0..s2` | Blackout | Fine-tuned from `ppo2_fo_sX/best.zip` for 300k steps, 1 frame | 0, 1, 2 |
| `ppoA_f1_s0..s2` | Blackout | Control for the fine-tune: 300k steps from scratch, 1 frame | 0, 1, 2 |
| `ppoA_abl_all_s0..s2` | Blackout | Ablation baseline: 300k steps, 1 frame, survival 0.002, space 0.01, head-to-head 0.3 | 0, 1, 2 |
| `ppoA_abl_nostep_s0..s2` | Blackout | As `ppoA_abl_all`, survival reward off | 0, 1, 2 |
| `ppoA_abl_nospace_s0..s2` | Blackout | As `ppoA_abl_all`, space reward off | 0, 1, 2 |
| `ppoA_abl_noh2h_s0..s2` | Blackout | As `ppoA_abl_all`, head-to-head reward off | 0, 1, 2 |

`ppoL_3m_s2_stopped` is an interrupted run, kept locally only (not used).

All runs (3M runs: 3M steps), 8 parallel envs, self-play snapshot every 100k steps (seat probability 0.3),
rewards placement {1: +1.0, 2: +0.4, 3: -0.6, 4: -1.0}, survival 0.002/turn, space 0.01, head-to-head win 0.3.
Exact settings are in each run's `args.json`. Note: `args.json` says `"board": 15`; that is the encoder's
grid size (the network is built for boards up to 15x15). The games themselves are 11x11 (`--board` 11).

## Results (100 games per model on seeds 10000+, mean over 3 seeds, points: 2 win / 1 second)

| Model group | Full board | Blackout |
| --- | --- | --- |
| Version 1 full (`ppo_fo`) | 0.79 | 0.48 |
| Version 2 full (`ppo2_fo`) | 0.68 | 0.68 |
| Version 2 Blackout (`ppo2_po`) | 0.56 | 0.75 |
| Version 2 full + safety filter | 0.90 | 0.95 |
| Version 2 Blackout + safety filter | 0.77 | 0.95 |

Raw results: `final_project/results/eval_*.csv`, `safety_test/`, `select/` (48 checkpoints) and `confirm/`
(top 4 on 200 new games). Games are not bit-for-bit repeatable, not even on one machine: `--seed` fixes the
board, spawns and food, but the `rule`, `space` and `random_safe` opponents make random choices that it does not
control. Compare models evaluated on the same machine in the same round, and use enough games.

### 3M-step runs and safety levels (11 December, same PC, 100 games per board on seeds 10000+, mean of 3 seeds)

| Model group | `safety=0` full / Blackout | `safety=1` | `safety=2` |
| --- | --- | --- | --- |
| Version 2 full (`ppo2_fo`, 1M) | 0.73 / 0.63 | 0.88 / 0.94 | 1.05 / 0.90 |
| Version 2 Blackout (`ppo2_po`, 1M) | 0.64 / 0.65 | 0.76 / 0.95 | 0.86 / 0.91 |
| Version 2 Blackout, 3M steps (`ppoL_3m`, `best.zip`) | 0.70 / 0.83 | 1.00 / 0.96 | 1.06 / 1.01 |

The table above (1 December) and this one were run on different machines, so compare within a table.
`safety=2` is slightly better than `safety=1` on average (within the noise, about 0.1), and 3M steps beat 1M;
the learning curves level off around 1.5M steps.

Model selection for the 3M runs: snapshots at 1.5M, 2M, 2.5M and 3M steps of all 3 seeds with `safety=2`
(`results/select3m/`, 100 games per board), then the top 4 on 200 new games, seeds 20000+ (`results/confirm3m/`):

| Candidate | Full board | Blackout | Average |
| --- | --- | --- | --- |
| **`ppoL_3m_s0/best.zip`** | **1.22** (44% wins) | **1.18** (44%) | **1.20** |
| `ppoL_3m_s0` snapshot 3.0M | 1.08 (36%) | 1.18 (45%) | 1.13 |
| `ppoL_3m_s0` snapshot 2.0M | 1.13 (41%) | 1.10 (40%) | 1.12 |
| `ppoL_3m_s2` snapshot 1.5M | 0.98 (26%) | 0.96 (28%) | 0.97 |

The 3.0M snapshot led the first round (1.17) but dropped on new games, as the 800k snapshot did in the 1M
round: always confirm on unseen seeds. Battle model deaths (200 games per board): head-to-head 44 full / 64
Blackout, self-collision after being trapped 30 / 21, alive at the end 88 / 89.

### Final evaluation of the battle model (24 December, `results/battle_check.csv`)

`ppoL_3m_s0/best.zip,safety=2` against rule, space and random_safe, 500 new games per board on seeds 30000+
(not used for training or selection), `--enforce-timeout`:

| Agent | Full board: points / wins / mean place | Blackout: points / wins / mean place |
| --- | --- | --- |
| **PPO battle model** | **1.15** / 38.4% / 1.86 | **1.20** / 46.6% / 1.83 |
| rule | 0.93 / 34.0% / 2.14 | 1.03 / 34.2% / 2.02 |
| space | 0.81 / 26.2% / 2.25 | 0.69 / 18.4% / 2.43 |
| random_safe | 0.05 / 0.2% / 3.74 | 0.04 / 0.0% / 3.72 |

In Blackout the battle model took 1.6 ms per move on average and 23 ms at most, with no timeouts or errors;
it survived 233 of 500 games and died in 157 head-to-head collisions and 50 self-collisions.
These are the numbers to quote as the final PPO result (4.2); the 200-game round above was part of selection.

### Final evaluation of the MCTS snakes (24 December, `results/mcts_final_full.csv`, `results/mcts_final_blackout.csv`)

The MCTS half of 4.2: the MCTS team's snakes, played as `http` agents against the same three opponents (rule,
space, random_safe), 100 games per board on seeds 30000-30099, `--enforce-timeout`. Full board:
`CLI_MCTS/snake_cli_combined.py`; Blackout: `blackout/snake_blackout_combined.py`. The PPO rows repeat the
500-game result above.

| Agent | Board | Games | Points | Wins | Mean place | Turns survived | ms per move: mean / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **PPO battle model** | Full | 500 | **1.15** | 38.4% | 1.86 | 163.6 | 1.2 / 13 |
| **MCTS combined** | Full | 100 | **0.85** | 25.0% | 2.22 | 127.1 | 232 / 286 |
| **PPO battle model** | Blackout | 500 | **1.20** | 46.6% | 1.83 | 140.5 | 1.6 / 23 |
| **MCTS combined** | Blackout | 100 | **1.15** | 44.0% | 1.86 | 127.5 | 227 / 300 |

- No timeouts or errors in any of these games.
- On the full board PPO scores 0.30 points more per game (95% interval about 0.13 to 0.47). In Blackout the
  difference (0.05, plus or minus 0.18) is within the noise.
- PPO and MCTS did not play each other here: each was the fourth snake in its own games against the baselines.
- MCTS deaths: 42 head-to-head and 20 self-collisions on the full board (25 games survived), 16 and 22 in
  Blackout (44 survived).
- Points: a tied place is stored as a fraction (1.5, 2.5) and scores 0, so do not round `placement`.
- To confirm with Alexander: that `snake_cli_combined.py` is the MCTS team's final full-board snake (UCB1 came
  first in their own 1 vs 1 tournament). If it is not, rerun the full board with the right one.

### Anja's runs: 100-game evaluation (23 December, `results/eval100.csv`)

100 games per board on seeds 10000+ against rule, space and random_safe, no safety filter, mean of 3 seeds
(single seeds in the CSV). Made with `blackout/eval_100.py`; a summary is in
`results/PPO Blackout Experiments 100-Game Evaluation Results.pdf`.

| Group | Full board | Blackout |
| --- | --- | --- |
| `ppoA_s` (750k, no penalty) | 0.47 | 0.55 |
| `ppoA_h2hrisk` (750k, penalty 0.02) | 0.56 | 0.53 |
| `ppoA_f1` (300k from scratch, 1 frame) | 0.42 | 0.50 |
| `ppoA_ft` (300k fine-tune from `ppo2_fo`) | **0.74** | **0.68** |
| `ppo2_fo` (the source models, no fine-tune) | 0.75 | 0.69 |
| `ppoA_abl_all` (300k, all rewards) | - | 0.40 |
| `ppoA_abl_nostep` (survival off) | - | 0.51 |
| `ppoA_abl_nospace` (space off) | - | 0.48 |
| `ppoA_abl_noh2h` (head-to-head off) | - | 0.45 |

- **Fine-tuning:** in the same 300k steps (about 30 minutes), fine-tuning the full-board model beats training
  from scratch by 0.18 points in Blackout and 0.32 on the full board. It ends level with the source models,
  so the 300k steps of Blackout training kept the full-board skill but did not add to it.
- **Head-on penalty:** no clear effect (differences within the noise of about 0.1).
- **Ablation:** turning off any one reward did not make the agent worse; single seeds range from 0.32 to 0.66,
  so at 300k steps these differences are mostly noise.

Against the final MCTS snake, `dqn_fo` and `random` (50 games per board, `results/ppo_vs_final_mcts.csv`):
`ppo2_fo` scored 0.52-0.62 on the full board and 0.36-0.60 in Blackout; `ppoA_ft` scored 0.52-0.58 and 0.34-0.52.

## Progress so far (1 December)

- [x] Course-format training env (11x11, 4 snakes, 3 different opponents, full board and Blackout)
- [x] Self-play opponent pool and reward shaping (placement first, plus apple, survival, space, head-to-head)
- [x] Memory under fog: fog-memory channels and frame stacking (`--frames`)
- [x] Version 1 (apple 0.02) and version 2 (apple 0.1) trained, 3 seeds each, full board and Blackout
- [x] 100-game evaluations of all 9 models on both boards
- [x] Play-time safety filter (`safety=1`): roughly doubles the win rate
- [x] Model selection: 48 checkpoints tested, top 4 confirmed on 200 new games; battle model chosen
- [x] Learning-curve figures; tests for every component

Since then (10 December):

- [x] `http` agent: plays the MCTS team's snake servers by URL in 4-snake games (see *Shared evaluation with the MCTS team*)
- [x] `safety=2`: the `safety=1` filter plus a 2-move lookahead (see *Safety filter levels*), evaluated on all models
- [x] 3M-step Blackout runs `ppoL_3m_s0..s2` trained and evaluated with safety 0/1/2

Since then (11 December):

- [x] 3M model selection (12 snapshots) and confirmation (top 4 on 200 new games); new battle model `ppoL_3m_s0/best.zip,safety=2`
- [x] Battle setup tested live with `serve.py` and the official CLI in the browser (about 4 ms per move)

Findings: the bigger apple reward fixed Blackout (0.48 to 0.69 points per game) but not the full board; a
model trained in Blackout is best in Blackout; a full-board model transfers to Blackout without loss; the
40-game training checks overstate scores; the main remaining weakness is losing head-to-head fights.

## To do: work split (PPO team: Lexine, Anja, Dino)

Each person has one code change, about 7 hours of training (run overnight, one run at a time per computer)
and a share of the report. Use your own run prefix so nobody overwrites anyone else's runs.

| | Lexine (`ppoL_`) | Anja (`ppoA_`) | Dino (`ppoB_`) |
| --- | --- | --- | --- |
| Theme | Battle, model selection, longer training | Fighting and transfer | Memory and safety in training |
| Code change | 2-move safety filter (`safety=2`) | Head-on risk penalty reward | Safety filter applied during training |
| Training | 3M-step runs, 3 seeds (about 7 h) | Penalty runs + fine-tuning + reward ablation (about 7 h) | Frames 1 and 5 + train-with-filter (about 7 h) |
| Report | Abstract, 3.5 Transfer (PPO), 4.1 Training and model selection (PPO), submission zip | Ch. 1 Introduction, 3.3 Deep RL agent, PPO sentences in Ch. 2 | 4.2 Absolute performance, Ch. 5 PPO results |

### Lexine
- [x] Agree the research questions with Anja and the MCTS team (Nicon, Alexander)
- [x] Code: add `safety=2` to `safety_mask()` in `blackout/ppo_agent.py` (look 2 moves ahead for longer heads),
      with a test (`TestSafetyLookahead`, 4 tests)
- [x] Evaluate `safety=2` on the existing `ppo2_` models (no training), next to `safety=0` and `safety=1`
- [x] Train 3M-step runs, 3 seeds (`ppoL_3m_s0..s2`), and compare with the 1M runs
- [x] Re-run model selection on the new runs and update the battle model (`ppoL_3m_s0/best.zip,safety=2`)
- [x] Test the battle setup with `serve.py` and the official CLI (about 4 ms per move locally)
- [ ] Fine-tune the battle model against stronger opponents (`--init-from final_project/runs_ppo/ppoL_3m_s0/best.zip
      --pool "mcts:budget_ms=20" space rule --lr 0.0001 --steps 500000`, version 2 reward flags, `ppoL_ft_strong_s0`);
      keep it only if it beats the battle model on 200 new games
- [x] Report: 3.5 Transfer to Blackout (PPO part: what breaks, FogMemory and frames, PPO_po vs PPO_fo,
      Anja's fine-tune results, training time), 4.1 (learning curves, v1 vs v2, fo vs po, model selection);
      abstract last (done; the abstract's MCTS and conclusion sentences wait on the other sections)
- [ ] Build the submission zip (code plus `best.zip`, `progress.csv`, `args.json` per run and the battle model)

### Anja
- [x] Code: head-on risk penalty: a `--reward-h2h-risk` flag (default 0) that subtracts a small amount when the
      snake moves next to the head of an equal or longer opponent (`course_env.py`, `train_ppo.py`,
      `DEFAULT_REWARDS`), with a test
- [x] Train it in Blackout, 3 seeds (`ppoA_h2hrisk_s0..s2`, plus the control `ppoA_s0..s2`; 750k steps, about 75 min each)
- [x] Evaluate `ppoA_h2hrisk` and `ppoA_s` (100 games per board, seeds 10000+, with `eval_100.py`)
- [x] Fine-tune each `ppo2_fo` model in Blackout for 300k steps (`--init-from runs_ppo/ppo2_fo_sX/best.zip
      --radius blackout --frames 1 --steps 300000`, `ppoA_ft_s0..s2`) to measure whether transfer saves training time
      (trained, with the from-scratch control `ppoA_f1_s0..s2`)
- [x] Evaluate `ppoA_ft` and `ppoA_f1` (100 games per board, seeds 10000+, with `eval_100.py`)
- [x] Reward ablation, one reward off at a time: `--reward-space 0`, `--reward-h2h 0`,
      `--reward-step 0` (`ppoA_abl_*_s0..s2`, 300k steps, evaluated in Blackout)
- [ ] Send the fine-tune and ablation results to Lexine (3.5) and Dino (Ch. 5)
- [ ] Report: Ch. 1 Introduction and research questions (with Lexine and the MCTS team), 3.3 Deep RL agent
      (network layout, PPO settings, reward function, training process, seeds, checkpoints, self-play),
      PPO sentences of the methods paragraph in Ch. 2

### Dino
- [ ] Code: an env option that applies `safety_mask()` to the action mask during training (default off),
      with a test
- [ ] Train with it, 3 seeds (`ppoB_trainsafe_s0..s2`): does the network learn better habits or rely on the filter?
- [ ] Memory under fog: Blackout with `--frames 1` and `--frames 5`, 3 seeds each (`ppoB_f1_s*`, `ppoB_f5_s*`),
      compared with `ppo2_po` (3 frames); the 1-frame run also separates vision from memory
- [ ] Learning-curve figures for every experiment with `plot_curves.py` (mean and spread over seeds)
- [ ] Held-out opponent test: the battle model against `mcts dqn_fo random`, 50 games, both boards
- [x] Final evaluation for 4.2: best PPO and best MCTS against the baselines on both boards, with the MCTS
      snakes as `http` agents (see *Shared evaluation with the MCTS team*); win rate, survival, decision time,
      games and seeds. Run by Lexine: see *Final evaluation of the battle model* (PPO, 500 games per board) and
      *Final evaluation of the MCTS snakes* (100 games per board), both on seeds 30000+. Alexander still has to
      confirm the full-board MCTS snake
- [ ] Send the frames 1/5 results to Lexine (4.1)
- [ ] Report: 4.2 Absolute performance, Ch. 5 PPO results (with Anja's ablation results), and the PPO vs MCTS
      comparison paragraph together with Nicon

Everyone: evaluate every new model the same way (100 games, seeds 10000+, rule space random_safe,
`--radius full blackout --enforce-timeout`, with and without `safety=1`), share the CSVs and `progress.csv`
files, and run the tests before pushing.

### Safety filter levels

The filter runs only at play time, on top of the training mask. The network still picks the move; the
filter only removes options and never leaves the snake without a move. Set it in the agent string, e.g.
`ppo:model=...,safety=2`.

| Level | What it removes |
| --- | --- |
| `safety=0` | Nothing beyond the training mask (walls and known bodies) |
| `safety=1` | Dead ends (less room than my length) and cells next to the head of an equal or longer snake, in tiers |
| `safety=2` | Everything `safety=1` removes, then moves with no good next move: after the move there must be a free cell that no equal or longer visible head can reach within 2 moves and that has room for my body. If no move passes, the `safety=1` result is kept |

`safety=2` is cautious: bodies are assumed to stay put, and opponent reach ignores bodies. Hidden heads are not
considered, as in `safety=1`.

Evaluate it like `safety=1`, for example:
```bash
python -m final_project.evaluate --agents "ppo:model=final_project/runs_ppo/ppo2_po_s0/selfplay/snap_900000.zip,safety=2" rule space random_safe --games 100 --radius full blackout --enforce-timeout --csv ppo2_po_s0_safe2.csv
```

Full plan and background notes: see the group's handover and experiment-notes documents.


## Shared evaluation with the MCTS team

The Project Guide compares both agents on the same setting: 11x11, 4 snakes, 3 different opponents, 500 ms,
full board and Blackout (radius 5). The MCTS team's snakes are web servers in their repo and their own runner
plays 1 vs 1, so the 4-snake games for 4.2 and Chapter 5 run here, with their servers plugged in by URL.

1. In the MCTS repo, start their snakes (one terminal each). These are the snakes
   used for the 4.2 results:
   ```bash
   PORT=8080 python CLI_MCTS/snake_cli_combined.py          # full board
   PORT=8081 python blackout/snake_blackout_combined.py     # Blackout
   ```
   (Windows PowerShell: `$env:PORT=8080; python CLI_MCTS/snake_cli_combined.py`.)
2. In this repo, play them against PPO and the baselines with the usual settings:
   ```bash
   python -m final_project.evaluate --agents "http:url=http://localhost:8080" rule space random_safe --games 100 --seed 30000 --radius full --enforce-timeout --csv mcts_fo.csv
   python -m final_project.evaluate --agents "http:url=http://localhost:8081" rule space random_safe --games 100 --seed 30000 --radius blackout --enforce-timeout --csv mcts_po.csv
   python -m final_project.evaluate --agents "http:url=http://localhost:8081" "ppo:model=final_project/runs_ppo/ppo2_po_s0/selfplay/snap_900000.zip,safety=1" rule space --games 100 --radius blackout --enforce-timeout --csv ppo_vs_mcts_po.csv
   ```

The `http` agent sends requests in the hisss / course format their servers expect (food with `spawn_turn`,
hidden opponents as `{-1, -1}`), and never more than the masked board. If a server misses the deadline the
snake repeats its last move, like the official engine.

Agreed test setting for both teams (so the tables line up): 4 snakes, opponents rule, space, random_safe,
100 games, seeds 10000+ (200 games on seeds 20000+ to confirm a final choice, seeds 30000+ for the final 4.2 results), `--radius full blackout`,
`--enforce-timeout`; report win rate, mean placement, points (2 win, 1 second), survival turns, death causes
and ms per move. The MCTS team's 1 vs 1 round robins stay useful for their own tuning (4.1).

## Report sections (whole group)

| Person | Team | Report sections |
| --- | --- | --- |
| Lexine | PPO | Abstract, 3.5 Transfer (PPO part), 4.1 Model selection (PPO part) |
| Anja | PPO | Ch. 1 Introduction, 3.3 Deep RL agent, PPO sentences in Ch. 2 |
| Dino | PPO | 4.2 Absolute performance, Ch. 5 PPO results |
| Alexander | MCTS | 3.4 Search agent, 3.5 and 4.1 MCTS parts |
| Nicon | MCTS | Ch. 2 Background, Ch. 3 overview, 3.1 State representation, 3.2 Baselines, Ch. 5 MCTS results, Ch. 6 Conclusion |

Research questions (agreed by the group; stated at the end of the Introduction):

- **RQ1:** How do a learning agent (PPO) and a search agent (MCTS) compare on the standard full board in points
  per game, win rate and decision time?
- **RQ2:** How much performance does each agent lose when transferred to Blackout, and does adapting it to
  Blackout help?
- **RQ3:** Which design choices improve each agent most (PPO: reward, training length and the play-time safety
  filter; MCTS: search budget or horizon)?

Already drafted: Ch. 2 (rules and Blackout), 3.1 and 3.2 (random_safe baseline). The paper is the group's
LaTeX file; owners are marked in comments and open parts with `\todo{}`.

## Credits

* Battlesnake starter code and rules: Battlesnake Inc. (MIT licence, see `LICENSE`).
* `1_rule_based/`: the course's Exercise 1 rule-based snake, used as an opponent.
* `final_project/core`, `sim`, `agents` (except `ppo_agent.py`), `evaluate.py`, `serve.py`, `rl/network.py`:
  the project's shared game layer, also used by the MCTS and DQN agents.
* `final_project/blackout/`, `agents/ppo_agent.py`, `tests/test_blackout.py`: the PPO agent (this work).
* Libraries: Stable-Baselines3 and sb3-contrib (MaskablePPO), PyTorch, Gymnasium, hisss.
