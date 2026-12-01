# Blackout PPO building blocks

The competition setting (15x15, 4 snakes, view radius 5, 500 ms) on the organiser's
**hisss** simulator. These are steps 2 and 3 of the PPO plan: one encoder for training
and live play, and a Gym env for PPO. The folder needs only NumPy (plus hisss and
gymnasium for the env), so you can copy it into the team repo as-is.

| File | What it is |
| --- | --- |
| `common.py` | **Shared with MCTS.** Parses a request (dict or the team's pydantic `GameState`), treating hidden segments the same whether they arrive as `null` (official server) or `{"x":-1,"y":-1}` (hisss). `FogMemory` (remembered food, recently seen opponent cells, longest seen opponent length), `safe_moves`, `head_danger`, `flood_fill`, `bfs_first_move`. |
| `encode.py` | `observe(request, memory)` returns `(obs, mask)`: 14 x 29 x 29 head-centred planes and a safe-move mask. Use the same call in training and in the live agent. |
| `hisss_env.py` | `BlackoutEnv`: a gymnasium env where we are hisss player 0 against 3 opponents. It has `action_masks()` for sb3-contrib's MaskablePPO. The reward is placement-based (+1 / +0.4 / -0.6 / -1 for 1st to 4th) plus +0.02 per apple. |
| `opponents.py` | `Hungry` and `RandomSafe` sparring snakes, plus `TeamAgent(agent)` to plug in any team-repo `BaseAgent` (the real `HungryAgent`, the MCTS agent). |
| `network.py` | CNN feature extractor (3 conv layers, 256 features) and the policy/value heads. |
| `train_ppo.py` | MaskablePPO training: 8 parallel games, a pool of opponents, evaluation every 100k steps, `best.zip` by tournament points. |
| `evaluate_ppo.py` | Plays a saved model and reports points/game (2 / 1 / 0 / 0), win rate, placements and ms/move. |
| `ppo_agent.py` | `PPOAgent`: the trained model for live play, with fog memory per game and a safe-move fallback. |
| `agent_ppo_team.py` | The same agent as a team-repo `BaseAgent`, for `main.py`. |
| `check.py` | Smoke check: identical encoding for hisss and official JSON, sample games and env speed. |

Moves are always in hisss order: index 0..3 = up, right, down, left.

## Commands (from `starter-snake-python-main`)

```sh
pip install -r final_project/blackout/requirements.txt
python -m unittest final_project.tests.test_blackout -v
python -m final_project.blackout.check --games 20
```

Using the team's own agents as opponents (team repo on the path):

```python
from final_project.blackout.hisss_env import BlackoutEnv
from final_project.blackout.opponents import TeamAgent, Hungry
from hungry_agent import HungryAgent
env = BlackoutEnv(opponents=lambda: [TeamAgent(HungryAgent()), Hungry(), Hungry()])
```

## Notes
- hisss puts a new random `game.id` in every JSON it makes. The env replaces it with one
  id per game, because agents (like the team's `HungryAgent`) store memory by game id.
- If an opponent raises an error, it plays a random safe move and `info["opponent_errors"]`
  goes up. Keep an eye on it.
## Training (step 4)

```sh
python -m final_project.blackout.train_ppo --name smoke --steps 20000 --envs 4 --eval-every 10000 --eval-games 10
python -m final_project.blackout.train_ppo --name ppo_s0 --seed 0 --steps 2000000
python -m final_project.blackout.evaluate_ppo --model final_project/runs_ppo/ppo_s0/best.zip --games 100
```

Runs go to `final_project/runs_ppo/<name>/` (`progress.csv`, `best.zip`, `last.zip`, checkpoints).
A random safe snake scores about 0.75-0.8 points/game against Hungry, Hungry, RandomSafe, so
that is the number to beat. Next: a warm start from Hungry (step 5), then self-play.

## Self-play and reward shaping (step 6)

Both are off unless you pass the flags, so the old runs reproduce exactly.

```sh
python -m final_project.blackout.train_ppo --name ppo_sp_s0 --seed 0 --steps 2000000 \
    --init-from final_project/runs_ppo/ppo_s0/best.zip \
    --self-play-models final_project/runs_ppo/ppo_s0/best.zip "final_project/runs_ppo/ppo_s0/step_*_steps.zip" \
    --self-play-every 100000 --self-play-prob 0.5 --self-play-keep 5 \
    --reward-step 0.002 --reward-space 0.01 --reward-h2h 0.3
python -m final_project.blackout.evaluate_ppo --model final_project/runs_ppo/ppo_sp_s0/best.zip \
    --opponents ppo:final_project/runs_ppo/ppo_s0/best.zip hungry random_safe
```

- **Self-play**: opponents can be `ppo:<zip>` (most likely move) or `ppo_sample:<zip>` (sampled).
  In training each seat is a PPO model with probability `--self-play-prob`, else a `--pool` pick.
  `--self-play-models` seeds the pool (globs expanded by Python, so they work in PowerShell);
  `--self-play-every N` saves the learner to `<run>/selfplay/` and adds it, keeping the
  `--self-play-keep` newest snapshots. Models load once per process.
- **Rewards** (`hisss_env.DEFAULT_REWARDS`, placement stays the main term at +1 / +0.4 / -0.6 / -1):
  `--reward-step` per turn alive; `--reward-space` per turn x (my flood-fill area - largest
  opponent area) / 225 on the full board; `--reward-h2h` per opponent killed head-to-head.
  The values used are saved in `args.json` under `rewards`.

## Memory under fog: frame history (step 7)

`--frames 3` adds the last 2 turns to the input: for each, my body, visible opponent heads and
visible opponent bodies, re-centred on my current head (14 + 3 x 2 = 20 planes). `--frames 1`
(default) is the original encoder. `--init-from` a 1-frame model works: weights are copied and
the new channels start at zero, so training starts from the old model's play. `PPOAgent`,
`evaluate_ppo` and PPO opponents read the frame count from the model, so old and new models mix.

Why not RecurrentPPO (LSTM)? sb3-contrib's RecurrentPPO has no action masking, and the mask is
what keeps PPO from wasting samples on suicide moves; frame stacking keeps MaskablePPO.

## Project Guide setting: PPO on the course simulator (step 8)

`--env course` trains and evaluates on `final_project/core` (11x11, standard rules, the guide's
Blackout visibility) against 3 *different* course agents per game (default `rule space random_safe`),
exactly like MCTS and DQN. `--radius full` = Battlesnakes, `--radius blackout` = Blackout.
Training-time evaluation uses validation seeds 5000+; keep 10000+ for the final numbers.
PPO is also a course agent, so the final comparison uses the same evaluator:

```sh
python -m final_project.blackout.train_ppo --name ppo_fo_s0 --env course --radius full --seed 0 --steps 1000000
python -m final_project.blackout.train_ppo --name ppo_po_s0 --env course --radius blackout --frames 3 --seed 0 --steps 1000000
python -m final_project.evaluate --agents "ppo:model=final_project/runs_ppo/ppo_po_s0/best.zip" rule space random_safe --games 100 --radius full blackout --enforce-timeout
```

`course_env.py` has the same reward options as `hisss_env.py`; a learner that dies on the same turn
as the last opponents gets 2nd place (a draw), not 1st. `--init-from` across board sizes copies the
conv layers and starts the board-size-dependent linear layer fresh.
