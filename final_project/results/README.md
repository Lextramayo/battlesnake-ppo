# Results guide

Each game has 4 rows, one per snake. Filter `agent` to one snake before counting wins or draws.
In `visibility`, `full` is the full board and `r5` is Blackout.

## Final results (paper 4.2)
- `battle_check.csv`: final PPO agent, 500 games per board
- `mcts_final_full.csv`: final MCTS agent, full board, 100 games
- `mcts_final_blackout.csv`: final MCTS agent, Blackout, 100 games

Final PPO agent: `../runs_ppo/ppoL_3m_s0/best.zip`, played with `safety=2`.

## How the PPO agent was chosen (paper 4.1)
- `select3m/`, `confirm3m/`: choosing the final model
- `3m/`, `safety_test/`: safety filter, and 1M vs 3M steps
- `eval_ppo_fo_*`, `eval_ppo2_*`: version 1 vs 2, full board vs Blackout training
- `eval100.csv` and the PDF: fine-tuning, head-on penalty, reward ablation (one row per model and board)
- `figures/`: learning curves

## Older tests (not used for the final results)
- `ppo_vs_final_mcts.csv`: older PPO models against MCTS, DQN and random (one row per model and board)
- `select/`, `confirm/`: earlier selection round with the 1M models
