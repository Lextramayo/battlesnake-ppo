"""Battlesnake Blackout (15x15, 4 snakes, view radius 5) building blocks for PPO.

Self-contained: only NumPy, plus hisss and gymnasium for the training env. Copy this
folder into the team repo as-is, and the MCTS agent can use ``common`` too.

    from final_project.blackout.common import FogMemory, safe_moves, MOVES
    from final_project.blackout.encode import encode, action_mask
    from final_project.blackout.hisss_env import BlackoutEnv
"""
