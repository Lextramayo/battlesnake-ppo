"""Deep reinforcement learning agent (Lecture 6): a CNN Q-network trained with DQN.

* ``network.py``   CNN Q-network on ``core.features`` input, save / load helpers.
* ``replay.py``    Memory-efficient replay buffer with frame stacking.
* ``train_dqn.py`` Training script (``python -m final_project.rl.train_dqn``).

The playing agent lives in ``agents/dqn_agent.py`` (``dqn_fo`` / ``dqn_po``).
Needs ``torch``; everything else in the project does not.
"""
