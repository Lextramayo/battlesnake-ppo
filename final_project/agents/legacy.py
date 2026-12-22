"""Adapters that put the existing exercise agents behind the common interface.

They load the code from the numbered folders as-is (nothing there is
changed or copied), so improvements you make in those folders show up here.
They were all built for solo, fully visible games: on a hidden board they
receive the masked request and treat unseen cells as empty. That makes them
the "before" baseline for each final agent:

    rule  -> 1_rule_based/main.py        (teacher, sparring partner)
    cnn   -> 3_cnn  CNNAgent             (neural agent, needs torch)
    q     -> 5_q_learning Q-table        (RL agent, tabular, needs numpy)
    dqn   -> 6_dqn  SB3 DQN              (RL agent, deep, needs stable-baselines3)

Heavy libraries are imported only when that agent is created.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

from ..core.board import safe_moves
from .base import PROJECT_ROOT, Agent, load_module_from_folder, register


def _resolve(path, folder):
    """Model paths may be absolute, relative to the project root, or to the exercise folder."""
    if path is None:
        return None
    p = Path(path)
    for candidate in (p, PROJECT_ROOT / p, PROJECT_ROOT / folder / p):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Model not found: {path}")


class RuleBotAgent(Agent):
    """Exercise 1 rule bot (v3) from 1_rule_based/main.py."""
    color = "#c0392b"

    def __init__(self, folder="1_rule_based", quiet=True):
        self.module = load_module_from_folder(folder, "main.py", f"_legacy_rule_{folder}")
        self.quiet = quiet

    def move(self, request):
        with contextlib.redirect_stdout(io.StringIO()) if self.quiet else contextlib.nullcontext():
            return self.module.move(request)["move"]


class CNNLegacyAgent(Agent):
    """Exercise 3 CNN (rule-bot clone). 11x11 boards only; trained on solo games."""
    color = "#16a085"

    def __init__(self, model=None, mask_unsafe=True):
        module = load_module_from_folder("3_cnn", "step_3_cnn_neural_agent.py", "_legacy_cnn_agent")
        self.agent = module.CNNAgent(_resolve(model, "3_cnn"), mask_unsafe=mask_unsafe)

    def move(self, request):
        return self.agent.cnn_move(request)["move"]


class QTableAgent(Agent):
    """Exercise 5 tabular Q-learning (v2 space-aware state), greedy play."""
    color = "#8e44ad"

    def __init__(self, model="5_q_learning/models/q_seed_0.npz"):
        import numpy as np
        self.np = np
        state_mod = load_module_from_folder("5_q_learning", "step_1_q_state.py", "_legacy_q_state")
        self.encode = state_mod.encode_state
        self.actions = list(state_mod.cfg.ACTIONS)
        with np.load(_resolve(model, "5_q_learning"), allow_pickle=False) as archive:
            self.q = archive["q"]

    def move(self, request):
        values = self.q[self.encode(request)]
        safe = safe_moves(request)
        order = sorted(range(len(self.actions)), key=lambda i: -values[i])
        for i in order:              # greedy, but never pick a certainly fatal move if a safe one exists
            if not safe or self.actions[i] in safe:
                return self.actions[i]
        return self.actions[order[0]]


class DQNLegacyAgent(Agent):
    """Exercise 6 DQN (stable-baselines3), greedy play."""
    color = "#d35400"

    def __init__(self, model="6_dqn/results/dqn_seed0_steps20000/dqn.zip"):
        module = load_module_from_folder("6_dqn", "dqn_battlesnake.py", "_legacy_dqn")
        from stable_baselines3 import DQN
        self.module = module
        self.model = DQN.load(str(_resolve(model, "6_dqn")), device="cpu")

    def move(self, request):
        return self.module.choose_move(request, self.model)


@register("rule", "Exercise 1 rule bot (1_rule_based/main.py)")
def _rule(**kw):
    return RuleBotAgent(**kw)


@register("cnn", "Exercise 3 CNN clone (3_cnn, needs torch)")
def _cnn(**kw):
    return CNNLegacyAgent(**kw)


@register("q", "Exercise 5 tabular Q-learning (5_q_learning/models)")
def _q(**kw):
    return QTableAgent(**kw)


@register("dqn", "Exercise 6 DQN (6_dqn/results, needs stable-baselines3)")
def _dqn(**kw):
    return DQNLegacyAgent(**kw)
