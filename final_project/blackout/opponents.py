"""Sparring opponents for training, all on plain request dicts.

Every opponent has ``start(request)``, ``move(request) -> "up"|"right"|"down"|"left"`` and
``end(request)``. ``TeamAgent`` wraps any agent from the team repo (a ``BaseAgent``
that takes a pydantic ``GameState``), e.g. the real ``HungryAgent`` or the MCTS agent.
"""
from __future__ import annotations

import json
import random
from typing import Callable, Dict, List, Optional

from .common import MOVES, FogMemory, View, blocked_cells, bfs_first_move, safe_moves


class RandomSafe:
    name = "random_safe"

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def start(self, request):
        pass

    def move(self, request) -> str:
        ok = safe_moves(View(request))
        return MOVES[self.rng.choice([i for i, s in enumerate(ok) if s])]

    def end(self, request):
        pass


class Hungry:
    """Like the organiser's Hungry baseline: go to the nearest food it knows about
    (remembered through the fog), else chase its own tail, else a random safe move."""
    name = "hungry"

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.memory = FogMemory()

    def start(self, request):
        self.memory = FogMemory()

    def move(self, request) -> str:
        view = View(request)
        self.memory.update(view)
        blocked = blocked_cells(view)
        i = bfs_first_move(view, self.memory.food, blocked)
        if i is None and view.me.segments:
            tail = view.me.segments[-1]
            i = bfs_first_move(view, [tail], blocked - {tail})
        if i is None:
            ok = safe_moves(view)
            i = self.rng.choice([k for k, s in enumerate(ok) if s])
        return MOVES[i]

    def end(self, request):
        pass


class TeamAgent:
    """Adapter for a team-repo ``BaseAgent`` (needs ``battlesnake_types`` importable)."""

    def __init__(self, agent):
        from battlesnake_types import GameState   # team repo module
        self._GameState = GameState
        self.agent = agent
        self.name = agent.get_name() if hasattr(agent, "get_name") else type(agent).__name__

    def _gs(self, request):
        return self._GameState.model_validate_json(json.dumps(request))

    def start(self, request):
        self.agent.start(self._gs(request))

    def move(self, request) -> str:
        m = self.agent.move(self._gs(request)).move
        return getattr(m, "value", m)

    def end(self, request):
        self.agent.end(self._gs(request))


BUILTIN: Dict[str, Callable[..., object]] = {"random_safe": RandomSafe, "hungry": Hungry}


def make_opponent(name: str, seed: Optional[int] = None):
    """``"hungry"``, ``"random_safe"``, or ``"team:<module>:<Class>"`` for a team-repo agent,
    e.g. ``"team:hungry_agent:HungryAgent"``. The team repo folder must be importable:
    set the ``BLACKOUT_TEAM_REPO`` environment variable to its path (or put it on PYTHONPATH).

    ``"ppo:<path.zip>"`` plays a saved PPO model (most likely move) and
    ``"ppo_sample:<path.zip>"`` samples its moves (more varied, good for self-play)."""
    if name.startswith(("ppo:", "ppo_sample:")):
        from .ppo_agent import PPOAgent
        kind, path = name.split(":", 1)          # maxsplit 1 keeps Windows paths like C:\...
        return PPOAgent(path, deterministic=(kind == "ppo"))
    if name.startswith("team:"):
        import importlib
        import os
        import sys
        repo = os.environ.get("BLACKOUT_TEAM_REPO")
        if repo and repo not in sys.path:
            sys.path.insert(0, repo)
        _, module, cls = name.split(":")
        return TeamAgent(getattr(importlib.import_module(module), cls)())
    return BUILTIN[name](seed=seed)


def make_opponents(names: List[str], seed: Optional[int] = None) -> list:
    return [make_opponent(n, None if seed is None else seed + i) for i, n in enumerate(names)]


class OpponentPool:
    """Picklable opponent factory for the env: each game draws ``k`` opponents from ``names``
    (with replacement), so the learner meets a mix of styles.

    Self-play: ``models`` is a list of opponent names for saved PPO models (``"ppo_sample:<zip>"``).
    Each seat is a PPO model with probability ``self_play_prob`` (when there are any), else a
    pick from ``names``. ``add_model`` appends a new snapshot during training and keeps only
    the ``keep`` most recent snapshots (models given at the start always stay)."""

    def __init__(self, names: List[str], k: int = 3, seed: Optional[int] = None,
                 models: Optional[List[str]] = None, self_play_prob: float = 0.0, keep: int = 5,
                 distinct: bool = False, course: bool = False):
        self.names, self.k = list(names), k
        self.distinct = distinct and len(set(names)) >= k   # 3 different snakes (Project Guide)
        self.course = course                                  # names are course agents (course_env)
        self.rng = random.Random(seed)
        self.fixed_models = list(models or [])
        self.snapshots: List[str] = []
        self.self_play_prob, self.keep = self_play_prob, keep

    @property
    def models(self) -> List[str]:
        return self.fixed_models + self.snapshots

    def add_model(self, name: str) -> None:
        self.snapshots.append(name)
        self.snapshots = self.snapshots[-self.keep:] if self.keep > 0 else []

    def pick(self) -> str:
        models = self.models
        if models and self.rng.random() < self.self_play_prob:
            return self.rng.choice(models)
        return self.rng.choice(self.names)

    def __call__(self) -> list:
        if self.distinct:
            base = self.rng.sample(sorted(set(self.names)), self.k)
            models = self.models
            picks = [self.rng.choice(models) if models and self.rng.random() < self.self_play_prob else b
                     for b in base]
        else:
            picks = [self.pick() for _ in range(self.k)]
        if self.course:
            from .course_env import make_course_opponent
            return [make_course_opponent(n, self.rng.randrange(2**31)) for n in picks]
        return [make_opponent(n, self.rng.randrange(2**31)) for n in picks]
