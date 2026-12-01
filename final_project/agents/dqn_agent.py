"""Deep RL agent: greedy play with a trained CNN Q-network (Lecture 6).

    dqn_fo   full-board model      (default final_project/models/dqn_fo.pt, shield on)
    dqn_po   Blackout model        (default final_project/models/dqn_po.pt, shield on)
    dqn_net  any checkpoint        (dqn_net:model=path/to/model.pt, shield off unless shield=true)

Every move: fold the observation into ``BoardMemory`` (so the memory
channels exist on hidden boards), encode it with ``core.features``, stack the
last ``frames`` encodings (the first frame of a game is repeated), run the
network and play the legal move with the highest Q-value. A move that hits a
wall or a body for certain is masked out whenever a safe move exists (the
same mask is used in training, so the network never has to learn it).
``shield=true`` additionally avoids dead ends smaller than our body and cells a
longer-or-equal visible opponent head can reach (play-time safety layer, the
same filter as the MCTS root; compare with and without it in the report).

Train models with ``python -m final_project.rl.train_dqn`` (see that file).
"""
from __future__ import annotations

import random
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.board import safe_moves
from ..core.engine import MOVES
from ..core.features import encode
from ..core.memory import BoardMemory
from .base import PROJECT_ROOT, Agent, register

MODELS = Path(__file__).resolve().parents[1] / "models"


def h2h_mask(request: dict, mask: np.ndarray) -> np.ndarray:
    """Shield: drop moves into a region smaller than our body (dead ends) and moves into cells a
    visible longer-or-equal opponent head can reach, as long as some move remains."""
    from ..core.board import opponent_reach, space_after_move, step, xy
    length = request["you"]["length"]
    space = np.array([space_after_move(request, m) if ok else -1 for m, ok in zip(MOVES, mask)])
    roomy = mask & (space > length)
    if not roomy.any():
        roomy = mask & (space == space.max())
    danger = opponent_reach(request, at_least_as_long=True)
    head = xy(request["you"]["head"])
    calm = roomy & np.array([step(head, m) not in danger for m in MOVES], dtype=bool)
    return calm if calm.any() else roomy


def legal_mask(request: dict) -> np.ndarray:
    """Boolean mask over MOVES: True = does not hit a wall/body next turn (all True if none is safe)."""
    safe = safe_moves(request)
    if not safe:
        return np.ones(4, dtype=bool)
    return np.array([m in safe for m in MOVES], dtype=bool)


class DQNAgent(Agent):
    color = "#27ae60"

    def __init__(self, model=None, net=None, config=None, epsilon: float = 0.0, seed: Optional[int] = None,
                 threads: int = 1, shield: bool = False):
        import torch
        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        if net is None:
            from ..rl.network import load
            path = _resolve(model)
            net, config = load(path)
        self.net, self.config = net, config
        self.frames = config.get("frames", 1)
        self.ego = config.get("ego", True)
        self.epsilon = epsilon
        self.shield = shield
        self.rng = random.Random(seed)
        self.memory = BoardMemory()
        self.stack = deque(maxlen=self.frames)
        self.last_q = None

    def start(self, request):
        self.memory = BoardMemory()
        self.stack.clear()

    def observe(self, request) -> np.ndarray:
        """Update memory and the frame stack; return the stacked network input."""
        gid = request.get("game", {}).get("id")
        if self.memory.game_id is not None and gid != self.memory.game_id:
            self.stack.clear()
        self.memory.update(request)
        frame = encode(request, self.memory, ego=self.ego)
        if not self.stack:
            self.stack.extend([frame] * self.frames)
        else:
            self.stack.append(frame)
        return np.concatenate(list(self.stack), axis=0)

    def move(self, request):
        x = self.observe(request)
        mask = legal_mask(request)
        if self.shield:
            mask = h2h_mask(request, mask)
        if self.epsilon and self.rng.random() < self.epsilon:
            return self.rng.choice([m for m, ok in zip(MOVES, mask) if ok])
        with self.torch.no_grad():
            q = self.net(self.torch.from_numpy(x).unsqueeze(0))[0].numpy()
        self.last_q = q
        q = np.where(mask, q, -np.inf)
        return MOVES[int(np.argmax(q))]


def _resolve(model) -> Path:
    p = Path(model)
    for candidate in (p, PROJECT_ROOT / p, MODELS / p):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"DQN model not found: {model}. Train one with "
                            f"python -m final_project.rl.train_dqn (see final_project/README.md).")


@register("dqn_fo", "Deep RL: CNN DQN trained on the full board (final_project/models/dqn_fo.pt, needs torch)")
def _dqn_fo(model="dqn_fo.pt", shield=True, **kw):
    return DQNAgent(model=model, shield=shield, **kw)


@register("dqn_po", "Deep RL: CNN DQN for Blackout, frame stack + memory channels (models/dqn_po.pt, needs torch)")
def _dqn_po(model="dqn_po.pt", shield=True, **kw):
    return DQNAgent(model=model, shield=shield, **kw)


@register("dqn_net", "Deep RL: any DQN checkpoint, e.g. dqn_net:model=final_project/runs/x/best.pt")
def _dqn_net(model=None, **kw):
    if model is None:
        raise ValueError("dqn_net needs model=<path>")
    return DQNAgent(model=model, **kw)
