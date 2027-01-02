"""The trained PPO snake for live play, using exactly the training encoder.

    agent = PPOAgent("final_project/runs_ppo/ppo_s0/best.zip")
    agent.start(request); move = agent.move(request); agent.end(request)

``request`` is a /move request dict or the team's pydantic ``GameState``.
``agent_ppo_team.py`` wraps this as a team-repo ``BaseAgent``.
"""
from __future__ import annotations

import threading
import time
from typing import Dict, Optional, Set, Tuple

import numpy as np

from .common import MOVES, DELTAS, FogMemory, View, as_dict, blocked_cells, flood_fill, head_danger, safe_moves
from .encode import FrameHistory, frames_from_channels, observe


Point = Tuple[int, int]
_MODEL_CACHE: Dict[str, object] = {}
_PREDICT_LOCK = threading.Lock()


def load_model(model_path: str, device: str = "cpu"):
    """Load a MaskablePPO .zip once per process (self-play opponents reuse it every game)."""
    import os
    key = os.path.abspath(model_path)
    if key not in _MODEL_CACHE:
        import torch
        from sb3_contrib import MaskablePPO
        torch.set_num_threads(1)
        _MODEL_CACHE[key] = MaskablePPO.load(key, device=device)
    return _MODEL_CACHE[key]


class PPOAgent:
    name = "ppo"

    def __init__(self, model_path: str, deterministic: bool = True, device: str = "cpu", safety: int = 0):
        self.model = load_model(model_path, device=device)
        # 0: training mask only; 1: also avoid dead ends and longer heads;
        # 2: like 1, and keep a safe next move (looks 2 moves ahead for longer heads)
        self.safety = int(safety)
        self.name = f"ppo:{model_path}"
        self.frames = frames_from_channels(self.model.observation_space.shape[0])   # 1 for older models
        self.deterministic = deterministic
        self.memories: Dict[str, FogMemory] = {}
        self.histories: Dict[str, FrameHistory] = {}
        self.last_ms = 0.0

    def _memory(self, request: dict) -> FogMemory:
        gid = request.get("game", {}).get("id", "default")
        if gid not in self.memories:
            self.memories[gid] = FogMemory()
            self.histories[gid] = FrameHistory(self.frames)
        return self.memories[gid]

    def start(self, request) -> None:
        request = as_dict(request)
        gid = request.get("game", {}).get("id", "default")
        self.memories[gid] = FogMemory()
        self.histories[gid] = FrameHistory(self.frames)

    def move(self, request) -> str:
        t0 = time.perf_counter()
        request = as_dict(request)
        try:
            memory = self._memory(request)
            history = self.histories[request.get("game", {}).get("id", "default")]
            obs, mask = observe(request, memory, history)
            if self.safety:
                mask = safety_mask(View(request), memory, mask, level=self.safety)
            with _PREDICT_LOCK:   # games share one model, so only one may use it at a time
                action, _ = self.model.predict(obs, action_masks=mask, deterministic=self.deterministic)
            move = MOVES[int(action)]
        except Exception:
            ok = safe_moves(View(request))   # never time out or crash: fall back to any safe move
            move = MOVES[int(np.flatnonzero(ok)[0])]
        self.last_ms = (time.perf_counter() - t0) * 1000
        return move

    def end(self, request) -> None:
        request = as_dict(request)
        gid = request.get("game", {}).get("id", "default")
        self.memories.pop(gid, None)
        self.histories.pop(gid, None)


def safety_mask(view: View, memory: Optional[FogMemory], mask, level: int = 1) -> np.ndarray:
    """Play-time safety filter on top of the training mask (``safety=1`` or ``safety=2``).

    ``level=1`` is the original filter, unchanged. ``level=2`` applies level 1 first, then
    keeps only the moves that still leave a safe follow-up move (``lookahead_mask``), if any
    do. Otherwise it returns the level-1 result, so it never removes every option.
    """
    out = _safety_mask_1(view, memory, mask)
    if level >= 2:
        keep = out & lookahead_mask(view, memory)
        if keep.any():
            return keep
    return out


def head_reach(view: View, memory: Optional[FogMemory] = None, steps: int = 2) -> Set[Point]:
    """Cells that a visible opponent head, at least as long as me, can reach within ``steps``
    moves. Uses Manhattan distance and ignores bodies, so it over-estimates (the safe side)."""
    out: Set[Point] = set()
    my_len = view.me.length
    for s in view.opponents:
        if s.head is None:
            continue
        length = max(len(s.segments), memory.opp_length.get(s.id, 0) if memory else 0)
        if length < my_len:
            continue
        hx, hy = s.head
        for dx in range(-steps, steps + 1):
            for dy in range(-(steps - abs(dx)), steps - abs(dx) + 1):
                q = (hx + dx, hy + dy)
                if (dx or dy) and view.in_bounds(q):
                    out.add(q)
    return out


def lookahead_mask(view: View, memory: Optional[FogMemory]) -> np.ndarray:
    """``safety=2``: for each move, is there still a good move after it?

    After moving to ``q`` there must be a next cell ``r`` that is
    * on the board and not blocked (my new head at ``q`` counts as blocked, and bodies are
      assumed not to move, which is the cautious choice),
    * out of reach of every visible opponent head at least as long as me within 2 moves,
      so that snake cannot meet me head-on there on the turn after next, and
    * followed by enough room for my body (flood fill from ``r`` >= my length).
    Moves into a wall or a body are False.
    """
    me = view.me
    ok = np.zeros(4, dtype=bool)
    if me.head is None:
        return ok
    blocked = blocked_cells(view, memory)
    reach2 = head_reach(view, memory, steps=2)
    hx, hy = me.head
    for i, (dx, dy) in enumerate(DELTAS):
        q = (hx + dx, hy + dy)
        if not view.in_bounds(q) or q in blocked:
            continue
        after = blocked | {q}
        for ex, ey in DELTAS:
            r = (q[0] + ex, q[1] + ey)
            if not view.in_bounds(r) or r in after or r in reach2:
                continue
            if flood_fill(r, after, view.width, view.height, limit=me.length + 1) >= me.length:
                ok[i] = True
                break
    return ok


def _safety_mask_1(view: View, memory: Optional[FogMemory], mask) -> np.ndarray:
    """The original ``safety=1`` filter.

    The network still picks the move; this only removes options, in tiers, and never
    leaves the policy without a move:

    1. safe, room to fit my body (flood fill >= my length), not next to a longer head
    2. safe, room to fit my body
    3. safe moves with the most room (head-on risk only breaks ties)
    4. the training mask unchanged
    """
    base = np.asarray(mask, dtype=bool)
    me = view.me
    if me.head is None or not base.any():
        return base
    blocked = blocked_cells(view, memory)
    danger = head_danger(view, memory)
    hx, hy = me.head
    space, risky = np.zeros(4), np.zeros(4, dtype=bool)
    for i, (dx, dy) in enumerate(DELTAS):
        q = (hx + dx, hy + dy)
        if base[i] and view.in_bounds(q) and q not in blocked:
            space[i] = flood_fill(q, blocked, view.width, view.height, limit=me.length + 1)
            risky[i] = q in danger
    safe = base & (space > 0)
    roomy = safe & (space >= me.length)
    for tier in (roomy & ~risky, roomy):
        if tier.any():
            return tier
    if safe.any():
        best = safe & (space == space[safe].max())
        calm = best & ~risky
        return calm if calm.any() else best
    return base
