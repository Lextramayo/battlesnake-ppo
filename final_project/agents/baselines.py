"""Simple opponents for multiplayer evaluation and for MCTS rollouts.

Evaluate the three final agents against a mix of opponents, not just one
(Lectures 5-6: what wins against one style can lose against another).
"""
from __future__ import annotations

import random

from ..core.board import (bfs_distance, blocked_cells, opponent_reach, safe_moves,
                          space_after_move, step, xy)
from ..core.engine import MOVES
from .base import Agent, register


class RandomAgent(Agent):
    color = "#bbbbbb"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def move(self, request):
        return self.rng.choice(MOVES)


class RandomSafeAgent(Agent):
    """Random among moves that do not hit a wall or body next turn."""
    color = "#999999"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def move(self, request):
        return self.rng.choice(safe_moves(request) or list(MOVES))


class SpaceAgent(Agent):
    """Cautious multiplayer heuristic: safe, avoids losing head-to-heads, keeps space,
    eats when hungry or not the longest. Works unchanged on hidden boards (it only
    uses what it sees). A useful sparring partner and MCTS rollout policy."""
    color = "#e67e22"

    def __init__(self, hungry_health=40, seed=None):
        self.hungry_health = hungry_health
        self.rng = random.Random(seed)

    def move(self, request):
        moves = safe_moves(request) or list(MOVES)
        you, board = request["you"], request["board"]
        head = xy(you["head"])
        danger = opponent_reach(request, at_least_as_long=True)
        calm = [m for m in moves if step(head, m) not in danger] or moves
        space = {m: space_after_move(request, m) for m in calm}
        roomy = [m for m in calm if space[m] >= you["length"]] or [max(calm, key=space.get)]
        longest = max((s.get("length", 0) for s in board["snakes"] if s["id"] != you["id"]), default=0)
        food = [xy(f) for f in board["food"]]
        if food and (you["health"] < self.hungry_health or you["length"] <= longest + 1):
            blocked = blocked_cells(request)
            def key(m):
                d = bfs_distance(step(head, m), food, blocked, board["width"], board["height"])
                return (d is None, d or 0, -space[m])
            return min(roomy, key=key)
        best = max(space[m] for m in roomy)
        return self.rng.choice([m for m in roomy if space[m] == best])


@register("random", "Uniform random move (sanity baseline)")
def _random(**kw):
    return RandomAgent(**kw)


@register("random_safe", "Random move that avoids walls and bodies")
def _random_safe(**kw):
    return RandomSafeAgent(**kw)


@register("space", "Cautious multiplayer heuristic (safety, head-to-head, flood-fill space, food)")
def _space(**kw):
    return SpaceAgent(**kw)
