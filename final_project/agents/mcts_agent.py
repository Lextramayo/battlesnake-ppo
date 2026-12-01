"""Search agent: multiplayer open-loop MCTS with sampled opponents (Lecture 7 ch. 10)
and information-set MCTS over determinized boards for Blackout (Lecture 8).

Decision process for one /move request:

1. **Deadline.** The clock starts when ``move`` is called. The search stops at
   ``min(budget_ms, timeout - margin_ms)`` (default 350 ms and 500 - 100 ms),
   so preprocessing, the reply and network delay fit inside the 500 ms limit.
   ``max_iterations`` gives a fixed iteration budget instead (for experiments).
2. **Root moves.** Moves into a wall or body are removed. Two optional
   filters (on by default, Lecture 7 "Paranoid" idea applied only at the
   root) remove moves whose next cell an opponent at least as long as us can
   also reach (lost or tied head-to-head) and moves into a region smaller
   than our body (a dead end the short horizon may not see), as long as a
   better move remains. If one move is left it is played without searching.
3. **Search.** The tree branches only on our moves. Each iteration copies
   the board (on Blackout: one of ``n_worlds`` boards sampled from
   ``BoardMemory``, ISMCTS), selects with UCB1, expands one move, then plays
   a short rollout to ``horizon`` turns. Every opponent's move in the tree
   and in the rollout is sampled from ``opponent_policy`` and our rollout
   moves from ``rollout_policy`` (both "cautious" by default: random among
   moves that are safe and do not walk next to a longer head, preferring
   adjacent food when hungry); "random_safe" is the Exercise 6 choice.
4. **Leaf value** (from our view, in [-1, 1]): dead = -1, last snake = +1,
   otherwise length advantage over the longest opponent, share of the board
   we reach first (Voronoi), fraction of opponents dead and a hunger penalty.
5. **Answer.** The most visited root move. If the search cannot run at all
   (an exception, or no time), a safe move is returned.

Tunable (``mcts:key=value``): budget_ms, margin_ms, max_iterations, horizon, c,
n_worlds, food_density, opponent_policy, rollout_policy, root_filter, w_length,
w_space, w_kills, hunger (leaf weights).
"""
from __future__ import annotations

import math
import random
import time
from typing import Callable, Dict, List, Optional

from ..core.board import flood_fill, neighbour_table, voronoi_cells
from ..core.engine import DELTAS, MOVES, GameState, Snake
from ..core.memory import BoardMemory
from ..core.visibility import is_partial
from .base import Agent, register

OpponentPolicy = Callable[[GameState, Snake, random.Random], str]


def _blocked(state: GameState) -> set:
    blocked = set()
    for s in state.snakes:
        if s.alive:
            moving_tail = len(s.body) > 1 and s.body[-1] != s.body[-2]
            blocked.update(s.body[:-1] if moving_tail else s.body)
    return blocked


def fast_safe_moves(state: GameState, snake: Snake, blocked: Optional[set] = None) -> List[str]:
    """Engine-level random-safe helper (much faster than building JSON)."""
    w, h = state.rules.width, state.rules.height
    if blocked is None:
        blocked = _blocked(state)
    hx, hy = snake.head
    out = []
    for m in MOVES:
        dx, dy = DELTAS[m]
        p = (hx + dx, hy + dy)
        if 0 <= p[0] < w and 0 <= p[1] < h and p not in blocked:
            out.append(m)
    return out


def random_safe_policy(state: GameState, snake: Snake, rng: random.Random) -> str:
    return rng.choice(fast_safe_moves(state, snake) or MOVES)


def cautious_policy(state: GameState, snake: Snake, rng: random.Random, hungry: int = 30) -> str:
    """Random-safe, but avoid cells a longer-or-equal head can reach and grab adjacent food.

    Cheap enough for rollouts and a far better model of real opponents than
    random-safe, which walks into head-to-heads a third of the time.
    """
    safe = fast_safe_moves(state, snake)
    if not safe:
        return rng.choice(MOVES)
    nb = neighbour_table(state.rules.width, state.rules.height)
    danger = set()
    for s in state.snakes:
        if s.alive and s is not snake and s.length >= snake.length:
            danger.update(nb.get(s.head, ()))
    hx, hy = snake.head
    calm = [m for m in safe if (hx + DELTAS[m][0], hy + DELTAS[m][1]) not in danger] or safe
    if snake.health < hungry or rng.random() < 0.5:
        food = set(state.food)
        eat = [m for m in calm if (hx + DELTAS[m][0], hy + DELTAS[m][1]) in food]
        if eat:
            return rng.choice(eat)
    return rng.choice(calm)


POLICIES: Dict[str, OpponentPolicy] = {"random_safe": random_safe_policy, "cautious": cautious_policy}


class Node:
    __slots__ = ("parent", "children", "visits", "total")

    def __init__(self, parent=None):
        self.parent, self.children, self.visits, self.total = parent, {}, 0, 0.0


class MCTSAgent(Agent):
    color = "#2980b9"

    def __init__(self, budget_ms: float = 350, margin_ms: float = 100, max_iterations: Optional[int] = None,
                 horizon: int = 8, c: float = 1.0, n_worlds: int = 8, food_density: float = 0.02,
                 seed: Optional[int] = None, opponent_policy="cautious", rollout_policy="cautious",
                 root_filter: bool = True, w_length: float = 0.5, w_space: float = 0.5, w_kills: float = 0.15,
                 hunger: int = 10):
        self.budget_ms, self.margin_ms, self.max_iterations = budget_ms, margin_ms, max_iterations
        self.horizon, self.c = horizon, c
        self.n_worlds, self.food_density = n_worlds, food_density
        self.rng = random.Random(seed)
        self.opponent_policy = POLICIES[opponent_policy] if isinstance(opponent_policy, str) else opponent_policy
        self.rollout_policy = POLICIES[rollout_policy] if isinstance(rollout_policy, str) else rollout_policy
        self.root_filter = root_filter
        self.w_length, self.w_space, self.w_kills, self.hunger = w_length, w_space, w_kills, hunger
        self.memory = BoardMemory()
        self.last_stats: Dict = {}

    def start(self, request):
        self.memory = BoardMemory()

    # ------------------------------------------------------------------ move
    def move(self, request):
        t_start = time.perf_counter()
        timeout = request.get("game", {}).get("timeout", 500) or 500
        budget = min(self.budget_ms, max(timeout - self.margin_ms, 10))
        deadline = t_start + budget / 1000.0
        self.memory.update(request)
        me = request["you"]["id"]
        try:
            if is_partial(request):
                worlds = [GameState.from_request(self.memory.determinize(request, self.rng, self.food_density))
                          for _ in range(self.n_worlds)]
            else:
                worlds = [GameState.from_request(request)]
            return self._search(worlds, me, deadline, t_start)
        except Exception:
            # Never lose a game to a bug in the search: fall back to a safe move.
            state = GameState.from_request(request)
            return random_safe_policy(state, state.snake(me), self.rng)

    def root_moves(self, state: GameState, me: str) -> List[str]:
        mine = state.snake(me)
        moves = fast_safe_moves(state, mine) or list(MOVES)
        if not self.root_filter or len(moves) == 1:
            return moves
        w, h = state.rules.width, state.rules.height
        nb = neighbour_table(w, h)
        danger = set()
        for s in state.alive_snakes():
            if s.id != me and s.length >= mine.length:
                danger.update(nb.get(s.head, ()))
        blocked = _blocked(state) | {mine.head}
        hx, hy = mine.head
        nxt = {m: (hx + DELTAS[m][0], hy + DELTAS[m][1]) for m in moves}
        space = {m: -1 if not (0 <= nxt[m][0] < w and 0 <= nxt[m][1] < h)
                 else 0 if nxt[m] in blocked
                 else len(flood_fill(nxt[m], blocked, w, h, limit=mine.length + 1)) for m in moves}
        roomy = [m for m in moves if space[m] > mine.length] or \
                [m for m in moves if space[m] == max(space.values())]
        calm = [m for m in roomy if nxt[m] not in danger]
        return calm or roomy

    def _search(self, worlds: List[GameState], me: str, deadline: float, t_start: float) -> str:
        root_moves = self.root_moves(worlds[0], me)
        if len(root_moves) == 1:
            self.last_stats = {"iterations": 0, "forced": root_moves[0]}
            return root_moves[0]
        root = Node()
        iterations = 0
        while True:
            if self.max_iterations is not None:
                if iterations >= self.max_iterations:
                    break
            elif time.perf_counter() >= deadline:
                break
            sim = worlds[iterations % len(worlds)].copy()
            self._iterate(root, sim, me, root_moves)
            iterations += 1
        best = max(root.children.items(), key=lambda kv: (kv[1].visits, kv[1].total))[0] \
            if root.children else self.rng.choice(root_moves)
        self.last_stats = {"iterations": iterations, "ms": round((time.perf_counter() - t_start) * 1000, 1),
                           "root": {m: (n.visits, round(n.total / max(n.visits, 1), 3))
                                    for m, n in root.children.items()}}
        return best

    # ------------------------------------------------------- one iteration
    def _iterate(self, root: Node, sim: GameState, me: str, root_moves: List[str]):
        node, depth = root, 0
        # Selection + expansion: walk down the tree of our moves.
        while depth < self.horizon and not self._finished(sim, me):
            mine = sim.snake(me)
            legal = root_moves if node is root else (fast_safe_moves(sim, mine) or list(MOVES))
            untried = [m for m in legal if m not in node.children]
            if untried:
                action = self.rng.choice(untried)
                node.children[action] = child = Node(node)
                self._advance(sim, me, action)
                node, depth = child, depth + 1
                break
            options = [(m, node.children[m]) for m in legal if m in node.children]
            log_n = math.log(max(node.visits, 1))
            action, node = max(options, key=lambda kv: kv[1].total / kv[1].visits
                               + self.c * math.sqrt(log_n / kv[1].visits))
            self._advance(sim, me, action)
            depth += 1
        # Simulation: short rollout with the rollout policy for us and sampled opponents.
        while depth < self.horizon and not self._finished(sim, me):
            self._advance(sim, me, self.rollout_policy(sim, sim.snake(me), self.rng))
            depth += 1
        value = self.evaluate(sim, me)
        # Backpropagation.
        while node is not None:
            node.visits += 1
            node.total += value
            node = node.parent

    def _advance(self, sim: GameState, me: str, my_move: str):
        moves = {me: my_move}
        for s in sim.alive_snakes():
            if s.id != me:
                moves[s.id] = self.opponent_policy(sim, s, self.rng)
        sim.step(moves, self.rng)

    @staticmethod
    def _finished(sim: GameState, me: str) -> bool:
        return not sim.snake(me).alive or sim.is_over()

    # ------------------------------------------------------- leaf heuristic
    def evaluate(self, sim: GameState, me: str) -> float:
        mine = sim.snake(me)
        if not mine.alive:
            return -1.0
        others = [s for s in sim.alive_snakes() if s.id != me]
        if len(sim.snakes) > 1 and not others:
            return 1.0
        area = sim.rules.width * sim.rules.height
        if not others:     # solo: survive and grow
            return 0.5 * min(mine.length / area, 1.0) - (0.3 if mine.health < 10 else 0.0)
        longest = max(s.length for s in others)
        heads = {s.id: s.head for s in sim.alive_snakes()}
        blocked = {p for s in sim.alive_snakes() for p in s.body[:-1]} - set(heads.values())
        share = voronoi_cells(heads, blocked, sim.rules.width, sim.rules.height)[me] / area
        dead_fraction = 1 - len(others) / max(len(sim.snakes) - 1, 1)
        value = (self.w_length * math.tanh((mine.length - longest) / 4.0)
                 + self.w_space * (share - 1.0 / len(heads))
                 + self.w_kills * dead_fraction
                 - (0.3 if mine.health < self.hunger else 0.0))
        return max(-0.9, min(0.9, value))


@register("mcts", "Multiplayer MCTS (sampled cautious opponents, root safety filter); ISMCTS on hidden boards")
def _mcts(**kw):
    return MCTSAgent(**kw)


@register("mcts_ex6", "MCTS as in Exercise 6 (random-safe opponents/rollouts, no root filter) for ablations")
def _mcts_ex6(**kw):
    kw.setdefault("opponent_policy", "random_safe")
    kw.setdefault("rollout_policy", "random_safe")
    kw.setdefault("root_filter", False)
    kw.setdefault("c", 1.4)
    kw.setdefault("w_length", 0.25)
    return MCTSAgent(**kw)
