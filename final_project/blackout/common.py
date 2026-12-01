"""Shared Blackout helpers for every agent (PPO, MCTS, heuristics).

Works on a Battlesnake /move request as a plain ``dict``. A pydantic ``GameState``
from the team's ``battlesnake_types`` works too: ``as_dict`` converts it.

Hidden body segments: the official server sends ``null`` for a run of hidden
segments, and hisss's ``to_battlesnake_json`` sends ``{"x": -1, "y": -1}``.
Both are treated the same here, so training on hisss and playing live go through
exactly the same code.

Move order is the hisss order (up, right, down, left), so action index i means
``MOVES[i]`` both in training and in live play.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Set, Tuple

Point = Tuple[int, int]

MOVES = ("up", "right", "down", "left")                  # = hisss.UP, RIGHT, DOWN, LEFT (0..3)
DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))
DEFAULT_RADIUS = 5


# ---------------------------------------------------------------- request parsing
def as_dict(game_state) -> dict:
    """Accept a request dict or a pydantic GameState and return a dict."""
    if isinstance(game_state, dict):
        return game_state
    if hasattr(game_state, "model_dump"):
        return game_state.model_dump(mode="json")
    raise TypeError(f"Unsupported game state type: {type(game_state)}")


def _pt(p) -> Optional[Point]:
    """A body segment as (x, y), or None when it stands for hidden segments."""
    if p is None:
        return None
    x, y = int(p["x"]), int(p["y"])
    return None if x < 0 or y < 0 else (x, y)


def view_radius(request: dict) -> Optional[int]:
    settings = request.get("game", {}).get("ruleset", {}).get("settings", {}) or {}
    r = settings.get("viewRadius")
    if r is None:                        # the course simulator (core/visibility.py) puts it here
        r = (request.get("board", {}).get("visibility") or {}).get("radius")
    return None if r is None or r < 0 else int(r)


def visible_cells(head: Point, width: int, height: int, radius: Optional[int]) -> Set[Point]:
    """Cells within Manhattan distance ``radius`` of ``head`` (everything if radius is None)."""
    if radius is None:
        return {(x, y) for x in range(width) for y in range(height)}
    hx, hy = head
    return {(x, y) for x in range(max(0, hx - radius), min(width, hx + radius + 1))
            for y in range(max(0, hy - radius), min(height, hy + radius + 1))
            if abs(x - hx) + abs(y - hy) <= radius}


class Snake:
    """One snake as seen this turn. ``segments`` keeps only the visible cells in body order;
    ``runs`` are the visible stretches (split where hidden segments were)."""

    def __init__(self, raw: dict):
        self.id = raw["id"]
        self.health = raw.get("health") or 0
        self.length = int(raw.get("length") or 0)
        body = raw.get("body") or []
        self.runs: List[List[Point]] = [[]]
        for p in body:
            q = _pt(p)
            if q is None:
                if self.runs[-1]:
                    self.runs.append([])
            else:
                self.runs[-1].append(q)
        self.runs = [r for r in self.runs if r]
        self.segments: List[Point] = [q for r in self.runs for q in r]
        first = _pt(body[0]) if body else None
        head = _pt(raw.get("head")) if raw.get("head") is not None else first
        # The head is visible only if it is the first body entry and that entry is not hidden.
        # The course simulator leaves hidden segments out and says so with "head_visible".
        self.head: Optional[Point] = head if (first is not None and head == first) else None
        if raw.get("head_visible") is False:
            self.head = None
        # The tail is known only if the last body entry is visible.
        self.tail_visible = bool(body) and _pt(body[-1]) is not None


class View:
    """A parsed request: board size, me, opponents, food and what I can see."""

    def __init__(self, request):
        request = as_dict(request)
        self.request = request
        board = request["board"]
        self.width, self.height = int(board["width"]), int(board["height"])
        self.turn = int(request.get("turn", 0))
        self.radius = view_radius(request)
        self.me = Snake(request["you"])
        self.opponents = [Snake(s) for s in board["snakes"]
                          if s["id"] != self.me.id
                          and not s.get("elimination") and not s.get("elimination_event")]
        self.food: List[Point] = [q for q in (_pt(f) for f in board.get("food", [])) if q]
        self.visible = visible_cells(self.me.head, self.width, self.height, self.radius) \
            if self.me.head else set()

    def in_bounds(self, p: Point) -> bool:
        return 0 <= p[0] < self.width and 0 <= p[1] < self.height


# ---------------------------------------------------------------- fog memory
class FogMemory:
    """What we remember between turns in one game. Call ``update(view)`` once per turn.

    * ``food``: food cell -> turn last seen (kept until we see the cell empty)
    * ``opp_cells``: cell -> turn an opponent body was last seen there (forgotten after
      ``opp_ttl`` turns, or as soon as we see the cell free)
    * ``last_seen``: cell -> turn we last saw it
    * ``opp_length``: opponent id -> longest length we have seen (visible length is a lower bound)
    """

    def __init__(self, opp_ttl: int = 8):
        self.opp_ttl = opp_ttl
        self.turn = 0
        self.food: Dict[Point, int] = {}
        self.opp_cells: Dict[Point, int] = {}
        self.last_seen: Dict[Point, int] = {}
        self.opp_length: Dict[str, int] = {}
        self.alive_opponents = 3

    def update(self, view: View) -> None:
        self.turn = view.turn
        for p in view.visible:
            self.last_seen[p] = view.turn
        # Food: forget what we can see is gone, add what we see (incl. new spawns anywhere).
        for p in list(self.food):
            if p in view.visible:
                del self.food[p]
        for p in view.food:
            self.food[p] = view.turn
        # Opponents: visible cells are fresh; visible-but-free cells are cleared; old entries expire.
        for p in list(self.opp_cells):
            if p in view.visible or view.turn - self.opp_cells[p] > self.opp_ttl:
                del self.opp_cells[p]
        for s in view.opponents:
            for p in s.segments:
                self.opp_cells[p] = view.turn
            self.opp_length[s.id] = max(self.opp_length.get(s.id, 0), len(s.segments), 3)
        self.alive_opponents = len(view.opponents)


# ---------------------------------------------------------------- safety and space
def blocked_cells(view: View, memory: Optional[FogMemory] = None) -> Set[Point]:
    """Cells that are certainly (or, with memory, probably) occupied next turn.

    My own tail moves unless I just ate (stacked tail). Opponent tails are kept as
    blocked, because with fog we rarely know whether they just ate.
    """
    me = view.me
    body = me.segments
    # hisss sends a stacked body once (1 cell at turn 0 for a length-3 snake), the official
    # server repeats the cell. Either way the tail stays put while body cells < length.
    stacked = len(body) < me.length or (len(body) >= 2 and body[-1] == body[-2])
    just_ate = me.health == 100 and view.turn > 0
    blocked = set(body if (stacked or just_ate) else body[:-1])
    for s in view.opponents:
        blocked.update(s.segments)
    if memory is not None:
        blocked.update(p for p in memory.opp_cells if p not in view.visible)
    return blocked


def safe_moves(view: View, memory: Optional[FogMemory] = None) -> List[bool]:
    """For each move in MOVES: True if it does not hit a wall or a known body.
    If nothing is safe, every move is allowed (so a masked policy always has an action)."""
    if view.me.head is None:
        return [True] * 4
    hx, hy = view.me.head
    blocked = blocked_cells(view, memory)
    ok = [view.in_bounds((hx + dx, hy + dy)) and (hx + dx, hy + dy) not in blocked for dx, dy in DELTAS]
    return ok if any(ok) else [True] * 4


def head_danger(view: View, memory: Optional[FogMemory] = None) -> Set[Point]:
    """Cells a visible opponent head could move into next turn, for opponents that are
    at least as long as me (a head-to-head there would kill me)."""
    out = set()
    my_len = view.me.length
    for s in view.opponents:
        if s.head is None:
            continue
        length = max(len(s.segments), memory.opp_length.get(s.id, 0) if memory else 0)
        if length >= my_len:
            for dx, dy in DELTAS:
                q = (s.head[0] + dx, s.head[1] + dy)
                if view.in_bounds(q):
                    out.add(q)
    return out


def flood_fill(start: Point, blocked: Iterable[Point], width: int, height: int, limit: int = 10_000) -> int:
    """Number of free cells reachable from ``start`` (start included, if free)."""
    blocked = set(blocked)
    if start in blocked or not (0 <= start[0] < width and 0 <= start[1] < height):
        return 0
    seen, queue = {start}, deque([start])
    while queue and len(seen) < limit:
        x, y = queue.popleft()
        for dx, dy in DELTAS:
            q = (x + dx, y + dy)
            if q not in seen and q not in blocked and 0 <= q[0] < width and 0 <= q[1] < height:
                seen.add(q)
                queue.append(q)
    return len(seen)


def bfs_first_move(view: View, targets: Iterable[Point], blocked: Set[Point]) -> Optional[int]:
    """Index into MOVES of the first step on a shortest path to the nearest target, or None."""
    targets = set(targets)
    if view.me.head is None or not targets:
        return None
    start = view.me.head
    queue = deque()
    seen = {start}
    for i, (dx, dy) in enumerate(DELTAS):
        q = (start[0] + dx, start[1] + dy)
        if view.in_bounds(q) and q not in blocked:
            if q in targets:
                return i
            seen.add(q)
            queue.append((q, i))
    while queue:
        (x, y), first = queue.popleft()
        for dx, dy in DELTAS:
            q = (x + dx, y + dy)
            if q in seen or q in blocked or not view.in_bounds(q):
                continue
            if q in targets:
                return first
            seen.add(q)
            queue.append((q, first))
    return None
