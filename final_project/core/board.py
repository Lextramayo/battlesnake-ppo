"""Board helpers that work directly on a /move request (full or partially observable).

Every agent can share these instead of re-implementing safety checks. They
only use what is in the request, so on a hidden board they automatically only
know about what the snake can see (plus memory, if an agent adds it).
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .engine import DELTAS, MOVES, Point


def xy(p: dict) -> Point:
    return p["x"], p["y"]


def inside(p: Point, width: int, height: int) -> bool:
    return 0 <= p[0] < width and 0 <= p[1] < height


def step(p: Point, move: str) -> Point:
    dx, dy = DELTAS[move]
    return p[0] + dx, p[1] + dy


_NEIGHBOURS: Dict[Tuple[int, int], Dict[Point, List[Point]]] = {}


def neighbour_table(width: int, height: int) -> Dict[Point, List[Point]]:
    """Precomputed in-board neighbours of every cell (cached per board size; hot path of search)."""
    table = _NEIGHBOURS.get((width, height))
    if table is None:
        table = {(x, y): [q for q in ((x, y + 1), (x, y - 1), (x - 1, y), (x + 1, y))
                          if 0 <= q[0] < width and 0 <= q[1] < height]
                 for x in range(width) for y in range(height)}
        _NEIGHBOURS[(width, height)] = table
    return table


def neighbours(p: Point, width: int, height: int) -> List[Point]:
    table = neighbour_table(width, height)
    if p in table:
        return table[p]
    return [q for q in (step(p, m) for m in MOVES) if inside(q, width, height)]


def my_id(request: dict) -> str:
    return request["you"]["id"]


def opponents(request: dict) -> List[dict]:
    """Other snakes in the request (on a hidden board: only those with visible parts)."""
    me = my_id(request)
    return [s for s in request["board"]["snakes"] if s["id"] != me]


def blocked_cells(request: dict, tails_move: bool = True) -> Set[Point]:
    """Cells a head cannot enter next turn.

    With ``tails_move`` a tail cell is treated as free when that snake did not
    just eat (its last two segments differ), because the tail moves away at
    the same time as our head arrives. On a hidden board an opponent's last
    visible segment may not be its real tail, so we only free it when the
    snake's visible body is as long as its length.
    """
    blocked: Set[Point] = set()
    for s in request["board"]["snakes"]:
        body = [xy(p) for p in s["body"]]
        complete = len(body) >= s.get("length", len(body))
        if tails_move and complete and len(body) > 1 and body[-1] != body[-2]:
            body = body[:-1]
        blocked.update(body)
    return blocked


def safe_moves(request: dict) -> List[str]:
    """Moves that do not hit a wall or a body next turn (head-to-heads ignored)."""
    b = request["board"]
    head = xy(request["you"]["head"])
    blocked = blocked_cells(request)
    return [m for m in MOVES if inside(step(head, m), b["width"], b["height"]) and step(head, m) not in blocked]


def opponent_reach(request: dict, at_least_as_long: bool = False) -> Set[Point]:
    """Cells an opponent head could move into next turn (head-to-head danger zone).

    Only opponents whose head is visible are considered. With
    ``at_least_as_long`` only snakes that would win or tie a head-to-head count.
    """
    me = request["you"]
    b = request["board"]
    cells: Set[Point] = set()
    for s in opponents(request):
        if not s.get("head_visible", True) or not s["body"]:
            continue
        if at_least_as_long and s.get("length", len(s["body"])) < me["length"]:
            continue
        cells.update(neighbours(xy(s["body"][0]), b["width"], b["height"]))
    return cells


def flood_fill(start: Point, blocked: Set[Point], width: int, height: int,
               limit: Optional[int] = None) -> Set[Point]:
    """All cells reachable from ``start`` without crossing ``blocked``."""
    nb = neighbour_table(width, height)
    seen, queue = {start}, deque([start])
    while queue and (limit is None or len(seen) < limit):
        p = queue.popleft()
        for q in nb.get(p, ()):
            if q not in blocked and q not in seen:
                seen.add(q)
                queue.append(q)
    return seen


def space_after_move(request: dict, move: str) -> int:
    """Open area reachable after taking ``move`` (0 if the move is fatal now)."""
    b = request["board"]
    nxt = step(xy(request["you"]["head"]), move)
    blocked = blocked_cells(request)
    if not inside(nxt, b["width"], b["height"]) or nxt in blocked:
        return 0
    return len(flood_fill(nxt, blocked | {xy(request["you"]["head"])}, b["width"], b["height"]))


def bfs_distance(start: Point, targets: Iterable[Point], blocked: Set[Point],
                 width: int, height: int) -> Optional[int]:
    targets = set(targets)
    if start in targets:
        return 0
    seen, queue = {start}, deque([(start, 0)])
    while queue:
        p, d = queue.popleft()
        for q in neighbours(p, width, height):
            if q in blocked or q in seen:
                continue
            if q in targets:
                return d + 1
            seen.add(q)
            queue.append((q, d + 1))
    return None


def voronoi_cells(heads: Dict[str, Point], blocked: Set[Point], width: int, height: int) -> Dict[str, int]:
    """How many cells each snake reaches strictly before every other snake.

    A standard multiplayer leaf heuristic ("space you control"), used by the
    MCTS leaf evaluation.
    """
    owner: Dict[Point, Optional[str]] = {}
    dist: Dict[Point, int] = {}
    queue = deque()
    for sid, h in heads.items():
        if h in owner:      # two heads on one cell: nobody owns it
            owner[h] = None
        else:
            owner[h], dist[h] = sid, 0
            queue.append(h)
    nb = neighbour_table(width, height)
    while queue:
        p = queue.popleft()
        o = owner[p]
        for q in nb.get(p, ()):
            if q in blocked:
                continue
            if q not in dist:
                dist[q], owner[q] = dist[p] + 1, o
                queue.append(q)
            elif dist[q] == dist[p] + 1 and owner[q] != o:
                owner[q] = None     # tie: contested
    counts = {sid: 0 for sid in heads}
    for o in owner.values():
        if o is not None:
            counts[o] += 1
    return counts

