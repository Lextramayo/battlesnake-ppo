"""ASCII board for debugging: the true board, or what one snake sees."""
from __future__ import annotations

from typing import Optional

from ..core.engine import GameState
from ..core.visibility import Visibility

LETTERS = "ABCDEFGH"


def render(state: GameState, visibility: Visibility = Visibility(), viewer: Optional[str] = None) -> str:
    """Rows top (y = H-1) to bottom. Heads are capital letters, bodies lower case,
    food '*', hidden cells '~' (only when ``viewer`` is given on a hidden board)."""
    w, h = state.rules.width, state.rules.height
    grid = [["." for _ in range(w)] for _ in range(h)]
    for f in state.food:
        grid[f[1]][f[0]] = "*"
    for i, s in enumerate(state.snakes):
        if not s.alive:
            continue
        for p in s.body[1:]:
            if 0 <= p[0] < w and 0 <= p[1] < h:
                grid[p[1]][p[0]] = LETTERS[i].lower()
        if 0 <= s.head[0] < w and 0 <= s.head[1] < h:
            grid[s.head[1]][s.head[0]] = LETTERS[i]
    if viewer is not None and not visibility.is_full and state.snake(viewer).alive:
        seen = visibility.visible_cells(state.snake(viewer).head, w, h)
        for y in range(h):
            for x in range(w):
                if (x, y) not in seen:
                    grid[y][x] = "~"
    lines = [f"turn {state.turn}  " + "  ".join(
        f"{LETTERS[i]}={s.name}(len {s.length}, hp {s.health}{'' if s.alive else ', ' + str(s.eliminated_cause)})"
        for i, s in enumerate(state.snakes))]
    lines += [" ".join(row) for row in reversed(grid)]
    return "\n".join(lines) + "\n"
