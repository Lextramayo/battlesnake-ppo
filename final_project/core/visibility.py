"""The two board settings: fully visible and partially observable.

One object, ``Visibility``, describes the setting, and ``observe`` turns a
full /move request into what that snake is allowed to see. All agents receive
their requests through it, in local games and in the HTTP server, so switching
setting is one command-line flag (``--radius full`` or ``--radius blackout``).

What a snake sees on a partially observable board (Lecture 8, FogSnake, and
the Project Guide's "Battlesnakes Blackout" settings):
* every cell within ``radius`` of its own head (Manhattan distance by default,
  ``metric="chebyshev"`` gives a square window instead). Blackout uses 5
  (``BLACKOUT_RADIUS``; ``--radius blackout`` on the command line);
* its own body, health and length always (it knows its own moves);
* food in visible cells, plus every apple that was spawned this turn: newly
  spawned food is globally visible on its spawning turn, then follows the
  normal visibility rule (pass ``spawned_food`` to ``observe``);
* for each opponent: only the body segments in visible cells, in their
  original order, plus its length (lengths are public in the lectures' model).
  Opponent health is hidden. ``head_visible`` says whether ``body[0]`` is
  really the head. Snakes with no visible segment are left out completely.

The request also gains ``board["visibility"]`` with the radius and the list of
visible cells, so encoders can add a "seen / unseen" channel and never
confuse "unknown" with "empty" (Lecture 3, ch. 7 exercise).

If the course's fog server sends a different format, adapt it to this shape
in ``from_external`` below; everything downstream stays the same.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Iterable, List, Optional, Set

from .engine import Point

FULL = None
BLACKOUT_RADIUS = 5       # Project Guide: "within 5 tiles of the agent's head"


@dataclass(frozen=True)
class Visibility:
    radius: Optional[int] = FULL          # None = fully visible board
    metric: str = "manhattan"             # "manhattan" (diamond) or "chebyshev" (square)
    hide_own_body: bool = False           # True = like the Lecture 8 PPO lab (own body outside view hidden)

    @property
    def is_full(self) -> bool:
        return self.radius is None

    @property
    def label(self) -> str:
        return "full" if self.is_full else f"r{self.radius}" + ("" if self.metric == "manhattan" else "sq")

    @classmethod
    def parse(cls, text: str) -> "Visibility":
        """'full' -> fully visible; 'blackout' -> Manhattan radius 5; '3' -> Manhattan radius 3;
        '3sq' -> 7x7 square window."""
        text = str(text).strip().lower()
        if text in ("full", "none", "all", "-1"):
            return cls()
        if text in ("blackout", "po", "partial"):
            return cls(BLACKOUT_RADIUS)
        if text.endswith("sq"):
            return cls(int(text[:-2]), "chebyshev")
        return cls(int(text))

    def visible_cells(self, head: Point, width: int, height: int) -> Set[Point]:
        if self.is_full:
            return {(x, y) for x in range(width) for y in range(height)}
        r, (hx, hy) = self.radius, head
        cells = set()
        for x in range(max(0, hx - r), min(width, hx + r + 1)):
            for y in range(max(0, hy - r), min(height, hy + r + 1)):
                d = abs(x - hx) + abs(y - hy) if self.metric == "manhattan" else max(abs(x - hx), abs(y - hy))
                if d <= r:
                    cells.add((x, y))
        return cells


def blackout() -> Visibility:
    """The Project Guide's Blackout setting (Manhattan radius 5)."""
    return Visibility(BLACKOUT_RADIUS)


def observe(request: dict, visibility: Visibility, spawned_food: Optional[Iterable] = None) -> dict:
    """Return the request as seen under ``visibility`` (a new dict; input untouched).

    ``spawned_food`` lists apples (``(x, y)`` tuples or ``{"x", "y"}`` dicts) that
    appeared this turn; they stay visible wherever they are, for this turn only.
    """
    if visibility.is_full:
        return request
    obs = copy.deepcopy(request)
    board, you = obs["board"], obs["you"]
    w, h = board["width"], board["height"]
    head = (you["head"]["x"], you["head"]["y"])
    seen = visibility.visible_cells(head, w, h)
    vis = lambda p: (p["x"], p["y"]) in seen

    fresh = {(p["x"], p["y"]) if isinstance(p, dict) else tuple(p) for p in (spawned_food or ())}
    board["food"] = [f for f in board["food"] if vis(f) or (f["x"], f["y"]) in fresh]
    board["hazards"] = [z for z in board.get("hazards", []) if vis(z)]
    snakes = []
    for s in board["snakes"]:
        if s["id"] == you["id"]:
            if visibility.hide_own_body:
                s["body"] = [p for p in s["body"] if vis(p)]
                you["body"] = list(s["body"])
            snakes.append(s)
            continue
        parts = [p for p in s["body"] if vis(p)]
        if not parts:
            continue
        head_visible = vis(s["body"][0])
        s = {"id": s["id"], "name": s.get("name", ""), "length": s["length"], "body": parts,
             "head_visible": head_visible, "latency": s.get("latency", "0"), "shout": "",
             "customizations": s.get("customizations", {})}
        if head_visible:
            s["head"] = parts[0]
        snakes.append(s)
    board["snakes"] = snakes
    board["visibility"] = {"radius": visibility.radius, "metric": visibility.metric,
                           "cells": [{"x": x, "y": y} for x, y in sorted(seen)]}
    return obs


def visible_set(request: dict) -> Set[Point]:
    """Visible cells of an observed request (all cells on a full board)."""
    board = request["board"]
    info = board.get("visibility")
    if not info:
        return {(x, y) for x in range(board["width"]) for y in range(board["height"])}
    return {(c["x"], c["y"]) for c in info["cells"]}


def is_partial(request: dict) -> bool:
    return bool(request["board"].get("visibility"))


def from_external(request: dict, visibility: Visibility) -> dict:
    """Normalise a request coming from an outside server.

    * Full board from the server but we want to practise fog: mask it here.
    * Already partial (our format): returned unchanged.
    Adjust this when the course's fog format is known.
    """
    if is_partial(request) or visibility.is_full:
        return request
    return observe(request, visibility)


def cells_list(cells: Set[Point]) -> List[dict]:
    return [{"x": x, "y": y} for x, y in sorted(cells)]
