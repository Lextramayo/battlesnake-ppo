"""Memory and belief for the partially observable board (Lecture 8 ch. 2, 5-7, 11).

``BoardMemory`` is updated with every observation of one game and remembers:
* when each cell was last seen (for "turns since seen" CNN channels),
* food seen earlier that is now out of view (still believed to be there),
* each opponent's last seen body, length and the turn it was seen.

``determinize`` samples one complete board that agrees with everything seen,
so a full-board method (MCTS on our engine, a full-board CNN) can run on it.
This is the "simple version that works" from Lecture 8 ch. 11: keep visible
things exactly, place remembered food, re-insert out-of-view opponents near
where they were last seen, and optionally sprinkle unseen food.

On a fully visible board the memory still works (everything is always seen),
so agents can use it unconditionally.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import copy

from .engine import MOVES, Point
from .board import inside, step, xy
from .visibility import visible_set


@dataclass
class OpponentMemory:
    id: str
    name: str
    length: int
    body: List[Point]          # last seen segments (visible part only)
    head_seen: bool
    turn: int                  # turn of that sighting


@dataclass
class BoardMemory:
    width: int = 11
    height: int = 11
    last_seen: Dict[Point, int] = field(default_factory=dict)
    food: Dict[Point, int] = field(default_factory=dict)          # believed food -> turn seen
    opponents: Dict[str, OpponentMemory] = field(default_factory=dict)
    turn: int = 0
    game_id: Optional[str] = None

    def update(self, request: dict) -> "BoardMemory":
        """Fold one observation into the memory (call once per /move)."""
        board = request["board"]
        gid = request.get("game", {}).get("id")
        if self.game_id is not None and gid != self.game_id:
            self.__init__()                         # new game: forget everything
        self.game_id = gid
        self.width, self.height, self.turn = board["width"], board["height"], request["turn"]
        seen = visible_set(request)
        for p in seen:
            self.last_seen[p] = self.turn
        # Food: drop believed food in cells we can see now, add visible food.
        for p in [p for p in self.food if p in seen]:
            del self.food[p]
        for f in board["food"]:
            self.food[xy(f)] = self.turn
        # Opponents: refresh those we can see; keep the rest as last seen.
        me = request["you"]["id"]
        alive_ids = set()
        for s in board["snakes"]:
            if s["id"] == me:
                continue
            alive_ids.add(s["id"])
            self.opponents[s["id"]] = OpponentMemory(
                s["id"], s.get("name", ""), s.get("length", len(s["body"])),
                [xy(p) for p in s["body"]], s.get("head_visible", True), self.turn)
        # Food under a remembered head was probably eaten; snakes we see nowhere stay remembered.
        return self

    # ---------------------------------------------------------------- queries
    def age(self, p: Point) -> Optional[int]:
        """Turns since cell ``p`` was last seen (None = never seen)."""
        t = self.last_seen.get(p)
        return None if t is None else self.turn - t

    def unseen_cells(self, request: dict) -> Set[Point]:
        seen = visible_set(request)
        return {(x, y) for x in range(self.width) for y in range(self.height)} - seen

    def hidden_opponents(self, request: dict) -> List[OpponentMemory]:
        """Opponents remembered but not visible in this request."""
        visible_ids = {s["id"] for s in request["board"]["snakes"]}
        return [o for o in self.opponents.values() if o.id not in visible_ids]

    # ---------------------------------------------------------- determinize
    def determinize(self, request: dict, rng: random.Random, food_density: float = 0.0,
                    max_opponent_age: int = 15) -> dict:
        """Sample one full /move request consistent with what has been seen.

        * Visible cells are kept exactly as observed.
        * Remembered food in unseen cells is kept.
        * Each unseen cell gets an extra apple with probability ``food_density``.
        * Opponents seen within ``max_opponent_age`` turns but not visible now
          are put back: their last seen body is shifted by a random walk of
          up to ``age`` steps (only through unseen, free cells), and truncated
          if it would cross something visible. Bodies that are only partly
          known are padded (stacked tail) to the snake's known length, so
          head-to-head outcomes in the simulation stay correct. Partially
          visible opponents whose head is hidden are simulated from their
          first visible segment (a known approximation to improve).
        Returns a new request without ``board["visibility"]``.
        """
        full = copy.deepcopy(request)
        board = full["board"]
        board.pop("visibility", None)
        seen = visible_set(request)
        occupied = {xy(p) for s in board["snakes"] for p in s["body"]}
        food = {xy(f) for f in board["food"]}
        for p in self.food:
            if p not in seen and p not in occupied:
                food.add(p)
        if food_density > 0:
            for p in self.unseen_cells(request):
                if p not in occupied and p not in food and rng.random() < food_density:
                    food.add(p)
        for o in self.hidden_opponents(request):
            age = self.turn - o.turn
            if age > max_opponent_age or not o.body:
                continue
            body = self._place_hidden_snake(o, age, seen, occupied, rng)
            if body:
                occupied.update(body)
                board["snakes"].append({
                    "id": o.id, "name": o.name, "health": 100, "length": max(o.length, len(body)),
                    "body": [{"x": x, "y": y} for x, y in body], "head": {"x": body[0][0], "y": body[0][1]},
                    "latency": "0", "shout": "", "determinized": True})
        board["food"] = [{"x": x, "y": y} for x, y in sorted(food) if (x, y) not in occupied]
        for s in board["snakes"]:
            s.setdefault("health", 100)
            # The engine uses len(body) as the length, which decides head-to-heads.
            # Pad partly visible bodies with stacked segments so the length stays right.
            known = s.get("length", len(s["body"]))
            if s["body"] and len(s["body"]) < known:
                s["body"] = s["body"] + [s["body"][-1]] * (known - len(s["body"]))
            if s["body"]:
                s["head"] = s["body"][0]
            s["length"] = len(s["body"])
        return full

    def _place_hidden_snake(self, o: OpponentMemory, age: int, seen: Set[Point],
                            occupied: Set[Point], rng: random.Random) -> List[Point]:
        body = list(o.body)
        for _ in range(age):          # random walk of the head through hidden free cells
            options = [step(body[0], m) for m in MOVES]
            options = [p for p in options if inside(p, self.width, self.height)
                       and p not in seen and p not in occupied and p not in body]
            if not options:
                break
            body.insert(0, rng.choice(options))
            body.pop()
        clean = []
        for p in body:
            if p in seen or p in occupied:
                break
            clean.append(p)
        return clean
