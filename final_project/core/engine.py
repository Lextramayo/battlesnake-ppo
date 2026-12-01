"""Pure-Python multiplayer Battlesnake engine (standard rules, no hazards).

Why this exists
---------------
* The official ``battlesnake.exe`` cannot hide parts of the board, so the
  partially observable setting can only be tested locally with our own engine.
* Search agents (MCTS) need a fast, copyable model of the game to simulate
  futures for *all* snakes, not just our own (HISSS in Exercise 6 was solo).
* Evaluation needs many seeded multiplayer games without starting HTTP servers.

The rules follow the official "standard" ruleset (docs.battlesnake.com/rules):
each turn, every live snake moves at the same time, loses 1 health, eats if its
head is on food (health back to 100, grows by one segment), then snakes are
eliminated for leaving the board, starving, hitting a body, or
losing a head-to-head (shorter snake dies, equal length -> both die), and
finally new food may spawn.

Coordinates are (x, y) tuples with (0, 0) bottom-left and "up" = y + 1, exactly
like the Battlesnake API.  ``GameState.to_request`` builds the same JSON that
the official engine sends to ``/move``, so every agent can be tested here and
then deployed unchanged.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

Point = Tuple[int, int]

MOVES = ("up", "down", "left", "right")
DELTAS: Dict[str, Point] = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}

# Elimination causes, using the official engine's names.
OUT_OF_BOUNDS = "wall-collision"
STARVATION = "out-of-health"
SELF_COLLISION = "snake-self-collision"
BODY_COLLISION = "snake-collision"
HEAD_TO_HEAD = "head-collision"


@dataclass
class Ruleset:
    """Game settings. Defaults match an official 11x11 standard game."""
    name: str = "standard"            # "standard" (multiplayer) or "solo"
    width: int = 11
    height: int = 11
    food_spawn_chance: int = 15       # percent chance per turn to add one apple
    minimum_food: int = 1             # always top food up to this many apples
    start_length: int = 3
    start_health: int = 100
    max_turns: Optional[int] = None   # local safety limit; None = play to the end

    def settings_json(self) -> dict:
        return {"foodSpawnChance": self.food_spawn_chance, "minimumFood": self.minimum_food,
                "hazardDamagePerTurn": 0}


@dataclass
class Snake:
    id: str
    name: str
    body: List[Point]
    health: int = 100
    eliminated_cause: Optional[str] = None
    eliminated_turn: Optional[int] = None
    eliminated_by: Optional[str] = None
    last_move: str = "up"

    @property
    def alive(self) -> bool:
        return self.eliminated_cause is None

    @property
    def head(self) -> Point:
        return self.body[0]

    @property
    def length(self) -> int:
        return len(self.body)

    def copy(self) -> "Snake":
        return Snake(self.id, self.name, list(self.body), self.health, self.eliminated_cause,
                     self.eliminated_turn, self.eliminated_by, self.last_move)

    def to_json(self) -> dict:
        body = [{"x": x, "y": y} for x, y in self.body]
        return {"id": self.id, "name": self.name, "health": self.health, "body": body,
                "latency": "0", "head": body[0], "length": len(body), "shout": "",
                "customizations": {"color": "#888888", "head": "default", "tail": "default"}}


@dataclass
class GameState:
    rules: Ruleset
    snakes: List[Snake]
    food: List[Point] = field(default_factory=list)
    turn: int = 0
    game_id: str = "local"
    # Food placed during the most recent spawn phase (start of game or end of the
    # last step). Blackout shows these apples to every snake for that one turn.
    spawned_food: List[Point] = field(default_factory=list)

    # ------------------------------------------------------------------ setup
    @classmethod
    def new_game(cls, snake_names: Iterable[str], rules: Optional[Ruleset] = None,
                 seed: Optional[int] = None, game_id: Optional[str] = None) -> "GameState":
        """Place snakes and food like the official standard map.

        On boards of at least 7x7 snakes start on the fixed spawn points
        (corners and edge midpoints, one cell in from the wall) in random
        order, with a 3-segment body stacked on one cell, and one apple next to
        each snake plus one in the centre. Smaller boards use random cells.
        """
        rules = rules or Ruleset()
        rng = random.Random(seed)
        names = list(snake_names)
        w, h = rules.width, rules.height
        mn, mx_x, mx_y, mid_x, mid_y = 1, w - 2, h - 2, (w - 1) // 2, (h - 1) // 2
        corners = [(mn, mn), (mn, mx_y), (mx_x, mn), (mx_x, mx_y)]
        cardinals = [(mn, mid_y), (mid_x, mn), (mid_x, mx_y), (mx_x, mid_y)]
        if w >= 7 and h >= 7 and len(names) <= 8:
            rng.shuffle(corners)
            rng.shuffle(cardinals)
            spawn = (corners + cardinals) if rng.random() < 0.5 else (cardinals + corners)
            if len(names) <= 4:   # official maps use the same group for up to 4 snakes
                group = corners if rng.random() < 0.5 else cardinals
                spawn = group + [p for p in spawn if p not in group]
        else:
            spawn = [(x, y) for x in range(w) for y in range(h)]
            rng.shuffle(spawn)
        if len(names) > len(spawn):
            raise ValueError("Too many snakes for this board.")
        snakes = [Snake(id=f"snake-{i}", name=name, body=[spawn[i]] * rules.start_length,
                        health=rules.start_health) for i, name in enumerate(names)]
        state = cls(rules=rules, snakes=snakes, game_id=game_id or f"local-{seed}")
        occupied = {s.head for s in snakes}
        centre = (mid_x, mid_y)
        for s in snakes:   # one apple diagonal to each snake, not towards the centre square
            hx, hy = s.head
            options = [(hx + dx, hy + dy) for dx in (-1, 1) for dy in (-1, 1)]
            options = [p for p in options if 0 <= p[0] < w and 0 <= p[1] < h and p != centre
                       and p not in occupied and p not in state.food]
            far = [p for p in options if _dist(p, centre) >= _dist(s.head, centre)]
            if far or options:
                state.food.append(rng.choice(far or options))
        if centre not in occupied and centre not in state.food and len(snakes) > 1:
            state.food.append(centre)
        state._top_up_food(rng)
        state.spawned_food = list(state.food)     # initial food counts as spawned on turn 0
        return state

    def copy(self) -> "GameState":
        return GameState(self.rules, [s.copy() for s in self.snakes], list(self.food),
                         self.turn, self.game_id, list(self.spawned_food))

    # -------------------------------------------------------------- queries
    def snake(self, snake_id: str) -> Snake:
        for s in self.snakes:
            if s.id == snake_id:
                return s
        raise KeyError(snake_id)

    def alive_snakes(self) -> List[Snake]:
        return [s for s in self.snakes if s.alive]

    def is_over(self) -> bool:
        alive = len(self.alive_snakes())
        if self.rules.max_turns is not None and self.turn >= self.rules.max_turns:
            return True
        if self.rules.name == "solo" or len(self.snakes) == 1:
            return alive == 0
        return alive <= 1

    def winner(self) -> Optional[str]:
        """Id of the last snake alive, or None for a draw / unfinished game."""
        alive = self.alive_snakes()
        return alive[0].id if len(alive) == 1 and len(self.snakes) > 1 else None

    def occupied(self) -> set:
        return {p for s in self.alive_snakes() for p in s.body}

    # ----------------------------------------------------------- the rules
    def step(self, moves: Dict[str, str], rng: Optional[random.Random] = None) -> None:
        """Advance one turn in place. ``moves`` maps snake id -> direction.

        A live snake without an entry repeats its last move (what the official
        engine does when a snake times out).
        """
        rng = rng or random
        self.spawned_food = []
        alive = self.alive_snakes()
        # 1. Move every snake at once.
        for s in alive:
            move = moves.get(s.id, s.last_move)
            if move not in DELTAS:
                move = s.last_move
            dx, dy = DELTAS[move]
            s.body.insert(0, (s.head[0] + dx, s.head[1] + dy))
            s.body.pop()
            s.last_move = move
        # 2. Reduce health.
        for s in alive:
            s.health -= 1
        # 3. Feed snakes (before elimination, so a snake on 1 health that eats survives).
        eaten = set()
        food = set(self.food)
        for s in alive:
            if s.head in food:
                s.health = self.rules.start_health
                s.body.append(s.body[-1])
                eaten.add(s.head)
        if eaten:
            self.food = [f for f in self.food if f not in eaten]
        # 4. Eliminate.
        self.turn += 1
        w, h = self.rules.width, self.rules.height
        for s in alive:
            x, y = s.head
            if not (0 <= x < w and 0 <= y < h):
                self._eliminate(s, OUT_OF_BOUNDS)
            elif s.health <= 0:
                self._eliminate(s, STARVATION)
        survivors = [s for s in alive if s.alive]
        results = []
        for s in survivors:
            cause, by = None, None
            if s.head in s.body[1:]:
                cause, by = SELF_COLLISION, s.id
            else:
                for other in survivors:
                    if other is not s and s.head in other.body[1:]:
                        cause, by = BODY_COLLISION, other.id
                        break
            if cause is None:
                for other in survivors:
                    if other is not s and other.head == s.head and s.length <= other.length:
                        cause, by = HEAD_TO_HEAD, other.id
                        break
            results.append((s, cause, by))
        for s, cause, by in results:   # apply together: all collisions are simultaneous
            if cause:
                self._eliminate(s, cause, by)
        # 5. Spawn food on the cells that are now free (the standard map does this last).
        self._spawn_food(rng)

    def _eliminate(self, snake: Snake, cause: str, by: Optional[str] = None) -> None:
        snake.eliminated_cause, snake.eliminated_turn, snake.eliminated_by = cause, self.turn, by

    def _free_cells(self) -> List[Point]:
        blocked = self.occupied() | set(self.food)
        return [(x, y) for x in range(self.rules.width) for y in range(self.rules.height)
                if (x, y) not in blocked]

    def _top_up_food(self, rng) -> None:
        missing = self.rules.minimum_food - len(self.food)
        if missing > 0:
            free = self._free_cells()
            new = rng.sample(free, min(missing, len(free)))
            self.food.extend(new)
            self.spawned_food.extend(new)

    def _spawn_food(self, rng) -> None:
        if len(self.food) < self.rules.minimum_food:
            self._top_up_food(rng)
        elif self.rules.food_spawn_chance > 0 and rng.random() * 100 < self.rules.food_spawn_chance:
            free = self._free_cells()
            if free:
                p = rng.choice(free)
                self.food.append(p)
                self.spawned_food.append(p)

    # ------------------------------------------------------- API conversion
    def to_request(self, you_id: str, timeout_ms: int = 500) -> dict:
        """The full (unmasked) /move request the official engine would send to ``you_id``."""
        you = self.snake(you_id)
        return {
            "game": {"id": self.game_id, "ruleset": {"name": self.rules.name, "version": "local",
                                                     "settings": self.rules.settings_json()},
                     "map": "standard", "timeout": timeout_ms, "source": "local"},
            "turn": self.turn,
            "board": {"height": self.rules.height, "width": self.rules.width,
                      "food": [{"x": x, "y": y} for x, y in self.food], "hazards": [],
                      "snakes": [s.to_json() for s in self.alive_snakes()]},
            "you": you.to_json(),
        }

    @classmethod
    def from_request(cls, request: dict) -> "GameState":
        """Rebuild a simulator state from a /move request (e.g. inside MCTS).

        Works on full boards. For partially observable requests, only what is
        visible is rebuilt: fill in the hidden part first (see core.memory).
        """
        board = request["board"]
        settings = request.get("game", {}).get("ruleset", {}).get("settings", {})
        name = request.get("game", {}).get("ruleset", {}).get("name", "standard")
        rules = Ruleset(name="solo" if name == "solo" else "standard",
                        width=board["width"], height=board["height"],
                        food_spawn_chance=settings.get("foodSpawnChance", 15),
                        minimum_food=settings.get("minimumFood", 1))
        snakes = []
        for s in board["snakes"]:
            body = [(p["x"], p["y"]) for p in s["body"]]
            if not body:
                continue
            snakes.append(Snake(s["id"], s.get("name", s["id"]), body, s.get("health", 100),
                                last_move=_last_move(body)))
        food = [(f["x"], f["y"]) for f in board["food"]]
        return cls(rules, snakes, food, request.get("turn", 0), request.get("game", {}).get("id", "live"))


def _dist(a: Point, b: Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _last_move(body: List[Point]) -> str:
    if len(body) > 1 and body[0] != body[1]:
        dx, dy = body[0][0] - body[1][0], body[0][1] - body[1][1]
        for move, delta in DELTAS.items():
            if delta == (dx, dy):
                return move
    return "up"
