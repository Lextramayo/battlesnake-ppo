"""Play any Battlesnake HTTP server (for example the MCTS team's snakes) inside our games.

    python -m final_project.evaluate --agents "http:url=http://localhost:8080" \
        "ppo:model=final_project/runs_ppo/ppo2_po_s0/selfplay/snap_900000.zip,safety=1" \
        rule space --games 100 --radius full blackout --enforce-timeout

The server gets the usual /start, /move and /end calls. Requests are converted to
the hisss / course format the MCTS team's servers expect (``to_hisss``):

* every food item carries ``spawn_turn`` (the turn we first saw it; newly spawned
  food is visible everywhere on its spawn turn, so this is its real spawn turn);
* the ruleset settings include ``viewRadius``, ``royale`` and ``squad``;
* snake colours are a ``#rrggbb`` string on the full board (the official format, which the
  MCTS team's full-board server requires) and an RGB list on the Blackout board (which their
  Blackout servers require); ``color=hex`` or ``color=rgb`` forces one format;
* on the Blackout board, an opponent whose head is hidden gets head ``{-1, -1}``,
  and an opponent seen earlier but now fully hidden is sent as
  ``head {-1, -1}, body [{-1, -1}], health 0, length 1``, as hisss does.
  Opponent health is hidden in our simulator, so visible opponents are sent with
  health 100.

The agent never sees more than our masked request, so the comparison stays fair.
If the server does not answer within ``timeout_ms`` the snake repeats its last
move, like the official engine.
"""
from __future__ import annotations

import copy
import json
import urllib.request
from typing import Dict, Optional, Tuple

from .base import Agent, register

HIDDEN = {"x": -1, "y": -1}


def _rgb(color) -> list:
    if isinstance(color, (list, tuple)) and len(color) == 3:
        return list(color)
    text = str(color or "#888888").lstrip("#")
    try:
        return [int(text[i:i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return [136, 136, 136]


def _hex(color) -> str:
    return "#{:02X}{:02X}{:02X}".format(*_rgb(color))


def _color(color, fmt: str):
    return _rgb(color) if fmt == "rgb" else _hex(color)


def _snake(s: dict, me: bool, fmt: str = "rgb") -> dict:
    body = list(s.get("body", []))
    head_visible = s.get("head_visible", True)
    head = s.get("head") or (body[0] if body and head_visible else None)
    if not head_visible:
        head = dict(HIDDEN)
        body = [dict(HIDDEN)] + body
    cust = s.get("customizations") or {}
    return {"id": s["id"], "name": s.get("name", s["id"]), "length": s.get("length", len(body)),
            "latency": str(s.get("latency", "0")), "squad": "", "shout": "",
            "health": s.get("health", 100) if (me or "health" in s) else 100,
            "head": head or dict(HIDDEN), "body": body or [dict(HIDDEN)],
            "customizations": {"color": _color(cust.get("color"), fmt), "head": cust.get("head", "default"),
                               "tail": cust.get("tail", "default")}}


def to_hisss(request: dict, spawn_turns: Dict[Tuple[int, int], int],
             known: Dict[str, str], color: str = "auto") -> dict:
    """Convert one of our (possibly masked) requests to the hisss / course format.

    ``spawn_turns`` and ``known`` (snake id -> name) are per-game memories that this
    function updates. ``color`` is ``auto`` (hex string on the full board, RGB list in
    Blackout), ``hex`` or ``rgb``.
    """
    req = copy.deepcopy(request)
    board, game = req["board"], req.setdefault("game", {})
    turn = req.get("turn", 0)
    you_id = req["you"]["id"]
    vis = board.pop("visibility", None)
    fmt = color if color in ("hex", "rgb") else ("rgb" if vis else "hex")

    food = []
    for f in board.get("food", []):
        key = (f["x"], f["y"])
        spawn_turns.setdefault(key, turn)
        food.append({"x": f["x"], "y": f["y"], "spawn_turn": spawn_turns[key]})
    board["food"] = food
    board["hazards"] = [{"x": z["x"], "y": z["y"]} for z in board.get("hazards", [])]

    snakes = [_snake(s, s["id"] == you_id, fmt) for s in board.get("snakes", [])]
    present = {s["id"] for s in snakes}
    for s in snakes:
        known[s["id"]] = s["name"]
    if vis:                                     # Blackout: keep hidden opponents as placeholders
        for sid, name in known.items():
            if sid not in present:
                snakes.append({"id": sid, "name": name, "length": 1, "latency": "0", "squad": "",
                               "shout": "", "health": 0, "head": dict(HIDDEN), "body": [dict(HIDDEN)],
                               "customizations": {"color": _color(None, fmt), "head": "default",
                                                  "tail": "default"}})
    board["snakes"] = snakes
    req["you"] = next(s for s in snakes if s["id"] == you_id)

    rules = game.setdefault("ruleset", {"name": "standard", "version": "local"})
    rules.setdefault("name", "standard")
    rules.setdefault("version", "local")
    settings = rules.setdefault("settings", {})
    settings.setdefault("foodSpawnChance", 15)
    settings.setdefault("minimumFood", 1)
    settings.setdefault("hazardDamagePerTurn", 0)
    settings["viewRadius"] = vis["radius"] if vis else None
    settings.setdefault("royale", {"shrinkEveryNTurns": 0})
    settings.setdefault("squad", {"allowBodyCollisions": False, "sharedElimination": False,
                                  "sharedHealth": False, "sharedLength": False})
    game.setdefault("id", "local")
    game.setdefault("map", "standard")
    game.setdefault("source", "local")
    game.setdefault("timeout", 500)
    return req


class HttpAgent(Agent):
    name = "http"

    def __init__(self, url: str = "http://localhost:8080", timeout_ms: float = 450, color: str = "auto"):
        self.url = url.rstrip("/")
        self.color = color
        self.timeout = timeout_ms / 1000.0
        self.last_move = "up"
        self.timeouts = 0
        self._spawn: Dict[Tuple[int, int], int] = {}
        self._known: Dict[str, str] = {}

    def _post(self, path: str, request: dict, timeout: float) -> Optional[dict]:
        body = json.dumps(to_hisss(request, self._spawn, self._known, self.color)).encode()
        req = urllib.request.Request(self.url + path, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode() or "{}"
        return json.loads(text)

    def start(self, request: dict) -> None:
        self._spawn, self._known, self.last_move = {}, {}, "up"
        try:
            self._post("/start", request, 5.0)
        except Exception:
            pass

    def move(self, request: dict) -> str:
        try:
            move = (self._post("/move", request, self.timeout) or {}).get("move")
        except Exception:
            move = None
            self.timeouts += 1
        if move in ("up", "down", "left", "right"):
            self.last_move = move
        return self.last_move

    def end(self, request: dict) -> None:
        try:
            self._post("/end", request, 5.0)
        except Exception:
            pass


@register("http", "Any Battlesnake HTTP server, e.g. http:url=http://localhost:8080 (MCTS team's snakes); "
                  "color=auto|hex|rgb")
def _http(url: str = "http://localhost:8080", timeout_ms: float = 450, color: str = "auto", **kw):
    return HttpAgent(url=url, timeout_ms=timeout_ms, color=color)
