"""Shared board encoder for the neural (CNN) and deep-RL agents, multiplayer + fog.

``encode(request, memory=None, ego=False)`` returns a float32 array shaped
``(len(CHANNELS), H, W)``. It adds what the lectures' "Your final agents"
chapters ask for on top of the Exercise 3 channels:

* opponent heads, opponent bodies with time-to-live, and bodies of opponents
  at least as long as you (a head-to-head with them kills you);
* "cells an opponent head can reach next turn";
* a ``visible`` channel (1 = seen this turn), so hidden is never mistaken for
  empty, plus memory channels from ``BoardMemory``: how recently each cell was
  seen and where food was last seen;
* ``ego=True`` centres the board on your head (size 2W-1 x 2H-1, outside
  cells marked as wall), which is natural with a view radius and works for
  any board size.

It uses NumPy only, so it can run anywhere; convert with
``torch.from_numpy`` in the network code. Bump ``ENCODING_VERSION`` whenever
the channels change, and refuse checkpoints trained on another version.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .board import neighbours, xy
from .memory import BoardMemory
from .visibility import visible_set

CHANNELS = [
    "my_head", "my_body_ttl", "food",
    "opp_head", "opp_body_ttl", "opp_at_least_as_long", "opp_reach",
    "wall", "visible", "seen_recency", "remembered_food",
    "health", "my_length",
]
ENCODING_VERSION = "final_v1"
AGE_SCALE = 20.0      # seen_recency fades to 0 over this many turns


def encode(request: dict, memory: Optional[BoardMemory] = None, ego: bool = False) -> np.ndarray:
    board, you = request["board"], request["you"]
    W, H = board["width"], board["height"]
    head = xy(you["head"])
    if ego:
        out_w, out_h = 2 * W - 1, 2 * H - 1
        ox, oy = (W - 1) - head[0], (H - 1) - head[1]      # board cell (x,y) -> (x+ox, y+oy)
    else:
        out_w, out_h, ox, oy = W, H, 0, 0
    x = np.zeros((len(CHANNELS), out_h, out_w), dtype=np.float32)
    C = {name: i for i, name in enumerate(CHANNELS)}

    def put(ch, p, value=1.0):
        x[C[ch], p[1] + oy, p[0] + ox] = value

    # Walls: everything outside the real board (ego view), or the outer ring (absolute view).
    if ego:
        x[C["wall"]] = 1.0
        x[C["wall"], oy:oy + H, ox:ox + W] = 0.0
    else:
        x[C["wall"], [0, H - 1], :] = 1.0
        x[C["wall"], :, [0, W - 1]] = 1.0

    my_body = [xy(p) for p in you["body"]]
    put("my_head", head)
    for rank, p in enumerate(my_body):
        put("my_body_ttl", p, (len(my_body) - rank) / len(my_body))
    for f in board["food"]:
        put("food", xy(f))

    for s in board["snakes"]:
        if s["id"] == you["id"] or not s["body"]:
            continue
        length = s.get("length", len(s["body"]))
        body = [xy(p) for p in s["body"]]
        head_visible = s.get("head_visible", True)
        offset = 0 if head_visible else 1   # unknown rank if the head is hidden: assume just behind it
        for rank, p in enumerate(body):
            put("opp_body_ttl", p, max(length - rank - offset, 1) / length)
            if length >= you["length"]:
                put("opp_at_least_as_long", p)
        if head_visible:
            put("opp_head", body[0])
            for q in neighbours(body[0], W, H):
                put("opp_reach", q)

    seen = visible_set(request)
    for p in seen:
        put("visible", p)
    if memory is not None:
        for p, t in memory.last_seen.items():
            age = memory.turn - t
            put("seen_recency", p, max(0.0, 1.0 - age / AGE_SCALE))
        for p in memory.food:
            if p not in seen:
                put("remembered_food", p)
    else:
        for p in seen:
            put("seen_recency", p)

    x[C["health"]] = you["health"] / 100.0
    x[C["my_length"]] = you["length"] / float(W * H)
    return x


def input_shape(width: int = 11, height: int = 11, ego: bool = False):
    return (len(CHANNELS), 2 * height - 1, 2 * width - 1) if ego else (len(CHANNELS), height, width)
