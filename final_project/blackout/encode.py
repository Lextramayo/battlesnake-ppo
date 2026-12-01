"""One encoder for training (hisss JSON) and live play (official /move JSON).

``encode(request, memory)`` returns float32 ``(len(CHANNELS), 2H-1, 2W-1)``, centred on
my head (29 x 29 on the 15 x 15 board). Cells outside the board are marked as wall, so
the network always sees the same local picture around its head.

Call ``memory.update(View(request))`` before ``encode`` each turn (``observe`` does both).
Bump ``ENCODING_VERSION`` whenever the channels change, and refuse old checkpoints.

Memory under fog (optional, ``frames > 1``): a ``FrameHistory`` keeps the last ``frames - 1``
turns, and for each one adds ``HISTORY_CHANNELS`` (my body, visible opponent heads and bodies)
re-centred on my *current* head, so the network sees how opponents moved. With ``frames=1``
the observation is exactly the original 14 planes.
"""
from __future__ import annotations

from collections import deque
from typing import Optional, Tuple

import numpy as np

from .common import DELTAS, FogMemory, View, blocked_cells, safe_moves

CHANNELS = [
    "my_head",            # 1 at the centre
    "my_body",            # time-to-live: 1 at the head ... 1/len at the tail
    "food",               # food visible now (incl. food spawned this turn anywhere)
    "remembered_food",    # food seen earlier, not visible now (fades with age)
    "opp_head",           # visible opponent heads
    "opp_body",           # visible opponent segments
    "opp_remembered",     # opponent segments seen recently, now hidden (fades with age)
    "opp_reach_danger",   # cells next to a visible head of an opponent at least as long as me
    "wall",               # outside the board
    "visible",            # inside my view radius this turn
    "seen_recency",       # 1 = seen now, fades to 0 over AGE_SCALE turns
    "health",             # constant plane, health / 100
    "my_length",          # constant plane, length / 30 (clipped at 1)
    "opponents_alive",    # constant plane, alive opponents / 3
]
ENCODING_VERSION = "blackout_v1"
HISTORY_CHANNELS = ["past_my_body", "past_opp_head", "past_opp_body"]   # per extra frame, newest first
AGE_SCALE = 20.0


def num_channels(frames: int = 1) -> int:
    return len(CHANNELS) + len(HISTORY_CHANNELS) * (frames - 1)


def frames_from_channels(channels: int) -> int:
    """Inverse of ``num_channels``: how many frames a model with this input depth was trained on."""
    extra = channels - len(CHANNELS)
    if extra < 0 or extra % len(HISTORY_CHANNELS):
        raise ValueError(f"{channels} input channels do not match the Blackout encoder")
    return 1 + extra // len(HISTORY_CHANNELS)


def encoding_version(frames: int = 1) -> str:
    return ENCODING_VERSION if frames == 1 else f"{ENCODING_VERSION}_f{frames}"


def input_shape(width: int = 15, height: int = 15, frames: int = 1) -> Tuple[int, int, int]:
    return (num_channels(frames), 2 * height - 1, 2 * width - 1)


class FrameHistory:
    """The last ``frames - 1`` views of one game (one per snake). ``push`` after encoding a turn."""

    def __init__(self, frames: int = 1):
        self.frames = frames
        self.views = deque(maxlen=max(0, frames - 1))

    def push(self, view: View) -> None:
        if self.frames > 1:
            self.views.appendleft(view)            # newest first

    def planes(self, view: View) -> np.ndarray:
        """History planes centred on ``view``'s head; zeros for turns before the game started."""
        W, H = view.width, view.height
        k = len(HISTORY_CHANNELS)
        x = np.zeros((k * (self.frames - 1), 2 * H - 1, 2 * W - 1), dtype=np.float32)
        if view.me.head is None:
            return x
        ox, oy = (W - 1) - view.me.head[0], (H - 1) - view.me.head[1]
        for f, past in enumerate(self.views):
            base = f * k
            for p in past.me.segments:
                x[base, p[1] + oy, p[0] + ox] = 1.0
            for s in past.opponents:
                if s.head is not None:
                    x[base + 1, s.head[1] + oy, s.head[0] + ox] = 1.0
                for p in s.segments:
                    x[base + 2, p[1] + oy, p[0] + ox] = 1.0
        return x


def encode(request, memory: Optional[FogMemory] = None, view: Optional[View] = None) -> np.ndarray:
    view = view or View(request)
    W, H = view.width, view.height
    x = np.zeros(input_shape(W, H), dtype=np.float32)
    C = {name: i for i, name in enumerate(CHANNELS)}
    me = view.me
    if me.head is None:          # dead or malformed: nothing to see
        return x
    ox, oy = (W - 1) - me.head[0], (H - 1) - me.head[1]

    def put(ch, p, value=1.0):
        x[C[ch], p[1] + oy, p[0] + ox] = value

    x[C["wall"]] = 1.0
    x[C["wall"], oy:oy + H, ox:ox + W] = 0.0

    put("my_head", me.head)
    n = len(me.segments)
    for rank, p in enumerate(me.segments):
        put("my_body", p, (n - rank) / n)
    for p in view.food:
        put("food", p)
    for p in view.visible:
        put("visible", p)

    my_len = me.length
    for s in view.opponents:
        for p in s.segments:
            put("opp_body", p)
        if s.head is not None:
            put("opp_head", s.head)
            length = max(len(s.segments), memory.opp_length.get(s.id, 0) if memory else 0)
            if length >= my_len:
                for dx, dy in DELTAS:
                    q = (s.head[0] + dx, s.head[1] + dy)
                    if view.in_bounds(q):
                        put("opp_reach_danger", q)

    if memory is not None:
        for p, t in memory.food.items():
            if p not in view.visible:
                put("remembered_food", p, max(0.1, 1.0 - (memory.turn - t) / AGE_SCALE))
        for p, t in memory.opp_cells.items():
            if p not in view.visible:
                put("opp_remembered", p, max(0.1, 1.0 - (memory.turn - t) / memory.opp_ttl))
        for p, t in memory.last_seen.items():
            put("seen_recency", p, max(0.0, 1.0 - (memory.turn - t) / AGE_SCALE))
    else:
        for p in view.visible:
            put("seen_recency", p)

    x[C["health"]] = (me.health or 0) / 100.0
    x[C["my_length"]] = min(1.0, my_len / 30.0)
    x[C["opponents_alive"]] = len(view.opponents) / 3.0
    return x


def action_mask(request, memory: Optional[FogMemory] = None, view: Optional[View] = None) -> np.ndarray:
    """Boolean mask over MOVES (up, right, down, left) for MaskablePPO."""
    view = view or View(request)
    return np.array(safe_moves(view, memory), dtype=bool)


def observe(request, memory: FogMemory, history: Optional[FrameHistory] = None):
    """Update memory (and history) with this turn and return ``(obs, mask)``.
    Use this in training and live. ``history`` with ``frames > 1`` adds the past-turn planes."""
    view = View(request)
    memory.update(view)
    obs = encode(request, memory, view)
    if history is not None and history.frames > 1:
        obs = np.concatenate([obs, history.planes(view)])
        history.push(view)
    return obs, action_mask(request, memory, view)
