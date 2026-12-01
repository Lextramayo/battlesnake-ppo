"""Play one local multiplayer game between any agents, on either board setting."""
from __future__ import annotations

import random
import time
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ..agents.base import Agent
from ..core.engine import GameState, Ruleset
from ..core.visibility import Visibility, observe
from .render import render


@dataclass
class SeatResult:
    seat: int
    agent: str
    snake_id: str
    placement: float          # 1 = winner; ties share the average place
    won: bool
    turns_survived: int
    final_length: int
    death_cause: Optional[str]
    killed_by: Optional[str]
    moves: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    timeouts: int = 0
    errors: int = 0

    @property
    def mean_ms(self) -> float:
        return self.total_ms / max(self.moves, 1)


@dataclass
class GameResult:
    seed: int
    visibility: str
    turns: int
    winner: Optional[str]     # agent name of the winner, None = draw
    seats: List[SeatResult] = field(default_factory=list)


def play_game(agents: Sequence[Agent], seed: int = 0, rules: Optional[Ruleset] = None,
              visibility: Visibility = Visibility(), timeout_ms: float = 500,
              enforce_timeout: bool = False, show: bool = False, show_seat: Optional[int] = None,
              max_turns: int = 500) -> GameResult:
    """Run one game. Agent i controls snake i (seat positions are random per seed).

    ``visibility`` masks every snake's request (each sees its own view).
    With ``enforce_timeout`` a move slower than ``timeout_ms`` is replaced by
    the snake's previous move, as the official engine does.
    """
    rules = rules or Ruleset(name="solo" if len(agents) == 1 else "standard")
    if rules.max_turns is None:
        rules.max_turns = max_turns
    rng = random.Random(seed)
    state = GameState.new_game([a.name for a in agents], rules, seed=seed, game_id=f"local-{seed}")
    ids = [s.id for s in state.snakes]
    stats = {sid: SeatResult(i, agents[i].name, sid, 0, False, 0, 0, None, None) for i, sid in enumerate(ids)}
    for i, a in enumerate(agents):
        _safe_call(a.start, observe(state.to_request(ids[i], int(timeout_ms)), visibility, state.spawned_food))

    while not state.is_over():
        if show:
            print(render(state, visibility, None if show_seat is None else ids[show_seat]))
        moves: Dict[str, str] = {}
        for i, a in enumerate(agents):
            sid = ids[i]
            if not state.snake(sid).alive:
                continue
            request = observe(state.to_request(sid, int(timeout_ms)), visibility, state.spawned_food)
            t0 = time.perf_counter()
            move, ok = _safe_call(a.move, request)
            ms = (time.perf_counter() - t0) * 1000
            st = stats[sid]
            st.moves += 1
            st.total_ms += ms
            st.max_ms = max(st.max_ms, ms)
            if not ok:
                st.errors += 1
                continue                       # engine repeats the last move
            if ms > timeout_ms:
                st.timeouts += 1
                if enforce_timeout:
                    continue
            moves[sid] = move
        state.step(moves, rng)

    if show:
        print(render(state, visibility, None if show_seat is None else ids[show_seat]))
    for i, a in enumerate(agents):
        _safe_call(a.end, observe(state.to_request(ids[i], int(timeout_ms)), visibility, state.spawned_food))

    _assign_placements(state, stats)
    winner_id = state.winner()
    return GameResult(seed, visibility.label, state.turn,
                      stats[winner_id].agent if winner_id else None, [stats[i] for i in ids])


def _assign_placements(state: GameState, stats: Dict[str, SeatResult]):
    """Later elimination = better place; snakes still alive share first place."""
    end_turn = state.turn + 1
    death = {s.id: (s.eliminated_turn if not s.alive else end_turn) for s in state.snakes}
    for s in state.snakes:
        st = stats[s.id]
        better = sum(1 for o in state.snakes if death[o.id] > death[s.id])
        tied = sum(1 for o in state.snakes if death[o.id] == death[s.id])
        st.placement = better + (tied + 1) / 2
        st.won = state.winner() == s.id or (len(state.snakes) == 1 and s.alive)
        st.turns_survived = death[s.id] - 1 if not s.alive else state.turn
        st.final_length = s.length
        st.death_cause = s.eliminated_cause
        st.killed_by = stats[s.eliminated_by].agent if s.eliminated_by in stats else None


def _safe_call(fn, *args):
    try:
        return fn(*args), True
    except Exception:
        traceback.print_exc()
        return None, False
