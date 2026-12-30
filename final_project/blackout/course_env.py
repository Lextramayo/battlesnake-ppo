"""Gymnasium env for PPO in the Project Guide setting: the course's own 11x11 simulator.

Same interface and reward as ``hisss_env.BlackoutEnv``, but the game runs on
``final_project/core`` (the engine, visibility rules and opponents that MCTS and DQN use),
so PPO is trained and evaluated under exactly the report's conditions:

* 11 x 11 board, 4 snakes, free-for-all, standard rules;
* ``radius=None`` = full board (Battlesnakes), ``radius=5`` = Blackout (only cells within
  Manhattan distance 5 of the head; new food visible everywhere on its spawn turn);
* opponents are course agents by name (``rule``, ``space``, ``random_safe``, ...) or saved
  PPO models (``ppo:<zip>`` / ``ppo_sample:<zip>``). By default each game uses 3 different
  opponents, as the guide requires.

    env = CourseEnv(opponents=["rule", "space", "random_safe"], radius=5)

Our learner is ``snake-0``; the engine randomises the start positions per seed.
The observation is ``encode.observe`` on the learner's (masked) request, the same call as
live play, so the encoder is identical in training, ``evaluate.py`` and the server.
"""
from __future__ import annotations

import random
from typing import Callable, Optional, Sequence, Union

import numpy as np

try:
    import gymnasium as gym
except ImportError as err:  # pragma: no cover
    raise ImportError("pip install gymnasium==1.2.3") from err

from .common import DELTAS, MOVES, FogMemory, View, flood_fill, safe_moves
from .encode import FrameHistory, input_shape, observe
from .hisss_env import DEFAULT_REWARDS
from .ppo_agent import safety_mask

ME = "snake-0"

def in_h2h_risk(my_head, my_length: int, others) -> bool:
    for head, length in others:
        distance = abs(my_head[0] - head[0]) + abs(my_head[1] - head[1])
        if distance == 1 and length >= my_length:
            return True
    return False

def make_course_opponent(name: str, seed: Optional[int] = None):
    """A course agent (``final_project.agents``) by spec, or a saved PPO model."""
    if name.startswith(("ppo:", "ppo_sample:")):
        from .opponents import make_opponent
        return make_opponent(name, seed)
    from ..agents.base import make_agent
    kwargs = {}
    if name in ("random", "random_safe", "space"):
        kwargs["seed"] = seed
    try:
        return make_agent(name, **kwargs)
    except TypeError:
        return make_agent(name)


class CourseEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, opponents: Union[Sequence[str], Callable[[], list]] = ("rule", "space", "random_safe"),
                 radius: Optional[int] = 5, board: int = 11, max_turns: int = 500,
                 rewards: Optional[dict] = None, frames: int = 1, train_safety: int = 0):
        super().__init__()
        from ..core.engine import Ruleset
        from ..core.visibility import Visibility
        self.opponent_spec = opponents
        self.visibility = Visibility(radius)
        self.board = board
        self.rules = Ruleset(width=board, height=board, max_turns=max_turns)
        self.max_turns = max_turns
        self.rewards = {**DEFAULT_REWARDS, **(rewards or {})}
        self.frames = frames
        # 0 = off (original behaviour); 1 or 2 = apply that level of the play-time safety filter
        # to the learner's action mask during training. The opponents are not affected.
        self.train_safety = int(train_safety)
        c, h, w = input_shape(board, board, frames)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(c, h, w), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(4)
        self.state = None
        self.opponents: list = []
        self.opponent_errors = 0
        self.h2h_wins = 0
        self.memory = FogMemory()
        self.history = FrameHistory(frames)
        self.rng = random.Random()
        self._mask = np.ones(4, dtype=bool)

    # ------------------------------------------------------------------ helpers
    def _request(self, sid: str) -> dict:
        from ..core.visibility import observe as fog
        return fog(self.state.to_request(sid), self.visibility, self.state.spawned_food)

    def _new_opponents(self, seed: int) -> list:
        spec = self.opponent_spec
        if callable(spec):
            return list(spec())
        return [make_course_opponent(n, seed + i) for i, n in enumerate(spec)]

    def _observe_me(self, request: dict):
        """The learner's observation and action mask, with the safety filter if it is on.
        Same order as ``PPOAgent.move``: ``observe`` updates the memory, then the filter reads it."""
        obs, mask = observe(request, self.memory, self.history)
        if self.train_safety:
            mask = safety_mask(View(request), self.memory, mask, level=self.train_safety)
        return obs, mask

    def action_masks(self) -> np.ndarray:
        return self._mask.copy()

    def add_opponent_model(self, name: str) -> None:
        if hasattr(self.opponent_spec, "add_model"):
            self.opponent_spec.add_model(name)

    def _alive_ids(self):
        return [s.id for s in self.state.alive_snakes()]

    def _space_advantage(self) -> float:
        alive = self.state.alive_snakes()
        blocked = {p for s in alive for p in s.body}
        n = self.board

        def area(s):
            return flood_fill(s.body[0], blocked - {s.body[0]}, n, n) - 1
        me = self.state.snake(ME)
        opp = [area(s) for s in alive if s.id != ME]
        if not opp or not me.alive:
            return 0.0
        return float(np.clip((area(me) - max(opp)) / (n * n), -1.0, 1.0))

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        from ..core.engine import GameState
        game_seed = int(self.np_random.integers(2**31 - 1))
        self.rng = random.Random(game_seed)
        self.opponents = self._new_opponents(game_seed)
        assert len(self.opponents) == 3, "need exactly 3 opponents"
        names = ["ppo"] + [getattr(o, "name", "opp") for o in self.opponents]
        self.state = GameState.new_game(names, self.rules, seed=game_seed, game_id=f"course-{game_seed}")
        for i, o in enumerate(self.opponents, start=1):
            try:
                o.start(self._request(f"snake-{i}"))
            except Exception:
                self.opponent_errors += 1
        self.memory = FogMemory()
        self.history = FrameHistory(self.frames)
        request = self._request(ME)
        obs, self._mask = self._observe_me(request)
        return obs, {"request": request, "action_mask": self._mask.copy()}

    def step(self, action):
        state, r = self.state, self.rewards
        me = state.snake(ME)
        len_before = me.length
        alive_before = set(self._alive_ids())
        heads_before = {s.id: s.body[0] for s in state.alive_snakes()}
        moves = {ME: MOVES[int(action)]}
        for i, o in enumerate(self.opponents, start=1):
            sid = f"snake-{i}"
            if sid not in alive_before:
                continue
            request = self._request(sid)
            try:
                moves[sid] = o.move(request)
            except Exception:
                self.opponent_errors += 1
                ok = safe_moves(View(request))
                moves[sid] = MOVES[int(self.rng.choice(np.flatnonzero(ok)))]
        state.step(moves, self.rng)

        alive = set(self._alive_ids())
        me_alive = me.alive
        reward = r["step"]
        
        if r.get("h2h_risk", 0.0) and me_alive:
            others = [(s.body[0], len(s.body)) for s in state.alive_snakes() if s.id != ME and s.body]
            if in_h2h_risk(me.body[0], len(me.body), others):
                reward -= r["h2h_risk"]
        
        if me_alive and me.length > len_before:
            reward += r["food"]
        h2h_wins = 0
        if r["h2h"] and me_alive:
            for sid in alive_before - alive - {ME}:
                s = state.snake(sid)
                if s.eliminated_cause == "head-collision" and s.eliminated_by == ME:
                    h2h_wins += 1
            reward += r["h2h"] * h2h_wins
            self.h2h_wins += h2h_wins
        space_adv = None
        if r["space"] and me_alive and len(alive) > 1:
            space_adv = self._space_advantage()
            reward += r["space"] * space_adv

        terminated, truncated, place = False, False, None
        if not me_alive:
            # everyone still alive outranks us; dying together with the last opponents is a draw
            place = 1 + len(alive) if alive else 2
            terminated = True
        elif len(alive) == 1:
            place = 1
            terminated = True
        elif state.turn >= self.max_turns:
            truncated = True
            reward += r["timeout"]
        if place is not None:
            reward += r["place"][place]

        info = {"turn": state.turn, "placement": place, "length": me.length,
                "opponents_alive": len(alive) - int(me_alive), "opponent_errors": self.opponent_errors,
                "h2h_wins": h2h_wins, "space_advantage": space_adv}
        if me_alive and not terminated:
            obs, self._mask = self._observe_me(self._request(ME))
        else:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            self._mask = np.ones(4, dtype=bool)
        info["action_mask"] = self._mask.copy()
        if terminated or truncated:
            for i, o in enumerate(self.opponents, start=1):
                try:
                    o.end(self._request(f"snake-{i}"))
                except Exception:
                    pass
        return obs, float(reward), terminated, truncated, info

    def render(self):
        from ..sim.render import render
        return render(self.state, self.visibility) if self.state is not None else ""

    def close(self):
        self.state = None