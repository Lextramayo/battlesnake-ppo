"""Gymnasium env for PPO on the hisss Blackout setting (15x15, 4 snakes, radius 5).

Our learner is hisss player 0. Players 1-3 are opponents (built-in ``hungry`` /
``random_safe``, or any team ``BaseAgent`` through ``opponents.TeamAgent``). Every snake
gets its own fogged hisss JSON, and our observation goes through the same
``encode.observe`` as live play.

    env = BlackoutEnv(opponents=["hungry", "hungry", "random_safe"])
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_masks().argmax())

Use with sb3-contrib's MaskablePPO: it calls ``env.action_masks()``.

Reward (outcome first, like the tournament's 2 / 1 / 0 / 0 points): a placement reward
when our game ends, plus small shaping for eating. Change ``rewards`` to experiment.
Optional shaping, all off by default so old runs reproduce exactly:

* ``step``: per turn survived.
* ``space``: per turn, times my open-space advantage in [-1, 1]: (my flood-fill area minus
  the largest opponent flood-fill area) / board cells. Uses the full (unfogged) board,
  which is fine for a training reward; the policy still only sees its fogged view.
* ``h2h``: when an opponent dies by moving its head into the same cell as mine and I live
  (I was longer), per opponent.
"""
from __future__ import annotations

import json
from typing import Callable, Optional, Sequence, Union

import numpy as np

try:
    import gymnasium as gym
except ImportError as err:  # pragma: no cover
    raise ImportError("pip install gymnasium==1.2.3") from err

from .common import DELTAS, MOVES, FogMemory, View, flood_fill, safe_moves
from .encode import CHANNELS, FrameHistory, input_shape, observe
from .opponents import make_opponents

DEFAULT_REWARDS = {
    "place": {1: 1.0, 2: 0.4, 3: -0.6, 4: -1.0},   # by final placement among 4
    "food": 0.02,                                   # per apple eaten
    "step": 0.0,                                    # per turn survived
    "timeout": 0.0,                                 # if max_turns ends the episode
    "space": 0.0,                                   # per turn x open-space advantage in [-1, 1]
    "h2h": 0.0,                                     # per head-to-head collision won
    "h2h_risk": 0.0,
}


def seed_native(seed: int) -> None:
    from hisss.cpp.lib import CPP_LIB
    CPP_LIB.lib.set_seed(int(seed) % (2**31 - 1))   # process-wide RNG in hisss 1.3.0


def blackout_config():
    import hisss
    cfg = hisss.restricted_standard_config()        # 15x15, 4 players, view radius 5
    cfg.all_actions_legal = True                    # real rules: suicide moves are allowed
    return cfg


class BlackoutEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, opponents: Union[Sequence[str], Callable[[], list]] = ("hungry", "hungry", "random_safe"),
                 max_turns: int = 500, rewards: Optional[dict] = None, frames: int = 1):
        super().__init__()
        self.opponent_spec = opponents
        self.frames = frames                  # >1: add the last frames-1 turns (memory under fog)
        self.history = FrameHistory(frames)
        self.max_turns = max_turns
        self.rewards = {**DEFAULT_REWARDS, **(rewards or {})}
        c, h, w = input_shape(15, 15, frames)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(c, h, w), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(4)
        self.game = None
        self.game_id = "blackout-0"
        self.opponent_errors = 0              # opponent exceptions (they then play a random safe move)
        self.h2h_wins = 0                     # head-to-head collisions won (counted only when rewards["h2h"] != 0)
        self.opponents: list = []
        self.memory = FogMemory()
        self._mask = np.ones(4, dtype=bool)

    # ------------------------------------------------------------------ helpers
    def _request(self, player: int) -> dict:
        import hisss
        req = json.loads(hisss.to_battlesnake_json(self.game, player, include_eliminated=False))
        req["game"]["id"] = self.game_id      # hisss makes a new uuid on every call; agents key memory on it
        return req

    def _new_opponents(self, seed: int) -> list:
        spec = self.opponent_spec
        if callable(spec):
            return list(spec())
        return make_opponents(list(spec), seed=seed)

    def action_masks(self) -> np.ndarray:
        return self._mask.copy()

    def add_opponent_model(self, name: str) -> None:
        """Self-play: add a saved model (e.g. ``"ppo_sample:<zip>"``) to the opponent pool.
        Called by train_ppo through ``VecEnv.env_method``; takes effect from the next game."""
        if hasattr(self.opponent_spec, "add_model"):
            self.opponent_spec.add_model(name)

    def _bodies(self) -> dict:
        return {p: [(int(x), int(y)) for x, y in body] for p, body in self.game.all_player_pos().items()}

    def _space_advantage(self) -> float:
        """(my flood-fill area - largest opponent area) / cells, on the full board."""
        game = self.game
        alive = game.players_alive()
        bodies = self._bodies()
        blocked = {c for p in alive for c in bodies.get(p, [])}
        w, h = int(game.cfg.w), int(game.cfg.h)

        def area(p):
            body = bodies.get(p)
            if not body:
                return 0
            return flood_fill(body[0], blocked - {body[0]}, w, h) - 1   # free cells, not the head
        opp = [area(p) for p in alive if p != 0]
        if not opp:
            return 0.0
        return float(np.clip((area(0) - max(opp)) / (w * h), -1.0, 1.0))

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        import hisss
        game_seed = int(self.np_random.integers(2**31 - 1))
        seed_native(game_seed)
        if self.game is not None:
            self.game.close()
        self.game = hisss.BattleSnakeGame(blackout_config())
        self.game_id = f"blackout-{game_seed}"
        self.opponents = self._new_opponents(game_seed)
        assert len(self.opponents) == self.game.num_players - 1, "need exactly 3 opponents"
        for i, o in enumerate(self.opponents, start=1):
            o.start(self._request(i))
        self.memory = FogMemory()
        self.history = FrameHistory(self.frames)
        request = self._request(0)
        obs, self._mask = observe(request, self.memory, self.history)
        return obs, {"request": request, "action_mask": self._mask.copy()}

    def step(self, action):
        game = self.game
        me_len_before = int(game.player_lengths()[0])
        r = self.rewards
        heads_before = {p: b[0] for p, b in self._bodies().items() if b} if r["h2h"] else {}
        alive_before = set(game.players_alive())
        actions = []
        movers = list(game.players_at_turn())
        for p in movers:
            if p == 0:
                actions.append(int(action))
            else:
                request = self._request(p)
                try:
                    actions.append(MOVES.index(self.opponents[p - 1].move(request)))
                except Exception:
                    self.opponent_errors += 1
                    ok = safe_moves(View(request))
                    actions.append(int(self.np_random.choice(np.flatnonzero(ok))))
        game.step(tuple(actions))

        alive = game.players_alive()
        me_alive = 0 in alive
        reward = r["step"]
        if me_alive and int(game.player_lengths()[0]) > me_len_before:
            reward += r["food"]
        h2h_wins = 0
        if r["h2h"] and me_alive and 0 in heads_before:
            moved = dict(zip(movers, actions))
            my_head = self._bodies()[0][0]
            for p in alive_before - set(alive) - {0}:
                if p in heads_before and p in moved:
                    dx, dy = DELTAS[moved[p]]
                    if (heads_before[p][0] + dx, heads_before[p][1] + dy) == my_head:
                        h2h_wins += 1
            reward += r["h2h"] * h2h_wins
            self.h2h_wins += h2h_wins
        space_adv = None
        if r["space"] and me_alive and len(alive) > 1:
            space_adv = self._space_advantage()
            reward += r["space"] * space_adv

        terminated, truncated, place = False, False, None
        if not me_alive:
            place = 1 + len(alive)                    # everyone still alive outranks us
            terminated = True
        elif len(alive) == 1 or game.is_terminal():
            place = 1
            terminated = True
        elif game.turns_played >= self.max_turns:
            truncated = True
            reward += r["timeout"]
        if place is not None:
            reward += r["place"][place]

        info = {"turn": game.turns_played, "placement": place, "length": int(game.player_lengths()[0]),
                "opponents_alive": len(alive) - int(me_alive), "opponent_errors": self.opponent_errors,
                "h2h_wins": h2h_wins, "space_advantage": space_adv}
        if me_alive and not terminated:
            request = self._request(0)
            obs, self._mask = observe(request, self.memory, self.history)
        else:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            self._mask = np.ones(4, dtype=bool)
        info["action_mask"] = self._mask.copy()
        if terminated or truncated:
            self._end_opponents()
        return obs, float(reward), terminated, truncated, info

    def _end_opponents(self):
        for i, o in enumerate(self.opponents, start=1):
            try:
                o.end(self._request(i))
            except Exception:
                pass

    def render(self):
        return self.game.get_str_repr() if self.game is not None else ""

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None
