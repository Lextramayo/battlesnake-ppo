"""Play a saved PPO model in BlackoutEnv games and report placements and tournament points.

    python -m final_project.blackout.evaluate_ppo --model final_project/runs_ppo/ppo_s0/best.zip --games 100
    python -m final_project.blackout.evaluate_ppo --model ... --opponents hungry team:hungry_agent:HungryAgent random_safe
    # PPO models as opponents ("ppo:<zip>" = most likely move, "ppo_sample:<zip>" = sampled)
    python -m final_project.blackout.evaluate_ppo --model final_project/runs_ppo/ppo_sp_s0/best.zip --opponents ppo:final_project/runs_ppo/ppo_s0/best.zip hungry random_safe

Points are the tournament's: 2 for 1st, 1 for 2nd, 0 otherwise (a random snake scores ~0.75).
"""
from __future__ import annotations

import argparse
import collections
import time

import numpy as np

from .hisss_env import BlackoutEnv

POINTS = {1: 2, 2: 1, 3: 0, 4: 0}


def evaluate(model, games: int = 50, opponents=("hungry", "hungry", "random_safe"),
             seed: int = 10_000, deterministic: bool = True, env_kind: str = "hisss",
             radius=5, board: int = 11) -> dict:
    """``env_kind="course"`` plays the Project Guide setting (11x11, ``radius`` None = full board)."""
    from .encode import frames_from_channels
    frames = frames_from_channels(model.observation_space.shape[0])
    if env_kind == "course":
        from .course_env import CourseEnv
        env = CourseEnv(opponents=list(opponents), radius=radius, board=board, frames=frames)
    else:
        env = BlackoutEnv(opponents=list(opponents), frames=frames)
    places, turns, ms = collections.Counter(), [], []
    for g in range(games):
        obs, _ = env.reset(seed=seed + g)
        while True:
            t0 = time.perf_counter()
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=deterministic)
            ms.append((time.perf_counter() - t0) * 1000)
            obs, _, term, trunc, info = env.step(int(action))
            if term or trunc:
                places[info["placement"] or 2] += 1      # a timeout counts as a shared 2nd
                turns.append(info["turn"])
                break
    env.close()
    n = sum(places.values())
    return {"games": n,
            "win_rate": places[1] / n,
            "mean_place": sum(p * c for p, c in places.items()) / n,
            "points": sum(POINTS[p] * c for p, c in places.items()) / n,
            "places": dict(sorted(places.items())),
            "mean_turns": float(np.mean(turns)),
            "ms_per_move": float(np.mean(ms)),
            "opponent_errors": env.opponent_errors}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--env", choices=["hisss", "course"], default="hisss",
                   help="hisss = 15x15 competition; course = Project Guide 11x11 (see --radius)")
    p.add_argument("--radius", default="blackout", help="--env course: full or blackout")
    p.add_argument("--opponents", nargs=3, default=None,
                   help="default hungry hungry random_safe (hisss) or rule space random_safe (course); "
                        "also team:<module>:<Class>, ppo:<zip>, ppo_sample:<zip>, or any course agent")
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--stochastic", action="store_true", help="sample moves instead of the most likely one")
    a = p.parse_args(argv)
    import torch
    from sb3_contrib import MaskablePPO
    torch.set_num_threads(1)
    model = MaskablePPO.load(a.model, device="cpu")
    course = a.env == "course"
    a.opponents = a.opponents or (["rule", "space", "random_safe"] if course else ["hungry", "hungry", "random_safe"])
    kw = {}
    if course:
        from ..core.visibility import Visibility
        kw = dict(env_kind="course", radius=Visibility.parse(a.radius).radius)
    r = evaluate(model, a.games, a.opponents, a.seed, deterministic=not a.stochastic, **kw)
    print(f"{a.model} vs {' '.join(a.opponents)} ({r['games']} games, {'course ' + a.radius if course else 'hisss'})")
    print(f"  points/game {r['points']:.2f} (random ~0.75)  win rate {r['win_rate']:.0%}  "
          f"mean place {r['mean_place']:.2f}  places {r['places']}")
    print(f"  mean turns {r['mean_turns']:.0f}  {r['ms_per_move']:.1f} ms/move  opponent errors {r['opponent_errors']}")


if __name__ == "__main__":
    main()
