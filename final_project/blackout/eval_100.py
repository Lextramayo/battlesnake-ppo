"""100-game evaluation of saved PPO models, same opponents, seeds and scoring as evaluate_ppo.py.

Run from the folder that contains ``final_project``:

    python -m final_project.blackout.eval_100                 # every model below, both boards
    python -m final_project.blackout.eval_100 --models ppoA_ft_s0 ppoA_ft_s1 --boards blackout

Models are folder names in final_project/runs_ppo. Results are appended to
final_project/results/eval100.csv (one row per model and board). Games use seeds 10000+ (unseen).
Points: 1st = 2, 2nd = 1, otherwise 0; a random snake scores about 0.75.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

from .evaluate_ppo import POINTS, evaluate

PKG = Path(__file__).resolve().parents[1]
RUNS = PKG / "runs_ppo"
DEFAULT_MODELS = (
    [f"ppoA_s{i}" for i in range(3)]            # baseline, 3 frames
    + [f"ppoA_h2hrisk_s{i}" for i in range(3)]  # head-on risk penalty
    + [f"ppoA_f1_s{i}" for i in range(3)]       # from scratch, 1 frame, 300k
    + [f"ppoA_ft_s{i}" for i in range(3)]       # fine-tuned from ppo2_fo, 300k
    + [f"ppo2_fo_s{i}" for i in range(3)]       # the full-board source models (zero-shot in Blackout)
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--boards", nargs="+", default=["blackout", "full"])
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--opponents", nargs=3, default=["rule", "space", "random_safe"])
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--checkpoint", choices=["best", "last"], default="best")
    p.add_argument("--out", default=str(PKG / "results" / "eval100.csv"))
    a = p.parse_args(argv)

    import torch
    from sb3_contrib import MaskablePPO
    from ..core.visibility import Visibility
    torch.set_num_threads(1)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "checkpoint", "board", "games", "points", "ci95", "win_rate", "mean_place",
              "places", "mean_turns", "opp_errors", "seconds"]
    new_file = not out.exists()
    with out.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for name in a.models:
            path = RUNS / name / f"{a.checkpoint}.zip"
            if not path.exists():
                print(f"SKIP {name}: {path} not found", flush=True)
                continue
            model = MaskablePPO.load(str(path), device="cpu")
            for board in a.boards:
                t0 = time.time()
                r = evaluate(model, a.games, a.opponents, a.seed, deterministic=True,
                             env_kind="course", radius=Visibility.parse(board).radius)
                n, mean = r["games"], r["points"]
                var = sum(c * (POINTS[k] - mean) ** 2 for k, c in r["places"].items()) / max(n - 1, 1)
                ci = 1.96 * math.sqrt(var / n)
                secs = round(time.time() - t0)
                print(f"{name:18s} {board:8s} points {mean:.2f} +/- {ci:.2f}  win {r['win_rate']:.0%}  "
                      f"place {r['mean_place']:.2f}  turns {r['mean_turns']:.0f}  "
                      f"opp errors {r['opponent_errors']}  {secs}s", flush=True)
                writer.writerow({"model": name, "checkpoint": a.checkpoint, "board": board, "games": n,
                                 "points": round(mean, 3), "ci95": round(ci, 3),
                                 "win_rate": round(r["win_rate"], 3), "mean_place": round(r["mean_place"], 3),
                                 "places": json.dumps(r["places"]), "mean_turns": round(r["mean_turns"], 1),
                                 "opp_errors": r["opponent_errors"], "seconds": secs})
                fh.flush()


if __name__ == "__main__":
    main()