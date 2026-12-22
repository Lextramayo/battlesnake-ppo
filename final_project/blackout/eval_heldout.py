"""Held-out opponent test: play a saved PPO model against opponents it never trained against.

Run from the folder that contains ``final_project`` (see the guide):

    python -m final_project.blackout.eval_heldout final_project/runs_ppo/ppo2_fo_s0/best.zip

By default: opponents mcts dqn_fo random, 50 games, on BOTH boards (full = Battlesnakes,
blackout = radius 5). Game seeds start at 10000 (unseen: training/validation use < 10000) and
are identical for every model and board, so results are directly comparable.
Scoring matches evaluate_ppo.py: 1st = 2 points, 2nd = 1, 3rd/4th = 0 (random snake ~0.75);
a game that hits the turn limit counts as a shared 2nd.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import itertools
import json
import math
import sys
import time
from pathlib import Path

from .course_env import CourseEnv, make_course_opponent

POINTS = {1: 2, 2: 1, 3: 0, 4: 0}
RESULTS = Path(__file__).resolve().parents[1] / "results"


# ---------------------------------------------------------------- our own MCTS as an opponent
def load_mcts_module(path):
    """Import the standalone MCTS file (snake_blackout_combined.py) from any location."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"MCTS file not found: {path}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module           # pydantic needs the module to be registered
    spec.loader.exec_module(module)
    return module


def _hex_to_rgb(color):
    """'#888888' -> [136, 136, 136]; anything else is returned unchanged."""
    if isinstance(color, str) and color.startswith("#") and len(color) == 7:
        return [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return color


def fix_request(request, first_seen):
    """Make a simulator request match what the MCTS file's data models require.

    The simulator leaves out a few fields that the MCTS file insists on, and sends colours as
    '#rrggbb' text. None of them influences the MCTS's moves:
      * ruleset.settings.royale / squad  -> unused by the MCTS, filled with the usual values
      * food[].spawn_turn                -> the first turn we saw that food (only matters if
                                            FOOD_DECAY_REFERENCE=spawn_turn; the default
                                            last_seen ignores it)
      * snake colours                    -> converted to [r, g, b]
    """
    req = copy.deepcopy(request)
    settings = req["game"]["ruleset"]["settings"]
    settings.setdefault("royale", {"shrinkEveryNTurns": 25})
    settings.setdefault("squad", {"allowBodyCollisions": False, "sharedElimination": False,
                                  "sharedHealth": False, "sharedLength": False})
    turn = req.get("turn", 0)
    for food in req["board"]["food"]:
        if "spawn_turn" not in food:
            food["spawn_turn"] = first_seen.setdefault((food["x"], food["y"]), turn)
    for snake in list(req["board"]["snakes"]) + [req["you"]]:
        custom = snake.get("customizations")
        if isinstance(custom, dict):
            custom["color"] = _hex_to_rgb(custom.get("color", [136, 136, 136]))
    return req


class MyMCTS:
    """Wraps our Flask-server MCTS so CourseEnv can use it like any course agent.

    CourseEnv calls start(request) / move(request) / end(request) with the same JSON a
    Battlesnake server would receive, which is what the MCTS file's /start, /move and /end
    handlers parse, so the request is passed straight through.
    """
    name = "my_mcts"

    def __init__(self, module):
        self.module = module
        self.first_seen = {}
        agent_class = (getattr(module, "BlackoutCombinedMCTSAgent", None)
                       or getattr(module, "BlackoutMonteCarloTreeSearchAgent"))
        try:
            self.agent = agent_class(log_to_csv=False)      # no CSV log files while evaluating
        except TypeError:
            self.agent = agent_class()

    def _state(self, request):
        return self.module.BlackoutGameState(**fix_request(request, self.first_seen))

    def start(self, request):
        self.first_seen = {}
        self.agent.handle_game_start(self._state(request))

    def move(self, request):
        return self.agent.select_move(self._state(request)).move.value    # "up" / "down" / ...

    def end(self, request):
        self.agent.handle_game_end(self._state(request))


def build_opponents(names, mcts_module, base_seed=10_000):
    """A function CourseEnv calls once per game to get 3 fresh opponents."""
    counter = itertools.count(base_seed)

    def make():
        game = next(counter)
        out = []
        for i, n in enumerate(names):
            out.append(MyMCTS(mcts_module) if n == "my_mcts" else make_course_opponent(n, game + i))
        return out
    return make


def model_frames(model_path: str) -> int:
    """Read --frames from the args.json saved next to the model, so the input shape matches."""
    args = Path(model_path).parent / "args.json"
    if args.exists():
        return int(json.loads(args.read_text()).get("frames", 1))
    return 1


def play(model, opponents, radius, frames, games, first_seed, max_turns):
    env = CourseEnv(opponents=opponents, radius=radius, frames=frames, max_turns=max_turns)
    places, turns = [], []
    for g in range(games):
        obs, info = env.reset(seed=first_seed + g)
        done = False
        while not done:
            action, _ = model.predict(obs, action_masks=info["action_mask"], deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        places.append(info["placement"])          # None = game hit the turn limit
        turns.append(info["turn"])
    errors = env.opponent_errors
    env.close()
    return places, turns, errors


def summarise(places, turns):
    """Same scoring as evaluate_ppo.py: a game that hits the turn limit counts as a shared 2nd."""
    timeouts = sum(1 for p in places if not p)
    placed = [p or 2 for p in places]
    n = len(placed)
    pts = [POINTS[p] for p in placed]
    mean = sum(pts) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in pts) / (n - 1)) if n > 1 else 0.0
    return {
        "points": mean,
        "ci95": 1.96 * sd / math.sqrt(n),
        "win_rate": sum(1 for p in placed if p == 1) / n,
        "mean_place": sum(placed) / n,
        "timeouts": timeouts,
        "mean_turns": sum(turns) / n,
        "places": {k: sum(1 for p in placed if p == k) for k in (1, 2, 3, 4)},
    }


def check_mcts(mcts_module, Visibility):
    """Call our MCTS directly on a real simulator request. Any problem shows its full error."""
    for board in ("full", "blackout"):
        env = CourseEnv(opponents=build_opponents(["my_mcts", "random", "random"], mcts_module),
                        radius=Visibility.parse(board).radius)
        _, info = env.reset(seed=1)
        request = info["request"]
        mcts = MyMCTS(mcts_module)
        mcts.start(request)
        t0 = time.perf_counter()
        move = mcts.move(request)
        ms = (time.perf_counter() - t0) * 1000
        mcts.end(request)
        print(f"[{board}] request accepted, MCTS answered {move!r} in {ms:.0f} ms")
        assert move in ("up", "down", "left", "right"), move
    print("OK: our MCTS works inside the simulator.")




def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", help="saved PPO .zip files")
    p.add_argument("--boards", nargs="+", default=["full", "blackout"])
    p.add_argument("--opponents", nargs=3, default=["my_mcts", "dqn_fo", "random"],
                   help="my_mcts = our own MCTS (needs --mcts-file); others are course agents")
    p.add_argument("--mcts-file", default=None, help="path to snake_blackout_combined.py")
    p.add_argument("--check", action="store_true", help="only test that our MCTS works inside the simulator")
    p.add_argument("--games", type=int, default=50)
    p.add_argument("--first-seed", type=int, default=10_000)
    p.add_argument("--max-turns", type=int, default=500)
    p.add_argument("--out", default=str(RESULTS / "heldout_eval.csv"))
    a = p.parse_args(argv)

    from ..core.visibility import Visibility

    mcts_module = None
    if "my_mcts" in a.opponents:
        if not a.mcts_file:
            p.error("--mcts-file is required when the opponents include my_mcts")
        mcts_module = load_mcts_module(a.mcts_file)

    if a.check:
        check_mcts(mcts_module, Visibility)
        return
    if not a.models:
        p.error("give at least one model .zip (or use --check)")
    from sb3_contrib import MaskablePPO

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    fields = ["model", "board", "opponents", "games", "points", "ci95", "win_rate", "mean_place",
              "timeouts", "mean_turns", "opp_errors", "places", "seconds"]
    with out.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for path in a.models:
            model = MaskablePPO.load(path, device="cpu")
            frames = model_frames(path)
            for board in a.boards:
                radius = Visibility.parse(board).radius
                t0 = time.time()
                places, turns, errors = play(model, build_opponents(a.opponents, mcts_module), radius, frames, a.games,
                                             a.first_seed, a.max_turns)
                s = summarise(places, turns)
                secs = round(time.time() - t0)
                print(f"{path} | {board:8s} | points {s['points']:.2f} +/- {s['ci95']:.2f} | "
                      f"win {s['win_rate']:.0%} | mean place {s['mean_place']:.2f} | "
                      f"places {s['places']} | timeouts {s['timeouts']} | "
                      f"opp errors {errors} | {secs}s", flush=True)
                writer.writerow({"model": path, "board": board, "opponents": " ".join(a.opponents),
                                 "games": a.games, "points": round(s["points"], 3),
                                 "ci95": round(s["ci95"], 3), "win_rate": round(s["win_rate"], 3),
                                 "mean_place": round(s["mean_place"], 3), "timeouts": s["timeouts"],
                                 "mean_turns": round(s["mean_turns"], 1), "opp_errors": errors,
                                 "places": json.dumps(s["places"]), "seconds": secs})
                fh.flush()


if __name__ == "__main__":
    main()