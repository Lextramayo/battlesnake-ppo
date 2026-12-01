"""Multiplayer evaluation on the full and/or the hidden board.

Examples (run from the starter-snake-python-main folder):

    python -m final_project.evaluate --agents mcts rule space random_safe --games 20
    python -m final_project.evaluate --agents mcts rule rule rule --radius full 3 --games 50
    python -m final_project.evaluate --agents "mcts:budget_ms=100" space --games 1 --show --show-seat 0 --radius blackout

Reports, per agent (seats with the same agent are pooled): win rate, draws,
mean placement (1 = best), turns survived, final length, how it died, and
time per move. Lectures 5-8 ask for exactly this: win rate and placement over
many games against several opponents, on both board types, with the
hidden-board result compared to the full-board one. Seeds start at 10000 so
evaluation boards are not the ones you train or tune on.
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import Counter, defaultdict
from pathlib import Path

from .agents.base import available, make_agent
from .core.engine import Ruleset
from .core.visibility import Visibility
from .sim.match import play_game

RESULTS = Path(__file__).resolve().parent / "results"


def run(agent_specs, games, radii, seed, board, max_turns, timeout_ms, enforce_timeout, show, show_seat, csv_path):
    agents = [make_agent(spec) for spec in agent_specs]
    rows, summaries = [], {}
    for vis in radii:
        results = []
        t0 = time.time()
        for g in range(games):
            rules = Ruleset(name="solo" if len(agents) == 1 else "standard", width=board, height=board,
                            max_turns=max_turns)
            r = play_game(agents, seed=seed + g, rules=rules, visibility=vis, timeout_ms=timeout_ms,
                          enforce_timeout=enforce_timeout, show=show, show_seat=show_seat)
            results.append(r)
            for s in r.seats:
                rows.append({"visibility": vis.label, "seed": r.seed, "game_turns": r.turns, "seat": s.seat,
                             "agent": s.agent, "won": int(s.won), "draw": int(r.winner is None),
                             "placement": s.placement, "turns_survived": s.turns_survived,
                             "final_length": s.final_length, "death_cause": s.death_cause or "",
                             "killed_by": s.killed_by or "", "mean_ms": round(s.mean_ms, 2),
                             "max_ms": round(s.max_ms, 2), "timeouts": s.timeouts, "errors": s.errors})
            print(f"[{vis.label}] game {g + 1}/{games} seed {r.seed}: {r.turns} turns, "
                  f"winner {r.winner or 'draw'}", flush=True)
        summaries[vis.label] = summarize(results)
        print_summary(vis.label, summaries[vis.label], games, time.time() - t0)
    if len(radii) > 1:
        print_comparison(summaries)
    if csv_path is not False:
        path = Path(csv_path) if csv_path else RESULTS / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} rows to {path}")
    return summaries


def summarize(results):
    by = defaultdict(lambda: {"n": 0, "wins": 0, "draws": 0, "place": 0.0, "turns": 0, "length": 0,
                              "moves": 0, "ms": 0.0, "max_ms": 0.0, "timeouts": 0, "errors": 0,
                              "causes": Counter()})
    for r in results:
        for s in r.seats:
            d = by[s.agent]
            d["n"] += 1
            d["wins"] += s.won
            d["draws"] += r.winner is None
            d["place"] += s.placement
            d["turns"] += s.turns_survived
            d["length"] += s.final_length
            d["moves"] += s.moves
            d["ms"] += s.total_ms
            d["max_ms"] = max(d["max_ms"], s.max_ms)
            d["timeouts"] += s.timeouts
            d["errors"] += s.errors
            d["causes"][s.death_cause or "survived"] += 1
    return dict(by)


def print_summary(label, summary, games, seconds):
    print(f"\n=== Board: {label} | {games} games | {seconds:.1f}s ===")
    header = f"{'agent':<28}{'seats':>6}{'win%':>7}{'draw%':>7}{'place':>7}{'turns':>7}{'len':>6}{'ms/mv':>8}{'max':>7}{'t/o':>5}{'err':>5}  deaths"
    print(header)
    print("-" * len(header))
    for agent, d in sorted(summary.items(), key=lambda kv: kv[1]["place"] / kv[1]["n"]):
        n = d["n"]
        causes = ", ".join(f"{c} {k}" for c, k in d["causes"].most_common(3))
        print(f"{agent[:27]:<28}{n:>6}{100 * d['wins'] / n:>7.1f}{100 * d['draws'] / n:>7.1f}"
              f"{d['place'] / n:>7.2f}{d['turns'] / n:>7.1f}{d['length'] / n:>6.1f}"
              f"{d['ms'] / max(d['moves'], 1):>8.1f}{d['max_ms']:>7.0f}{d['timeouts']:>5}{d['errors']:>5}  {causes}")
    print()


def print_comparison(summaries):
    labels = list(summaries)
    agents = sorted({a for s in summaries.values() for a in s})
    print("=== Win rate / mean placement per board setting ===")
    print(f"{'agent':<28}" + "".join(f"{l:>16}" for l in labels))
    for a in agents:
        cells = []
        for l in labels:
            d = summaries[l].get(a)
            cells.append(f"{100 * d['wins'] / d['n']:>8.1f}% /{d['place'] / d['n']:>5.2f}" if d else f"{'-':>16}")
        print(f"{a[:27]:<28}" + "".join(cells))
    print()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents", nargs="+", default=["mcts", "rule", "space", "random_safe"],
                   help="1-8 agent specs, one per snake, e.g. mcts rule 'mcts:budget_ms=100'")
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--radius", nargs="+", default=["full"],
                   help="board settings to run: full, a Manhattan radius like 3, or 3sq for a square window")
    p.add_argument("--seed", type=int, default=10000, help="first game seed (held-out boards start at 10000)")
    p.add_argument("--board", type=int, default=11)
    p.add_argument("--max-turns", type=int, default=500)
    p.add_argument("--timeout-ms", type=float, default=500)
    p.add_argument("--enforce-timeout", action="store_true", help="slow moves repeat the last move, like the real engine")
    p.add_argument("--show", action="store_true", help="print the board every turn")
    p.add_argument("--show-seat", type=int, default=None, help="with --show: draw what this seat sees")
    p.add_argument("--csv", default=None, help="CSV path (default final_project/results/eval_<time>.csv)")
    p.add_argument("--no-csv", action="store_true")
    p.add_argument("--list", action="store_true", help="list available agents and exit")
    a = p.parse_args(argv)
    if a.list:
        for name, desc in available().items():
            print(f"{name:<14}{desc}")
        return
    if not 1 <= len(a.agents) <= 8:
        p.error("Use between 1 and 8 agents.")
    radii = [Visibility.parse(r) for r in a.radius]
    run(a.agents, a.games, radii, a.seed, a.board, a.max_turns, a.timeout_ms, a.enforce_timeout,
        a.show, a.show_seat, False if a.no_csv else a.csv)


if __name__ == "__main__":
    main()
