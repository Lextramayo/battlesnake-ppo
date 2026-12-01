"""Learning curves for the report from each run's ``progress.csv``.

Each group is a set of runs (one per seed). The plot shows the mean over the seeds as a
line and the lowest-to-highest seed as a shaded band, for one metric against training steps.

Run from starter-snake-python-main:

    # default: version 1 full, version 2 full, version 2 Blackout; points per game
    python -m final_project.blackout.plot_curves

    # another metric or your own groups ("Label=glob" pattern under runs_ppo/)
    python -m final_project.blackout.plot_curves --metric win_rate
    python -m final_project.blackout.plot_curves --groups "2 frames=ppoB_f1_s*" "3 frames=ppo2_po_s*" --name frames

Writes PNG (for Word / slides) and PDF (for LaTeX) to final_project/results/figures/.

Notes for the caption: each point is a 40-game check on validation seeds 5000+ against
rule, space and random_safe, so single points are noisy (about +-0.15 points per game).
The extra check that train_ppo.py makes after the last update (e.g. at 1,001,472 steps)
is left out, so all seeds share the same x positions. Report final numbers from
evaluate.py (100 games, seeds 10000+), not from these curves.
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs_ppo"
OUT = ROOT / "results" / "figures"

DEFAULT_GROUPS = [
    "Version 1, full board (ppo_fo)=ppo_fo_s*",
    "Version 2, full board (ppo2_fo)=ppo2_fo_s*",
    "Version 2, Blackout (ppo2_po)=ppo2_po_s*",
]
METRICS = {
    "points": "Points per game (2 win, 1 second)",
    "win_rate": "Win rate",
    "mean_place": "Mean placement (1 = best)",
    "mean_turns": "Turns survived",
    "train_ep_return": "Training episode return",
}
# Categorical slots 1-4 (blue, orange, aqua, yellow); line style and marker also differ,
# so groups stay distinguishable in grayscale print and for colour-blind readers.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]


def load_run(path: Path, metric: str):
    with open(path) as fh:
        rows = [r for r in csv.DictReader(fh) if int(r["step"]) % 100_000 == 0]
    return {int(r["step"]): float(r[metric]) for r in rows}


def load_group(pattern: str, metric: str):
    runs = sorted(glob.glob(str(RUNS / pattern / "progress.csv")))
    curves = [load_run(Path(p), metric) for p in runs]
    if not curves:
        raise SystemExit(f"No runs match runs_ppo/{pattern}/progress.csv")
    steps = sorted(set.intersection(*(set(c) for c in curves)))
    table = [[c[s] for c in curves] for s in steps]
    return steps, table, [Path(p).parent.name for p in runs]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS, help='"Label=glob" under runs_ppo/')
    p.add_argument("--metric", default="points", choices=sorted(METRICS))
    p.add_argument("--name", default="learning_curves", help="file name without extension")
    p.add_argument("--title", default=None)
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(a.groups) > len(COLORS):
        raise SystemExit(f"At most {len(COLORS)} groups per figure; make a second figure for the rest.")

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for i, spec in enumerate(a.groups):
        label, _, pattern = spec.partition("=")
        steps, table, names = load_group(pattern, a.metric)
        x = [s / 1e6 for s in steps]
        mean = [sum(v) / len(v) for v in table]
        lo, hi = [min(v) for v in table], [max(v) for v in table]
        ax.fill_between(x, lo, hi, color=COLORS[i], alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=COLORS[i], linestyle=STYLES[i], marker=MARKERS[i], markersize=4,
                linewidth=2, label=f"{label}, {len(names)} seeds")
        print(f"{label}: {', '.join(names)} | final mean {mean[-1]:.2f} (range {lo[-1]:.2f}-{hi[-1]:.2f})")

    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel(METRICS[a.metric])
    if a.metric == "mean_place":
        ax.invert_yaxis()   # better placement plotted higher
    if a.title:
        ax.set_title(a.title)
    ax.grid(True, color="#e0e0e0", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.text(0.01, 0.01, "Line: mean over seeds. Band: lowest to highest seed. 40 games per check.",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = OUT / f"{a.name}_{a.metric}.{ext}"
        fig.savefig(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
