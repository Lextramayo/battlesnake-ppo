"""The PPO snake (final_project/blackout) behind the course's Agent interface.

    python -m final_project.evaluate --agents "ppo:model=final_project/runs_ppo/ppo_po_s0/best.zip" rule space random_safe --radius blackout
    python -m final_project.serve --agent "ppo:model=final_project/runs_ppo/ppo_fo_s0/best.zip" --port 8000

The model decides its own input (board size, number of frames). It sees exactly what
``core/visibility.py`` gives it, so it is evaluated under the same rules, opponents and
seeds as ``mcts`` and ``dqn_fo`` / ``dqn_po``. Needs torch and sb3-contrib.
"""
from __future__ import annotations

from .base import PROJECT_ROOT, Agent, register


class PPOCourseAgent(Agent):
    color = "#2a9d8f"

    def __init__(self, model: str, deterministic: bool = True, safety: int = 0):
        from pathlib import Path
        from ..blackout.ppo_agent import PPOAgent
        path = Path(model)
        if not path.is_absolute() and not path.exists():
            path = PROJECT_ROOT / model
        self.inner = PPOAgent(str(path), deterministic=deterministic, safety=safety)

    def start(self, request):
        self.inner.start(request)

    def move(self, request):
        return self.inner.move(request)

    def end(self, request):
        self.inner.end(request)


@register("ppo", "PPO snake (MaskablePPO CNN); options model=<path to .zip>, safety=1 (avoid dead ends and longer heads), safety=2 (also keep a safe next move)")
def _ppo(model: str = "final_project/runs_ppo/ppo2_po_s0/selfplay/snap_900000.zip", deterministic: bool = True, safety: int = 0):
    return PPOCourseAgent(model, deterministic, safety)
