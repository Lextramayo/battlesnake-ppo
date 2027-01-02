"""Train the Blackout PPO snake with sb3-contrib's MaskablePPO.

Run from starter-snake-python-main:

    # quick check that everything runs (a few minutes)
    python -m final_project.blackout.train_ppo --name smoke --steps 20000 --envs 4 --eval-every 10000 --eval-games 10

    # a real run (3 seeds for the report)
    python -m final_project.blackout.train_ppo --name ppo_s0 --seed 0 --steps 2000000
    python -m final_project.blackout.train_ppo --name ppo_s1 --seed 1 --steps 2000000

    # with the team's own Hungry in the opponent pool
    set BLACKOUT_TEAM_REPO=C:\\path\\to\\battlesnake-blackout-2026
    python -m final_project.blackout.train_ppo --name ppo_team_s0 --pool hungry random_safe team:hungry_agent:HungryAgent

    # continue from a saved model
    python -m final_project.blackout.train_ppo --name ppo_s0b --init-from final_project/runs_ppo/ppo_s0/best.zip

    # self-play + reward shaping, warm-started from best.zip (all of these flags are optional)
    python -m final_project.blackout.train_ppo --name ppo_sp_s0 --steps 2000000 \
        --init-from final_project/runs_ppo/ppo_s0/best.zip \
        --self-play-models final_project/runs_ppo/ppo_s0/best.zip "final_project/runs_ppo/ppo_s0/step_*_steps.zip" \
        --self-play-every 100000 --self-play-prob 0.5 \
        --reward-step 0.002 --reward-space 0.01 --reward-h2h 0.3

Self-play: each opponent seat is a saved PPO model with probability --self-play-prob,
otherwise a pick from --pool. --self-play-models seeds the pool (globs are expanded here,
so they work in PowerShell too); --self-play-every also saves the learner every N steps to
<run>/selfplay/ and adds it, keeping the --self-play-keep newest snapshots.
Reward shaping (--reward-*) is described in hisss_env.py; leaving the flags out gives the
original reward.

Memory under fog: --frames 3 adds the last 2 turns (my body, opponent heads and bodies,
re-centred on my current head). --init-from a 1-frame model still works: its weights are
copied and the new input channels start at zero, so the warm-started model plays exactly
like the old one on its first step.

Project Guide setting (11x11, 3 different opponents, full board or Blackout) on the course
simulator, the same one evaluate.py uses for MCTS and DQN:

    python -m final_project.blackout.train_ppo --name ppo_fo_s0 --env course --radius full --seed 0 --steps 1000000
    python -m final_project.blackout.train_ppo --name ppo_po_s0 --env course --radius blackout --frames 3 --seed 0 --steps 1000000

With --env course the defaults become --pool rule space random_safe (3 different snakes per
game) and --eval-opponents rule space random_safe, and evaluation during training uses
validation seeds 5000+, so seeds 10000+ stay unseen for the final numbers.

Each run writes final_project/runs_ppo/<name>/: args.json, progress.csv (evaluation every
--eval-every steps: points/game, win rate, mean place), checkpoints, last.zip and best.zip
(highest points/game). TensorBoard logs go to the same folder if tensorboard is installed.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs_ppo"


def make_env(rank: int, seed: int, pool, max_turns: int, rewards=None, models=None,
             self_play_prob: float = 0.0, self_play_keep: int = 5, frames: int = 1,
             env_kind: str = "hisss", radius=5, board: int = 11, train_safety: int = 0):
    """Top-level factory so SubprocVecEnv can pickle it (needed on Windows)."""
    def _init():
        from .opponents import OpponentPool
        course = env_kind == "course"
        opponents = OpponentPool(pool, seed=seed * 1000 + rank, models=models,
                                 self_play_prob=self_play_prob, keep=self_play_keep,
                                 distinct=course, course=course)
        if course:
            from .course_env import CourseEnv
            env = CourseEnv(opponents=opponents, radius=radius, board=board, max_turns=max_turns,
                            rewards=rewards, frames=frames, train_safety=train_safety)
        else:
            from .hisss_env import BlackoutEnv
            env = BlackoutEnv(opponents=opponents, max_turns=max_turns, rewards=rewards, frames=frames)
        env.reset(seed=seed * 1000 + rank)
        return env
    return _init


def copy_weights_padded(src_policy, dst_policy, allow_skip: bool = False) -> list:
    """Copy a policy's weights into one with more input channels (more --frames): equal shapes are
    copied, and the first conv gets the old weights for the old channels and zeros for the new ones.
    ``allow_skip``: layers whose shape depends on the board size (the linear layer after the convs)
    keep their fresh initialisation; returns their names."""
    import torch
    skipped = []
    src, dst = src_policy.state_dict(), dst_policy.state_dict()
    for k, w in dst.items():
        v = src.get(k)
        if v is None:
            raise ValueError(f"--init-from: {k} missing in the saved model")
        if v.shape == w.shape:
            dst[k] = v.clone()
        elif v.dim() == 4 and v.shape[0] == w.shape[0] and v.shape[2:] == w.shape[2:] and v.shape[1] < w.shape[1]:
            pad = torch.zeros_like(w)
            pad[:, :v.shape[1]] = v
            dst[k] = pad
        elif allow_skip:
            skipped.append(k)
        else:
            raise ValueError(f"--init-from: cannot map {k} {tuple(v.shape)} -> {tuple(w.shape)}")
    dst_policy.load_state_dict(dst)
    return skipped

def build_rewards(a) -> dict:
    pairs = (("step", a.reward_step), ("space", a.reward_space), ("h2h", a.reward_h2h), ("food", a.reward_food), ("h2h_risk", a.reward_h2h_risk))
    return {k: v for k, v in pairs if v is not None and not (k == "h2h_risk" and v == 0.0)}

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="ppo_s0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--envs", type=int, default=8, help="parallel games (one process each)")
    p.add_argument("--env", choices=["hisss", "course"], default="hisss",
                   help="hisss = 15x15 competition Blackout; course = Project Guide 11x11 on final_project/core")
    p.add_argument("--radius", default="blackout",
                   help="--env course only: full (Battlesnakes) or blackout (radius 5), or a number")
    p.add_argument("--board", type=int, default=11, help="--env course only: board size")
    p.add_argument("--pool", nargs="+", default=None,
                   help="opponent names; each game draws 3 of them "
                        "(default: hungry hungry random_safe, or rule space random_safe with --env course)")
    p.add_argument("--eval-opponents", nargs=3, default=None)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--eval-games", type=int, default=40)
    p.add_argument("--init-from", default=None, help="a saved .zip to continue training from")
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--n-steps", type=int, default=256, help="steps per env per update")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--max-turns", type=int, default=500)
    p.add_argument("--threads", type=int, default=2, help="torch threads in the learner process")
    p.add_argument("--dummy", action="store_true", help="run envs in one process (debugging)")
    p.add_argument("--frames", type=int, default=1,
                   help="turns of history in the input (1 = original encoder; try 3 for memory under fog)")
    p.add_argument("--train-safety", type=int, choices=[0, 1, 2], default=0,
                   help="--env course only: apply this level of the play-time safety filter to the action mask "
                        "during training (default 0 = off). The checks in progress.csv stay unfiltered")
    sp = p.add_argument_group("self-play (off unless you pass models or --self-play-every)")
    sp.add_argument("--self-play-models", nargs="+", default=[],
                    help="saved PPO .zip files (globs allowed) to put in the opponent pool")
    sp.add_argument("--self-play-every", type=int, default=0,
                    help="every N steps, snapshot the learner into the opponent pool (0 = never)")
    sp.add_argument("--self-play-prob", type=float, default=0.5,
                    help="chance that each opponent seat is a PPO model (when there are any)")
    sp.add_argument("--self-play-keep", type=int, default=5, help="how many recent snapshots to keep in the pool")
    sp.add_argument("--self-play-greedy", action="store_true",
                    help="PPO opponents play their most likely move (default: sample, for variety)")
    rw = p.add_argument_group("reward shaping (defaults = original reward)")
    rw.add_argument("--reward-step", type=float, default=None, help="per turn survived (try 0.002)")
    rw.add_argument("--reward-space", type=float, default=None,
                    help="per turn x flood-fill space advantage in [-1, 1] (try 0.01)")
    rw.add_argument("--reward-h2h", type=float, default=None, help="per head-to-head collision won (try 0.3)")
    rw.add_argument("--reward-food", type=float, default=None, help="per apple (default 0.02)")
    rw.add_argument("--reward-h2h-risk", type=float, default=0.0,
                    help="penalty for being in a head-to-head risk position (default 0.0 = off)")
    a = p.parse_args(argv)

    import glob
    course = a.env == "course"
    default_opps = ["rule", "space", "random_safe"] if course else ["hungry", "hungry", "random_safe"]
    a.pool = a.pool or default_opps
    a.eval_opponents = a.eval_opponents or default_opps
    radius = None
    if course:
        from ..core.visibility import Visibility
        radius = Visibility.parse(a.radius).radius
    eval_seed = 5_000 if course else 10_000
    env_kw = dict(env_kind=a.env, radius=radius, board=a.board) if course else {}
    if a.reward_h2h_risk < 0:
        p.error("--reward-h2h-risk must be >= 0 (it is subtracted from the reward)")
    if a.reward_h2h_risk > 0 and not course:
        p.error("--reward-h2h-risk is only supported with --env course")
    if a.train_safety and not course:
        p.error("--train-safety is only supported with --env course")
    rewards = build_rewards(a)
    
    kind = "ppo" if a.self_play_greedy else "ppo_sample"
    model_files = []
    for pattern in a.self_play_models:
        hits = sorted(glob.glob(pattern)) or ([pattern] if Path(pattern).exists() else [])
        if not hits:
            p.error(f"--self-play-models: nothing matches {pattern}")
        model_files += [str(Path(h).resolve()) for h in hits]
    sp_models = [f"{kind}:{f}" for f in dict.fromkeys(model_files)]

    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

    from .encode import CHANNELS, HISTORY_CHANNELS, encoding_version
    from .evaluate_ppo import evaluate
    from .network import POLICY_KWARGS

    torch.set_num_threads(a.threads)
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    from .hisss_env import DEFAULT_REWARDS
    channels = CHANNELS + [f"{c}_t-{t}" for t in range(1, a.frames) for c in HISTORY_CHANNELS]
    config = {**vars(a), "encoding_version": encoding_version(a.frames), "channels": channels, "board": 15,
              "rewards": {**DEFAULT_REWARDS, **rewards}, "self_play_pool": sp_models}
    (out / "args.json").write_text(json.dumps(config, indent=2))

    fns = [make_env(i, a.seed, a.pool, a.max_turns, rewards, sp_models, a.self_play_prob, a.self_play_keep,
                    a.frames, a.env, radius, a.board, a.train_safety) for i in range(a.envs)]
    venv = VecMonitor(DummyVecEnv(fns) if a.dummy or a.envs == 1 else SubprocVecEnv(fns))

    try:
        import tensorboard  # noqa: F401
        tb = str(out)
    except ImportError:
        tb = None

    def new_model():
        return MaskablePPO("MlpPolicy", venv, seed=a.seed, device="cpu", learning_rate=a.lr,
                           n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochs, gamma=a.gamma,
                           gae_lambda=a.gae_lambda, clip_range=a.clip, ent_coef=a.ent_coef,
                           policy_kwargs=POLICY_KWARGS, tensorboard_log=tb, verbose=0)

    expanded = False
    if a.init_from:
        old = MaskablePPO.load(a.init_from, device="cpu")
        if old.observation_space.shape == venv.observation_space.shape:
            model = MaskablePPO.load(a.init_from, env=venv, device="cpu", tensorboard_log=tb)
        else:
            # Different number of frames: copy every weight, padding the first conv with zeros
            # for the new history channels, so the model starts out playing like the old one.
            model = new_model()
            skipped = copy_weights_padded(old.policy, model.policy,
                                          allow_skip=old.observation_space.shape[1:] != venv.observation_space.shape[1:])
            if skipped:
                print(f"Warm start: board size differs, so these layers start fresh: {sorted(set(k.split('.')[-2] if k.count('.') > 1 else k for k in skipped))}", flush=True)
            # a new input shape = a new model: its step count (and learning curve) starts at 0
            expanded = True
            print(f"Warm start: {a.init_from} input {old.observation_space.shape[0]} -> "
                  f"{venv.observation_space.shape[0]} channels, {tuple(old.observation_space.shape[1:])} -> "
                  f"{tuple(venv.observation_space.shape[1:])} (new channels start at zero)", flush=True)
        del old
    else:
        model = new_model()

    class EvalAndLog(BaseCallback):
        """Every eval_every steps: play eval games, log a row, keep best.zip by points/game."""

        def __init__(self):
            super().__init__()
            self.next_eval = a.eval_every
            self.best = -1.0
            self.t0 = time.time()
            self.file = (out / "progress.csv").open("w", newline="")
            self.writer = csv.writer(self.file)
            self.writer.writerow(["step", "points", "win_rate", "mean_place", "places", "mean_turns",
                                  "ms_per_move", "train_ep_return", "train_ep_len", "seconds"])

        def _on_training_start(self):
            self.next_eval = self.num_timesteps + a.eval_every     # also right after --init-from

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self.next_eval += a.eval_every
                self.evaluate_now()
            return True

        def evaluate_now(self):
            r = evaluate(self.model, a.eval_games, a.eval_opponents, seed=eval_seed, **env_kw)
            buf = self.model.ep_info_buffer
            ret = sum(e["r"] for e in buf) / len(buf) if buf else float("nan")
            length = sum(e["l"] for e in buf) / len(buf) if buf else float("nan")
            secs = int(time.time() - self.t0)
            self.writer.writerow([self.num_timesteps, round(r["points"], 3), round(r["win_rate"], 3),
                                  round(r["mean_place"], 3), json.dumps(r["places"]), round(r["mean_turns"], 1),
                                  round(r["ms_per_move"], 2), round(ret, 3), round(length, 1), secs])
            self.file.flush()
            for k in ("points", "win_rate", "mean_place"):
                self.logger.record(f"eval/{k}", r[k])
            flag = ""
            if r["points"] > self.best:
                self.best = r["points"]
                self.model.save(out / "best.zip")
                flag = "  (new best)"
            print(f"[{self.num_timesteps:>9,} steps, {secs // 60} min] points/game {r['points']:.2f}  "
                  f"win {r['win_rate']:.0%}  mean place {r['mean_place']:.2f}  places {r['places']}  "
                  f"train return {ret:.2f}{flag}", flush=True)

        def _on_training_end(self):
            self.evaluate_now()
            self.file.close()

    class SelfPlaySnapshot(BaseCallback):
        """Every --self-play-every steps: save the learner and add it to every env's pool."""

        def _on_training_start(self):
            self.next_snap = self.num_timesteps + a.self_play_every

        def _on_step(self) -> bool:
            if a.self_play_every and self.num_timesteps >= self.next_snap:
                self.next_snap += a.self_play_every
                path = (out / "selfplay" / f"snap_{self.num_timesteps}.zip").resolve()
                path.parent.mkdir(exist_ok=True)
                self.model.save(path)
                self.training_env.env_method("add_opponent_model", f"{kind}:{path}")
                print(f"[{self.num_timesteps:>9,} steps] self-play snapshot added: {path.name}", flush=True)
            return True

    checkpoints = CheckpointCallback(save_freq=max(1, 250_000 // a.envs), save_path=str(out), name_prefix="step")
    where = f"course {a.board}x{a.board}, radius {a.radius}" if course else "hisss 15x15 Blackout"
    print(f"Training {a.name} on {where}: {a.steps:,} steps, {a.envs} envs, pool {a.pool} -> {out}", flush=True)
    if sp_models or a.self_play_every:
        print(f"  self-play: {len(sp_models)} saved models, snapshot every {a.self_play_every or '-'} steps, "
              f"seat prob {a.self_play_prob}", flush=True)
    if a.train_safety:
        print(f"  safety filter during training: level {a.train_safety}", flush=True)
    if rewards:
        print(f"  reward shaping: {rewards}", flush=True)
    try:
        model.learn(total_timesteps=a.steps, callback=CallbackList([EvalAndLog(), checkpoints, SelfPlaySnapshot()]),
                    reset_num_timesteps=not a.init_from, progress_bar=False)
    finally:
        model.save(out / "last.zip")
        venv.close()
    print(f"Saved {out / 'last.zip'} and {out / 'best.zip'}")


if __name__ == "__main__":
    main()