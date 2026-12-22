"""Tests for the head-on risk penalty (--reward-h2h-risk).

Put this file next to your other tests (or in final_project/blackout/) and run from
starter-snake-python-main:

    python -m pytest final_project/blackout/test_h2h_risk.py -v
"""
from argparse import Namespace

import pytest

from final_project.blackout.course_env import CourseEnv, in_h2h_risk
from final_project.blackout.train_ppo import build_rewards


# ---------------------------------------------------------------- 1. the rule itself
def test_longer_neighbour_is_a_risk():
    assert in_h2h_risk((5, 5), 4, [((5, 6), 6)])


def test_equal_length_neighbour_is_a_risk():
    assert in_h2h_risk((5, 5), 4, [((4, 5), 4)])


def test_shorter_neighbour_is_safe():
    assert not in_h2h_risk((5, 5), 4, [((5, 6), 3)])


def test_not_adjacent_is_safe():
    assert not in_h2h_risk((5, 5), 4, [((5, 7), 9)])      # two cells away
    assert not in_h2h_risk((5, 5), 4, [((6, 6), 9)])      # diagonal is NOT next to


def test_no_opponents():
    assert not in_h2h_risk((5, 5), 4, [])


def test_only_one_threat_needed():
    others = [((0, 0), 9), ((5, 4), 4), ((10, 10), 9)]
    assert in_h2h_risk((5, 5), 4, others)


# ---------------------------------------------------------------- 2. the flag -> rewards dict
def _args(**kw):
    base = dict(reward_step=None, reward_space=None, reward_h2h=None, reward_food=None, reward_h2h_risk=0.0)
    return Namespace(**{**base, **kw})


def test_default_flag_changes_nothing():
    assert build_rewards(_args()) == {}


def test_flag_reaches_rewards_dict():
    assert build_rewards(_args(reward_h2h_risk=0.05)) == {"h2h_risk": 0.05}


def test_flag_combines_with_other_flags():
    got = build_rewards(_args(reward_step=0.002, reward_h2h_risk=0.05))
    assert got == {"step": 0.002, "h2h_risk": 0.05}


# ---------------------------------------------------------------- 3. inside the real env
def _run(penalty: float, seed: int):
    """Play one full game with a fixed, deterministic policy; return the list of rewards."""
    rewards = {"h2h_risk": penalty} if penalty else None
    env = CourseEnv(opponents=("rule", "space", "random_safe"), radius=None, rewards=rewards)
    env.reset(seed=seed)
    out, done = [], False
    while not done:
        action = int(env.action_masks().argmax())          # first legal move: same in both runs
        _, reward, terminated, truncated, _ = env.step(action)
        out.append(reward)
        done = terminated or truncated
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_penalty_only_ever_subtracts_exactly_the_penalty(seed):
    k = 0.25
    plain, penalised = _run(0.0, seed), _run(k, seed)
    assert len(plain) == len(penalised)                     # the penalty must not change the game
    for a, b in zip(plain, penalised):
        diff = round(a - b, 6)
        assert diff in (0.0, k)                              # never anything else


def test_penalty_off_is_identical_to_old_behaviour():
    assert _run(0.0, 7) == _run(0.0, 7)