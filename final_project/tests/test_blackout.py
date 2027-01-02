"""Checks for final_project/blackout. Run from starter-snake-python-main:

    python -m unittest final_project.tests.test_blackout -v

The env tests are skipped when hisss or gymnasium is not installed.
"""
import importlib.util
import unittest

import numpy as np

from final_project.blackout.common import MOVES, FogMemory, View, flood_fill, safe_moves
from final_project.blackout.encode import CHANNELS, encode, input_shape, num_channels, observe

HAVE_SIM = all(importlib.util.find_spec(m) for m in ("hisss", "gymnasium"))
HAVE_PPO = HAVE_SIM and all(importlib.util.find_spec(m) for m in ("torch", "sb3_contrib"))


def request(you_body, opp_body=None, food=(), turn=5, health=90, length=None, radius=5):
    pts = lambda b: [None if p is None else {"x": p[0], "y": p[1]} for p in b]
    you = {"id": "me", "health": health, "body": pts(you_body), "head": pts(you_body[:1])[0],
           "length": length or len(you_body)}
    snakes = [you]
    if opp_body is not None:
        head = None if opp_body[0] is None else {"x": opp_body[0][0], "y": opp_body[0][1]}
        snakes.append({"id": "opp", "health": 0, "body": pts(opp_body), "head": head,
                       "length": len(opp_body)})
    return {"turn": turn, "game": {"ruleset": {"settings": {"viewRadius": radius}}},
            "board": {"width": 15, "height": 15, "food": [{"x": x, "y": y} for x, y in food],
                      "snakes": snakes}, "you": you}


class TestCommon(unittest.TestCase):
    def test_hidden_runs_split(self):
        v = View(request([(7, 7), (7, 6), (7, 5)], [None, (9, 9), (9, 10), None, (10, 12)]))
        opp = v.opponents[0]
        self.assertIsNone(opp.head)
        self.assertEqual(opp.runs, [[(9, 9), (9, 10)], [(10, 12)]])

    def test_minus_one_same_as_null(self):
        a = request([(7, 7), (7, 6), (7, 5)], [None, (9, 9)])
        b = request([(7, 7), (7, 6), (7, 5)], [(-1, -1), (9, 9)])
        b["board"]["snakes"][1]["head"] = {"x": -1, "y": -1}
        self.assertTrue(np.array_equal(encode(a), encode(b)))

    def test_safe_moves_wall_and_body(self):
        # Head in the corner (0,0), body going up: only "right" is safe.
        v = View(request([(0, 0), (0, 1), (0, 2)]))
        self.assertEqual(safe_moves(v), [False, True, False, False])

    def test_tail_is_free_unless_stacked(self):
        # A 2x2 loop: moving into the tail is fine, unless we just ate.
        body = [(5, 5), (6, 5), (6, 6), (5, 6)]
        up = MOVES.index("up")
        self.assertTrue(safe_moves(View(request(body, health=90)))[up])
        self.assertFalse(safe_moves(View(request(body, health=100)))[up])

    def test_memory_keeps_hidden_food(self):
        mem = FogMemory()
        mem.update(View(request([(1, 1)], food=[(14, 14)], turn=1)))   # spawn turn: seen anywhere
        mem.update(View(request([(1, 2)], food=[], turn=2)))           # now hidden, keep it
        self.assertIn((14, 14), mem.food)
        mem.update(View(request([(12, 12)], food=[], turn=3)))         # visible and empty: forget
        self.assertNotIn((14, 14), mem.food)

    def test_flood_fill(self):
        self.assertEqual(flood_fill((0, 0), {(1, 0), (0, 1)}, 15, 15), 1)
        self.assertEqual(flood_fill((5, 5), set(), 15, 15), 225)


class TestEncode(unittest.TestCase):
    def test_shape_and_centre(self):
        x, mask = observe(request([(3, 4), (3, 3), (3, 2)]), FogMemory())
        self.assertEqual(x.shape, input_shape(15, 15))
        self.assertEqual(x.shape, (len(CHANNELS), 29, 29))
        self.assertEqual(x[CHANNELS.index("my_head"), 14, 14], 1.0)
        self.assertEqual(mask.dtype, bool)


@unittest.skipUnless(HAVE_SIM, "hisss / gymnasium not installed")
class TestEnv(unittest.TestCase):
    def test_episode_runs_and_checks(self):
        from gymnasium.utils.env_checker import check_env
        from final_project.blackout.hisss_env import BlackoutEnv
        env = BlackoutEnv()
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.shape, env.observation_space.shape)
        for _ in range(600):
            a = int(np.flatnonzero(env.action_masks())[0])
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        self.assertTrue(term or trunc)
        self.assertIn(info["placement"], (1, 2, 3, 4, None))
        env.close()


@unittest.skipUnless(HAVE_PPO, "torch / sb3-contrib not installed")
class TestPPO(unittest.TestCase):
    def test_untrained_model_plays_through_live_agent(self):
        import tempfile, os
        from sb3_contrib import MaskablePPO
        from final_project.blackout.hisss_env import BlackoutEnv
        from final_project.blackout.network import POLICY_KWARGS
        from final_project.blackout.ppo_agent import PPOAgent
        env = BlackoutEnv()
        model = MaskablePPO("MlpPolicy", env, n_steps=64, batch_size=32, policy_kwargs=POLICY_KWARGS, device="cpu")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.zip")
            model.save(path)
            agent = PPOAgent(path)
            env.reset(seed=1)
            req = env._request(0)
            agent.start(req)
            self.assertIn(agent.move(req), MOVES)
            self.assertLess(agent.last_ms, 400)
        env.close()


@unittest.skipUnless(HAVE_SIM, "hisss / gymnasium not installed")
class TestFrames(unittest.TestCase):
    def test_frames_one_is_original_and_history_follows_head(self):
        from final_project.blackout.encode import FrameHistory, frames_from_channels, num_channels
        self.assertEqual(frames_from_channels(num_channels(3)), 3)
        r1 = request([(5, 5), (5, 4), (5, 3)], [(9, 9), (9, 8)], turn=1)
        r2 = request([(5, 6), (5, 5), (5, 4)], [(9, 10), (9, 9)], turn=2)
        mem1 = FogMemory()
        observe(r1, mem1)
        plain, _ = observe(r2, mem1)
        h, mem = FrameHistory(3), FogMemory()
        observe(r1, mem, h)
        x, _ = observe(r2, mem, h)
        self.assertEqual(x.shape[0], num_channels(3))
        self.assertTrue(np.array_equal(x[:len(CHANNELS)], plain))
        k = len(CHANNELS)
        # t-1 opponent head (9, 9) seen from the current head (5, 6): offset (+4, +3) from centre 14
        self.assertEqual(x[k + 1, 14 + 3, 14 + 4], 1.0)
        self.assertEqual(x[k + 3:].sum(), 0.0)     # t-2 is before the game: empty


@unittest.skipUnless(HAVE_PPO, "torch / sb3-contrib not installed")
class TestFramesPPO(unittest.TestCase):
    def test_padded_warm_start_plays_like_the_old_model(self):
        from sb3_contrib import MaskablePPO
        from final_project.blackout.hisss_env import BlackoutEnv
        from final_project.blackout.network import POLICY_KWARGS
        from final_project.blackout.train_ppo import copy_weights_padded
        e1, e3 = BlackoutEnv(frames=1), BlackoutEnv(frames=3)
        m1 = MaskablePPO("MlpPolicy", e1, n_steps=64, batch_size=32, policy_kwargs=POLICY_KWARGS, device="cpu")
        m3 = MaskablePPO("MlpPolicy", e3, n_steps=64, batch_size=32, policy_kwargs=POLICY_KWARGS, device="cpu")
        copy_weights_padded(m1.policy, m3.policy)
        obs3, _ = e3.reset(seed=2)
        for _ in range(5):
            obs3, *_ = e3.step(int(np.flatnonzero(e3.action_masks())[0]))
        import torch
        with torch.no_grad():
            p1 = m1.policy.get_distribution(m1.policy.obs_to_tensor(obs3[:len(CHANNELS)])[0]).distribution.probs
            p3 = m3.policy.get_distribution(m3.policy.obs_to_tensor(obs3)[0]).distribution.probs
        self.assertTrue(torch.allclose(p1, p3, atol=1e-6))
        e1.close(); e3.close()


@unittest.skipUnless(importlib.util.find_spec("gymnasium"), "gymnasium not installed")
class TestCourseEnv(unittest.TestCase):
    def test_course_fog_format_parses(self):
        r = request([(5, 5), (5, 4), (5, 3)], [(9, 9), (9, 8)])
        opp = r["board"]["snakes"][1]
        opp["head_visible"] = False
        del r["game"]["ruleset"]["settings"]["viewRadius"]
        r["board"]["visibility"] = {"radius": 5, "cells": []}
        v = View(r)
        self.assertIsNone(v.opponents[0].head)
        self.assertEqual(v.radius, 5)

    def test_full_and_blackout_episodes(self):
        from final_project.blackout.course_env import CourseEnv
        for radius in (None, 5):
            env = CourseEnv(radius=radius, frames=3, rewards={"step": 0.002, "space": 0.01, "h2h": 0.3})
            obs, _ = env.reset(seed=0)
            self.assertEqual(obs.shape, (num_channels(3), 21, 21))
            for _ in range(600):
                obs, r, term, trunc, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
                if term or trunc:
                    break
            self.assertTrue(term or trunc)
            self.assertEqual(env.opponent_errors, 0)
            self.assertEqual(len({type(o).__name__ for o in env.opponents}), 3)


if __name__ == "__main__":
    unittest.main()


class TestSafetyMask(unittest.TestCase):
    """``safety=1``: the play-time filter drops dead ends and cells next to a longer head."""

    @staticmethod
    def _request():
        def pts(cells):
            return [{"x": x, "y": y} for x, y in cells]
        me = {"id": "me", "health": 90, "length": 3, "head": {"x": 5, "y": 5},
              "body": pts([(5, 5), (5, 4), (5, 3)])}
        # A longer opponent wraps around (4, 5): moving left enters a one-cell pocket next to its head.
        opp = {"id": "opp", "health": 90, "length": 5, "head": {"x": 4, "y": 6},
               "body": pts([(4, 6), (3, 6), (3, 5), (3, 4), (4, 4)])}
        return {"game": {"id": "g"}, "turn": 10, "you": me,
                "board": {"width": 11, "height": 11, "food": [], "hazards": [], "snakes": [me, opp]}}

    def test_filters_dead_end_and_head_danger(self):
        from final_project.blackout.ppo_agent import safety_mask
        view = View(self._request())
        base = np.array(safe_moves(view))
        self.assertEqual(list(base), [True, True, False, True])          # up, right, down, left
        out = safety_mask(view, None, base)
        self.assertEqual([MOVES[i] for i in np.flatnonzero(out)], [MOVES[1]])   # only right is roomy and calm

    def test_never_empty_and_subset(self):
        from final_project.blackout.ppo_agent import safety_mask
        view = View(self._request())
        for bits in range(1, 16):
            base = np.array([(bits >> i) & 1 == 1 for i in range(4)])
            out = safety_mask(view, None, base)
            self.assertTrue(out.any())
            self.assertFalse((out & ~base).any())


class TestSafetyLookahead(unittest.TestCase):
    """``safety=2``: like ``safety=1``, and also drops moves that leave no safe next move."""

    @staticmethod
    def _corner_request():
        # I am on the left wall heading up. A longer snake's head is at (1, 8). Going up to (0, 6)
        # is not next to its head (so safety=1 allows it), but both next cells, (0, 7) and (1, 6),
        # are within its 2-move reach. Going right to (1, 5) leaves (2, 5) free and out of reach.
        return request([(0, 5), (0, 4), (0, 3)], opp_body=[(1, 8), (2, 8), (3, 8), (4, 8), (5, 8)])

    def test_level1_unchanged_level2_drops_trap(self):
        from final_project.blackout.ppo_agent import safety_mask
        view = View(self._corner_request())
        base = np.array(safe_moves(view))
        self.assertEqual([MOVES[i] for i in np.flatnonzero(base)], ["up", "right"])
        self.assertEqual([MOVES[i] for i in np.flatnonzero(safety_mask(view, None, base))], ["up", "right"])
        self.assertEqual([MOVES[i] for i in np.flatnonzero(safety_mask(view, None, base, level=1))],
                         ["up", "right"])
        self.assertEqual([MOVES[i] for i in np.flatnonzero(safety_mask(view, None, base, level=2))], ["right"])

    def test_shorter_opponent_is_ignored(self):
        from final_project.blackout.ppo_agent import safety_mask
        req = request([(0, 5), (0, 4), (0, 3), (0, 2), (0, 1), (0, 0)], opp_body=[(1, 8), (2, 8), (3, 8)])
        view = View(req)
        base = np.array(safe_moves(view))
        self.assertEqual(list(safety_mask(view, None, base, level=2)), list(safety_mask(view, None, base, level=1)))

    def test_falls_back_to_level1_when_nothing_passes(self):
        from final_project.blackout.ppo_agent import safety_mask
        # Only "up" is possible and it leads next to the longer head's 2-move reach: level 2 keeps it.
        req = request([(0, 5), (0, 4), (0, 3)], opp_body=[(1, 7), (1, 6), (1, 5), (1, 4), (1, 3)])
        view = View(req)
        base = np.array(safe_moves(view))
        self.assertEqual([MOVES[i] for i in np.flatnonzero(base)], ["up"])
        self.assertEqual(list(safety_mask(view, None, base, level=2)), list(safety_mask(view, None, base, level=1)))

    def test_level2_never_empty_and_subset_of_level1(self):
        from final_project.blackout.ppo_agent import safety_mask
        for req in (self._corner_request(), TestSafetyMask._request()):
            view = View(req)
            for bits in range(1, 16):
                base = np.array([(bits >> i) & 1 == 1 for i in range(4)])
                one = safety_mask(view, None, base, level=1)
                two = safety_mask(view, None, base, level=2)
                self.assertTrue(two.any())
                self.assertFalse((two & ~one).any())


@unittest.skipUnless(importlib.util.find_spec("gymnasium"), "gymnasium not installed")
class TestTrainSafety(unittest.TestCase):
    """``CourseEnv(train_safety=...)``: the safety filter on the learner's action mask in training."""

    @staticmethod
    def _moves(level, req):
        from final_project.blackout.course_env import CourseEnv
        env = CourseEnv(radius=5, train_safety=level)
        _, mask = env._observe_me(req)
        return [MOVES[i] for i in np.flatnonzero(mask)]

    def test_default_is_off(self):
        from unittest import mock
        from final_project.blackout import course_env
        env = course_env.CourseEnv(radius=5)
        self.assertEqual(env.train_safety, 0)
        with mock.patch.object(course_env, "safety_mask", side_effect=AssertionError("filter used while off")):
            env.reset(seed=0)
            env.step(int(np.flatnonzero(env.action_masks())[0]))

    def test_risky_moves_are_removed(self):
        # Same positions as TestSafetyMask (level 1) and TestSafetyLookahead (level 2).
        pocket = request([(5, 5), (5, 4), (5, 3)], opp_body=[(4, 6), (3, 6), (3, 5), (3, 4), (4, 4)])
        self.assertEqual(self._moves(0, pocket), ["up", "right", "left"])
        self.assertEqual(self._moves(1, pocket), ["right"])
        corner = TestSafetyLookahead._corner_request()
        self.assertEqual(self._moves(1, corner), ["up", "right"])
        self.assertEqual(self._moves(2, corner), ["right"])

    def test_full_games_use_the_filter_and_always_leave_a_move(self):
        from unittest import mock
        from final_project.blackout import course_env
        for level in (1, 2):
            calls = []
            real = course_env.safety_mask

            def spy(view, memory, mask, level=1):
                out = real(view, memory, mask, level=level)
                calls.append((level, np.array(mask, dtype=bool), np.array(out, dtype=bool)))
                return out

            with mock.patch.object(course_env, "safety_mask", spy):
                env = course_env.CourseEnv(radius=5, train_safety=level)
                env.reset(seed=0)
                self.assertEqual(len(calls), 1)                 # reset is filtered too
                for _ in range(600):
                    self.assertTrue(np.array_equal(env.action_masks(), calls[-1][2]))
                    _, _, term, trunc, _ = env.step(int(np.flatnonzero(env.action_masks())[0]))
                    if term or trunc:
                        break
            self.assertTrue(term or trunc)
            for used, base, out in calls:
                self.assertEqual(used, level)
                self.assertFalse((out & ~base).any())           # only removes moves
                self.assertTrue(out.any() or not base.any())    # never removes the last one