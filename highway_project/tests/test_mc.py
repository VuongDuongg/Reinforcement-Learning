"""Kiểm thử On-policy first-visit MC control (Sơn): khớp mã giả Sutton & Barto (2018) tr. 101."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..algorithms.mc_agent import N_ACTIONS, STATE_SHAPE, OnPolicyMCAgent
from ..environment.environment import make_env

S_A = (1, 0, 2, 2, 2, 0)
S_B = (1, 3, 2, 1, 3, 0)


class MCTests(unittest.TestCase):
    def test_initial_policy_is_epsilon_soft(self):
        agent = OnPolicyMCAgent(epsilon=0.1)
        np.testing.assert_allclose(agent.pi.sum(axis=-1), 1.0)
        self.assertTrue(np.all(agent.pi >= 0.1 / N_ACTIONS))

    def test_first_visit_returns_and_q_average(self):
        """Episode S_A→S_B→S_A (cùng hành động 1 ở S_A): chỉ lần ĐẦU (t=0) được tính cho (S_A, 1)."""
        agent = OnPolicyMCAgent(gamma=0.9, epsilon=0.1)
        states, actions, rewards = [S_A, S_B, S_A], [1, 3, 1], [1.0, 2.0, -20.0]
        # G tính ngược: t=2: −20;  t=1: 2 + 0.9·(−20) = −16;  t=0: 1 + 0.9·(−16) = −13.4
        updated = agent.update_from_episode(states, actions, rewards)
        self.assertEqual(updated, 2)                                  # (S_A,1) và (S_B,3)
        self.assertEqual(agent.returns_count[S_A][1], 1)
        self.assertAlmostEqual(agent.q[S_A][1], -13.4)
        self.assertAlmostEqual(agent.q[S_B][3], -16.0)

        # Episode thứ hai: Q(S_A,1) = trung bình của hai lợi nhuận [MC 10]
        agent.update_from_episode([S_A], [1], [5.0])
        self.assertEqual(agent.returns_count[S_A][1], 2)
        self.assertAlmostEqual(agent.q[S_A][1], (-13.4 + 5.0) / 2)

    def test_policy_becomes_epsilon_greedy_wrt_q(self):
        """[MC 11–12] π(A*|S) = 1 − ε + ε/|A|, các hành động khác ε/|A|."""
        agent = OnPolicyMCAgent(epsilon=0.2)
        agent.update_from_episode([S_B], [4], [3.0])    # Q(S_B,4)=3 > 0 = các hành động khác
        expected = np.full(N_ACTIONS, 0.2 / N_ACTIONS)
        expected[4] = 1 - 0.2 + 0.2 / N_ACTIONS
        np.testing.assert_allclose(agent.pi[S_B], expected)
        agent.greedy = True
        self.assertEqual(agent.choose_action(S_B, [0, 1, 2, 3, 4]), 4)
        self.assertNotEqual(agent.choose_action(S_B, [0, 1, 2, 3]), 4)  # tôn trọng hành động hợp lệ

    def test_sampling_follows_pi(self):
        agent = OnPolicyMCAgent(seed=0, epsilon=0.2)
        agent.update_from_episode([S_B], [4], [3.0])
        picks = [agent.choose_action(S_B, [0, 1, 2, 3, 4]) for _ in range(3000)]
        self.assertAlmostEqual(picks.count(4) / 3000, 0.84, delta=0.03)

    def test_discretize_from_env_info(self):
        info = {"available_actions": [0, 1, 2, 3, 4], "sensors": {
            "lane": 0, "lanes_count": 4, "speed": 26.0, "changing": False,
            "front_gap": [8.0, 180.0, 180.0, 180.0], "rear_gap": [180.0] * 4,
            "front_closing": [20.0, 0.0, 0.0, 0.0], "rear_closing": [0.0] * 4}}
        s = OnPolicyMCAgent.discretize(info)
        self.assertEqual(s, (0, 4, 0, 2, 3, 0))      # làn trái cùng, nguy cấp, trái=không có, phải trống
        self.assertTrue(all(0 <= v < n for v, n in zip(s, STATE_SHAPE)))

    def test_generate_and_learn_one_short_episode(self):
        from ..training.train_mc import generate_episode
        agent = OnPolicyMCAgent(seed=1, epsilon=0.3)
        env = make_env(config={"vehicles_count": 4, "route_length": 200.0, "obstacle_distance": 80.0,
                               "duration": 8.0})
        states, actions, rewards, info = generate_episode(env, agent, seed=3)
        env.close()
        self.assertEqual(len(states), len(actions))
        self.assertGreater(agent.update_from_episode(states, actions, rewards), 0)
        np.testing.assert_allclose(agent.pi.sum(axis=-1), 1.0)

    def test_save_load_roundtrip(self):
        agent = OnPolicyMCAgent(epsilon=0.15)
        agent.update_from_episode([S_A, S_B], [1, 0], [1.0, -2.0])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mc.npz"
            agent.save(path)
            loaded = OnPolicyMCAgent.load(path)
        np.testing.assert_allclose(loaded.q, agent.q)
        np.testing.assert_allclose(loaded.pi, agent.pi)
        self.assertEqual(loaded.epsilon, 0.15)


if __name__ == "__main__":
    unittest.main()
