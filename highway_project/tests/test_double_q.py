"""Kiểm thử Double Q-learning: khớp mã giả Sutton & Barto (2018) trang 136."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..algorithms.double_q_agent import N_ACTIONS, N_FEATURES, DoubleQLearningAgent
from ..environment.environment import make_env


def _info(lane=1, lanes=3, speed=20.0, changing=False, front=None, rear=None, fc=None, rc=None):
    return {
        "available_actions": [0, 1, 2, 3, 4],
        "sensors": {
            "lane": lane, "lanes_count": lanes, "speed": speed, "changing": changing,
            "front_gap": front or [180.0] * lanes, "rear_gap": rear or [180.0] * lanes,
            "front_closing": fc or [0.0] * lanes, "rear_closing": rc or [0.0] * lanes,
        },
    }


class DoubleQTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.agent = DoubleQLearningAgent(seed=1, learning_rate=0.1, gamma=0.9)
        self.agent.w1 = rng.normal(size=(N_ACTIONS, N_FEATURES))
        self.agent.w2 = rng.normal(size=(N_ACTIONS, N_FEATURES))
        self.x = rng.uniform(size=N_FEATURES)
        self.xn = rng.uniform(size=N_FEATURES)

    def test_update_q1_branch_matches_pseudocode(self):
        """[MG 8] Q1(S,A) += α(R + γ Q2(S', argmax_a Q1(S',a)) − Q1(S,A)); Q2 giữ nguyên."""
        w1, w2 = self.agent.w1.copy(), self.agent.w2.copy()
        valid = [0, 1, 3]
        a_star = max(valid, key=lambda a: w1[a] @ self.xn)          # Q1 chọn
        delta = 2.0 + 0.9 * (w2[a_star] @ self.xn) - w1[4] @ self.x  # Q2 đánh giá
        got = self.agent.learn(self.x, 4, 2.0, self.xn, valid, terminated=False, update_q1=True)
        self.assertAlmostEqual(got, delta, places=10)
        expected = w1.copy()
        expected[4] += 0.1 * delta * self.x                           # chỉ hàng A = 4 đổi
        np.testing.assert_allclose(self.agent.w1, expected)
        np.testing.assert_array_equal(self.agent.w2, w2)

    def test_update_q2_branch_matches_pseudocode(self):
        """[MG 9] Q2(S,A) += α(R + γ Q1(S', argmax_a Q2(S',a)) − Q2(S,A)); Q1 giữ nguyên."""
        w1, w2 = self.agent.w1.copy(), self.agent.w2.copy()
        valid = [1, 2, 4]
        a_star = max(valid, key=lambda a: w2[a] @ self.xn)
        delta = -1.0 + 0.9 * (w1[a_star] @ self.xn) - w2[0] @ self.x
        got = self.agent.learn(self.x, 0, -1.0, self.xn, valid, terminated=False, update_q1=False)
        self.assertAlmostEqual(got, delta, places=10)
        expected = w2.copy()
        expected[0] += 0.1 * delta * self.x
        np.testing.assert_allclose(self.agent.w2, expected)
        np.testing.assert_array_equal(self.agent.w1, w1)

    def test_terminal_target_is_reward_only(self):
        """Q(terminal, ·) = 0 ⇒ δ = R − Q1(S, A)."""
        q_before = self.agent.w1[1] @ self.x
        got = self.agent.learn(self.x, 1, -20.0, None, None, terminated=True, update_q1=True)
        self.assertAlmostEqual(got, -20.0 - q_before, places=10)

    def test_coin_flip_updates_both_tables_about_equally(self):
        agent = DoubleQLearningAgent(seed=3)
        for _ in range(2000):
            agent.learn(self.x, 1, 1.0, self.xn, [1], terminated=False)
        self.assertEqual(agent.updates_q1 + agent.updates_q2, 2000)
        self.assertLess(abs(agent.updates_q1 - 1000), 120)

    def test_policy_uses_sum_of_q1_and_q2(self):
        """[MG 6] ε-greedy theo Q1 + Q2 (không phải chỉ một bảng)."""
        agent = DoubleQLearningAgent(epsilon=0.0)
        agent.w1[3, 0] = 1.0     # Q1 thích FASTER
        agent.w2[4, 0] = 1.5     # Q2 thích SLOWER mạnh hơn ⇒ tổng chọn SLOWER
        x = np.zeros(N_FEATURES); x[0] = 1.0
        self.assertEqual(agent.choose_action(x, [0, 1, 2, 3, 4]), 4)
        self.assertEqual(agent.choose_action(x, [0, 1, 2, 3]), 3)   # tôn trọng hành động hợp lệ

    def test_features_from_env_info(self):
        x = DoubleQLearningAgent.extract_features(_info())
        self.assertEqual(x.shape, (N_FEATURES,))
        self.assertTrue(np.all((x >= 0) & (x <= 1.2)))
        # Vật cản sát phía trước + làn trái trống ⇒ đặc trưng "nguy hiểm × trái trống" bật.
        x = DoubleQLearningAgent.extract_features(
            _info(front=[180.0, 5.0, 180.0], fc=[0.0, 20.0, 0.0]))
        self.assertGreater(x[17], 0.8)
        # Ở làn trái cùng thì không có làn trái.
        x = DoubleQLearningAgent.extract_features(_info(lane=0))
        self.assertEqual(x[7], 0.0)
        # Đã dính sát xe trước (gap = 0) không được gây lỗi chia cho 0.
        x = DoubleQLearningAgent.extract_features(_info(front=[180.0, 0.0, 180.0], fc=[0.0, 5.0, 0.0]))
        self.assertTrue(np.all(np.isfinite(x)))

    def test_no_lane_change_while_changing(self):
        valid = DoubleQLearningAgent.available(_info(changing=True))
        self.assertNotIn(0, valid)
        self.assertNotIn(2, valid)

    def test_save_load_roundtrip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dq.npz"
            self.agent.save(path)
            loaded = DoubleQLearningAgent.load(path)
        np.testing.assert_allclose(loaded.q_values(self.x), self.agent.q_values(self.x))

    def test_runs_in_env_with_2_to_6_lanes(self):
        agent = DoubleQLearningAgent(seed=0, epsilon=0.5, learning_rate=0.01)
        for lanes in (2, 4, 6):
            env = make_env(config={"lanes_count": lanes, "vehicles_count": 6})
            obs, info = env.reset(seed=lanes)
            x = agent.extract_features(info)
            for _ in range(5):
                a = agent.choose_action(x, agent.available(info))
                obs, r, term, trunc, info = env.step(a)
                x_next = agent.extract_features(info)
                agent.learn(x, a, r, x_next, agent.available(info), terminated=term)
                x = x_next
                if term or trunc:
                    break
            env.close()
        self.assertTrue(np.all(np.isfinite(agent.w1)) and np.all(np.isfinite(agent.w2)))


if __name__ == "__main__":
    unittest.main()
