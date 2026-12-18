"""Kiểm thử thuật toán 2: Episodic Semi-gradient SARSA (PyTorch - Ngô Tuấn Anh)."""

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..algorithms.sarsa_agent import STATE_DIM, SarsaAgent, SarsaNetwork
from ..environment.environment import make_env


class SarsaTests(unittest.TestCase):
    def test_semi_gradient_sarsa_matches_exact_textbook_weight_update(self):
        """Kiểm chứng khớp toán học: w ← w + α [R + γ q̂(S', A', w) - q̂(S, A, w)] ∇q̂(S, A, w)."""
        agent = SarsaAgent(seed=7, learning_rate=0.05, gamma=0.9, grad_clip=0.0)
        s = np.linspace(0.1, 0.9, STATE_DIM, dtype=np.float32)
        s_next = np.linspace(0.9, 0.1, STATE_DIM, dtype=np.float32)
        action, next_action, reward = 2, 4, 1.5

        # Tính tay giá trị q̂(S, A, w), q̂(S', A', w) và gradient ∇q̂(S, A, w) trên bản sao mạng
        ref_net = copy.deepcopy(agent.q_net)
        s_t = torch.from_numpy(s).unsqueeze(0)
        ns_t = torch.from_numpy(s_next).unsqueeze(0)
        with torch.no_grad():
            q_next_ref = ref_net(ns_t)[0, next_action].item()
        q_sa_ref = ref_net(s_t)[0, action]
        ref_net.zero_grad()
        q_sa_ref.backward()

        expected_td = reward + 0.9 * q_next_ref - float(q_sa_ref.item())
        expected_weights = [p.detach().clone() + 0.05 * expected_td * p.grad.detach() for p in ref_net.parameters()]

        # Chạy agent.learn()
        td_error = agent.learn(s, action, reward, s_next, next_action, terminated=False)
        self.assertAlmostEqual(td_error, expected_td, places=5)
        self.assertEqual(agent.training_steps, 1)

        for actual_p, exp_p in zip(agent.q_net.parameters(), expected_weights):
            self.assertTrue(torch.allclose(actual_p.detach(), exp_p, atol=1e-6))

    def test_semi_gradient_sarsa_terminal_ignores_next_state(self):
        """Kiểm chứng nhánh terminal: w ← w + α [R - q̂(S, A, w)] ∇q̂(S, A, w)."""
        agent = SarsaAgent(seed=11, learning_rate=0.02, gamma=0.98, grad_clip=0.0)
        s = np.ones(STATE_DIM, dtype=np.float32) * 0.5
        q_before = float(agent.q_values(s)[1])

        td_error = agent.learn(s, action=1, reward=-20.0, next_state=None, next_action=None, terminated=True)
        self.assertAlmostEqual(td_error, -20.0 - q_before, places=5)
        q_after = float(agent.q_values(s)[1])
        self.assertLess(q_after, q_before)

    def test_sarsa_action_masking_and_changing_lock(self):
        agent = SarsaAgent(seed=7, epsilon=0.0)
        info = {
            "available_actions": [0, 1, 2, 3, 4],
            "sensors": {
                "lane": 1,
                "lanes_count": 3,
                "speed": 20.0,
                "changing": True,
                "front_gap": [180.0, 180.0, 180.0],
                "rear_gap": [180.0, 180.0, 180.0],
                "front_closing": [0.0, 0.0, 0.0],
                "rear_closing": [0.0, 0.0, 0.0],
            },
        }
        valid = agent.available(info)
        self.assertNotIn(0, valid)
        self.assertNotIn(2, valid)
        action = agent.act(np.zeros((10, 5), dtype=np.float32), info)
        self.assertIn(action, valid)

    def test_sarsa_save_load_roundtrip_pth(self):
        agent = SarsaAgent(seed=13, learning_rate=0.003, gamma=0.97, epsilon=0.0)
        self.assertIsInstance(agent.q_net, SarsaNetwork)
        s = np.linspace(0.0, 1.0, STATE_DIM, dtype=np.float32)
        agent.learn(s, action=3, reward=1.0, next_state=s, next_action=1, terminated=False)
        q_before = agent.q_values(s)

        with TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "sarsa_test.pth"
            agent.save(model_path, metadata={"test": True})
            loaded = SarsaAgent.load(model_path)

        q_after = loaded.q_values(s)
        np.testing.assert_allclose(q_after, q_before, atol=1e-6)
        self.assertEqual(loaded.training_steps, 1)
        self.assertEqual(loaded.state_dim, STATE_DIM)
        self.assertEqual(loaded.metadata.get("algorithm"), "semi_gradient_sarsa_pytorch")

    def test_sarsa_works_across_dynamic_lanes_2_to_6(self):
        agent = SarsaAgent(epsilon=0.0)
        for lanes in (2, 3, 4, 5, 6):
            env = make_env(config={"lanes_count": lanes, "vehicles_count": "sparse", "initial_speed": 22.0})
            obs, info = env.reset(seed=42)
            state = agent.extract_state(info)
            self.assertEqual(state.shape, (STATE_DIM,))
            self.assertTrue(np.all(np.isfinite(state)))
            action = agent.act(obs, info)
            self.assertIn(action, range(5))
            obs, reward, term, trunc, info = env.step(action)
            self.assertFalse(term)
            env.close()


if __name__ == "__main__":
    unittest.main()
