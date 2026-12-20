"""Kiểm thử thuật toán REINFORCE (Monte-Carlo Policy-Gradient) bằng PyTorch."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..algorithms.reinforce_agent import PolicyNetwork, ReinforceAgent
from ..environment.environment import make_env


class ReinforceTests(unittest.TestCase):
    def test_policy_network_outputs_valid_probability_distribution(self):
        net = PolicyNetwork(input_dim=68, hidden_dims=[64, 64], output_dim=5)
        x = torch.randn(4, 68, dtype=torch.float32)
        probs = net(x)
        self.assertEqual(probs.shape, (4, 5))
        self.assertTrue(torch.all(probs >= 0.0))
        np.testing.assert_allclose(probs.sum(dim=-1).detach().numpy(), np.ones(4), atol=1e-5)

    def test_compute_discounted_monte_carlo_returns(self):
        rewards = [1.0, 2.0, 3.0]
        gamma = 0.9
        returns = ReinforceAgent.compute_returns(rewards, gamma)
        # G_2 = 3.0; G_1 = 2.0 + 0.9*3.0 = 4.7; G_0 = 1.0 + 0.9*4.7 = 5.23
        np.testing.assert_allclose(returns, np.array([5.23, 4.7, 3.0], dtype=np.float32), atol=1e-5)

    def test_action_masking_respects_available_actions(self):
        agent = ReinforceAgent(state_dim=68, action_dim=5, deterministic=False)
        obs = np.zeros((10, 5), dtype=np.float32)
        info = {"available_actions": [1, 3], "sensors": {"changing": False}}
        for _ in range(15):
            action = agent.act(obs, info)
            self.assertIn(action, [1, 3])

    def test_episode_learning_updates_weights_and_clears_trajectory(self):
        agent = ReinforceAgent(state_dim=68, action_dim=5, lr=1e-2, gamma=0.95)
        before_params = [p.clone().detach() for p in agent.policy_net.parameters()]

        obs = np.zeros((10, 5), dtype=np.float32)
        info = {"available_actions": [0, 1, 2, 3, 4], "sensors": {"lane": 1, "lanes_count": 3, "speed": 20.0}}
        for step in range(5):
            action = agent.act(obs, info)
            agent.observe(obs, action, float(step + 1), obs, terminated=(step == 4), truncated=False, info=info)

        self.assertEqual(len(agent.trajectory), 5)
        loss = agent.learn_episode()
        self.assertIsNotNone(loss)
        self.assertEqual(len(agent.trajectory), 0)
        self.assertEqual(agent.training_episodes, 1)

        after_params = list(agent.policy_net.parameters())
        changed = any(not torch.equal(b, a) for b, a in zip(before_params, after_params))
        self.assertTrue(changed, "Tham số mạng chính sách phải được cập nhật sau learn_episode()")

    def test_save_load_and_gym_env_integration(self):
        env = make_env(seed=42, config={"vehicles_count": 8, "obstacle_count": 1})
        self.addCleanup(env.close)
        obs, info = env.reset(seed=42)

        agent = ReinforceAgent(seed=42, deterministic=True)
        action = agent.act(obs, info)
        self.assertIn(action, [0, 1, 2, 3, 4])

        output_dir = Path(__file__).parent.parent / "results"
        output_dir.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as tmpdir:
            model_path = Path(tmpdir) / "reinforce_test.pth"
            agent.save(model_path, metadata={"test": True})
            loaded = ReinforceAgent.load(model_path, deterministic=True)
            self.assertEqual(loaded.act(obs, info), action)


if __name__ == "__main__":
    unittest.main()
