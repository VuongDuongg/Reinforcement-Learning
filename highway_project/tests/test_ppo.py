"""Kiểm thử thuật toán Proximal Policy Optimization (PPO-Clip) bằng PyTorch.

Tác giả bài kiểm thử: Nguyễn Hồng Thái (MSV: 2351170619)
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..algorithms.ppo_agent import ActorCritic, PPOAgent, RolloutBuffer
from ..environment.environment import make_env


class PPOTests(unittest.TestCase):
    def test_actor_critic_forward_and_shapes(self):
        ac = ActorCritic(input_dim=68, hidden_dims=[128, 128], action_dim=5)
        dummy_state = torch.randn(4, 68, dtype=torch.float32)

        action, log_prob, entropy, value = ac.get_action_and_value(dummy_state)
        self.assertEqual(action.shape, (4,))
        self.assertEqual(log_prob.shape, (4,))
        self.assertEqual(entropy.shape, (4,))
        self.assertEqual(value.shape, (4,))
        self.assertTrue(torch.all(torch.isfinite(value)))
        self.assertTrue(torch.all(torch.isfinite(log_prob)))

    def test_action_masking_restricts_actions(self):
        ac = ActorCritic(input_dim=50, hidden_dims=[64, 64], action_dim=5)
        dummy_state = torch.randn(1, 50, dtype=torch.float32)
        # Chỉ cho phép hành động 1 (IDLE) và 3 (FASTER)
        mask = torch.tensor([[False, True, False, True, False]], dtype=torch.bool)

        for _ in range(20):
            action, _, _, _ = ac.get_action_and_value(dummy_state, action_mask=mask, deterministic=False)
            self.assertIn(int(action.item()), [1, 3])

    def test_rollout_buffer_gae_calculation(self):
        buffer = RolloutBuffer()
        # Đẩy 3 bước chuyển tiếp mẫu
        buffer.push(state=np.zeros(50), action=1, reward=1.0, done=False, log_prob=-0.5, value=2.0)
        buffer.push(state=np.zeros(50), action=2, reward=2.0, done=False, log_prob=-0.7, value=1.5)
        buffer.push(state=np.zeros(50), action=0, reward=5.0, done=True, log_prob=-0.3, value=3.0)

        self.assertEqual(len(buffer), 3)

        advantages, returns = buffer.compute_gae(last_value=0.0, last_done=True, gamma=0.99, gae_lambda=0.95)
        self.assertEqual(len(advantages), 3)
        self.assertEqual(len(returns), 3)
        # Bước cuối cùng kết thúc: delta_2 = reward_2 - value_2 = 5.0 - 3.0 = 2.0
        self.assertAlmostEqual(advantages[2], 2.0, places=4)
        self.assertAlmostEqual(returns[2], 5.0, places=4)

    def test_ppo_learn_clipped_surrogate_loss(self):
        agent = PPOAgent(state_dim=50, action_dim=5, batch_size=4, ppo_epochs=2)
        # Nạp dữ liệu giả lập vào buffer
        for i in range(8):
            s = np.random.randn(50).astype(np.float32)
            mask = np.ones(5, dtype=bool)
            buffer_action = i % 5
            agent.buffer.push(
                state=s,
                action=buffer_action,
                reward=1.0,
                done=(i == 7),
                log_prob=-1.2,
                value=0.5,
                action_mask=mask,
            )

        metrics = agent.learn(last_next_obs=np.zeros(50), last_info={}, last_done=True)
        self.assertIsNotNone(metrics)
        self.assertIn("actor_loss", metrics)
        self.assertIn("critic_loss", metrics)
        self.assertIn("entropy", metrics)
        self.assertIn("clip_fraction", metrics)
        self.assertEqual(agent.training_steps, 1)
        self.assertEqual(len(agent.buffer), 0)

    def test_ppo_save_and_load_deterministic(self):
        agent = PPOAgent(state_dim=68, action_dim=5)
        obs = np.random.randn(10, 5).astype(np.float32)
        info = {
            "available_actions": [0, 1, 2, 3, 4],
            "sensors": {"changing": False, "lane": 1, "lanes_count": 3, "speed": 20.0},
        }

        with TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "ppo_test.pth"
            agent.save(model_path, metadata={"author": "Nguyễn Hồng Thái"})
            self.assertTrue(model_path.exists())

            loaded_agent = PPOAgent.load(model_path)
            self.assertEqual(loaded_agent.state_dim, 68)
            self.assertEqual(loaded_agent.metadata.get("author"), "Nguyễn Hồng Thái")

            action_1 = agent.act(obs, info, deterministic=True)
            action_2 = loaded_agent.act(obs, info, deterministic=True)
            self.assertEqual(action_1, action_2)

    def test_ppo_gymnasium_integration_step(self):
        env = make_env(config={"vehicles_count": 0, "obstacle_count": 1})
        agent = PPOAgent(state_dim=68, action_dim=5)

        try:
            obs, info = env.reset(seed=101)
            agent.reset(seed=101)
            for _ in range(5):
                action = agent.act(obs, info, deterministic=False)
                self.assertIn(action, range(5))
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                agent.observe(obs, action, reward, next_obs, terminated, truncated, info, next_info)
                obs, info = next_obs, next_info
                if terminated or truncated:
                    break
            self.assertGreater(len(agent.buffer), 0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
