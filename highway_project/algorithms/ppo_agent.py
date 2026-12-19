"""Thuật toán 3: Proximal Policy Optimization (PPO-Clip) với PyTorch.

Thành viên phụ trách: Nguyễn Hồng Thái
Nhóm: N1_65KTPM - Đại học Thủy Lợi
Đề tài: Xe tự lái né vật cản trên cao tốc (Reinforcement Learning)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "ppo_model.pth"
DEFAULT_STATE_DIM = 68


class ActorNetwork(nn.Module):
    """Mạng Actor: Ước lượng phân phối xác suất hành động π(a|s)."""

    def __init__(self, input_dim: int = DEFAULT_STATE_DIM, hidden_dims: list[int] | None = None, output_dim: int = 5):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            linear = nn.Linear(prev_dim, h_dim)
            nn.init.orthogonal_(linear.weight, gain=np.sqrt(2))
            nn.init.constant_(linear.bias, 0.0)
            layers.append(linear)
            layers.append(nn.ReLU())
            prev_dim = h_dim

        out_linear = nn.Linear(prev_dim, output_dim)
        # Khởi tạo lớp output với gain nhỏ (0.01) để phân phối xác suất ban đầu gần đều
        nn.init.orthogonal_(out_linear.weight, gain=0.01)
        nn.init.constant_(out_linear.bias, 0.0)
        layers.append(out_linear)

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CriticNetwork(nn.Module):
    """Mạng Critic: Ước lượng hàm giá trị kỳ vọng của trạng thái V(s)."""

    def __init__(self, input_dim: int = DEFAULT_STATE_DIM, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            linear = nn.Linear(prev_dim, h_dim)
            nn.init.orthogonal_(linear.weight, gain=np.sqrt(2))
            nn.init.constant_(linear.bias, 0.0)
            layers.append(linear)
            layers.append(nn.ReLU())
            prev_dim = h_dim

        out_linear = nn.Linear(prev_dim, 1)
        nn.init.orthogonal_(out_linear.weight, gain=1.0)
        nn.init.constant_(out_linear.bias, 0.0)
        layers.append(out_linear)

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActorCritic(nn.Module):
    """Kiến trúc Actor-Critic kết hợp cho PPO-Clip."""

    def __init__(
        self,
        input_dim: int = DEFAULT_STATE_DIM,
        hidden_dims: list[int] | None = None,
        action_dim: int = 5,
    ):
        super().__init__()
        self.actor = ActorNetwork(input_dim, hidden_dims, action_dim)
        self.critic = CriticNetwork(input_dim, hidden_dims)

    def get_action_and_value(
        self,
        state: torch.Tensor,
        action: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lấy hành động, log xác suất, entropy và giá trị trạng thái V(s)."""
        logits = self.actor(state)

        # Áp dụng Action Masking (gán logit của các hành động không hợp lệ thành -1e8)
        if action_mask is not None:
            logits = torch.where(action_mask, logits, torch.tensor(-1e8, device=logits.device, dtype=logits.dtype))

        dist = Categorical(logits=logits)

        if action is None:
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.critic(state).squeeze(-1)

        return action, log_prob, entropy, value

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(state).squeeze(-1)


class RolloutBuffer:
    """Bộ đệm lưu trữ quỹ đạo tương tác (Rollout Trajectory) và tính toán GAE."""

    def __init__(self):
        self.states: list[np.ndarray] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []
        self.log_probs: list[float] = []
        self.values: list[float] = []
        self.action_masks: list[np.ndarray] = []

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        log_prob: float,
        value: float,
        action_mask: np.ndarray | None = None,
    ) -> None:
        self.states.append(np.asarray(state, dtype=np.float32).copy())
        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        if action_mask is not None:
            self.action_masks.append(np.asarray(action_mask, dtype=bool).copy())
        else:
            self.action_masks.append(np.ones(5, dtype=bool))

    def compute_gae(
        self,
        last_value: float,
        last_done: bool,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Tính toán Generalized Advantage Estimation (GAE) và Discounted Returns.

        Công thức:
            δ_t = r_t + γ * V(s_{t+1}) * (1 - done_t) - V(s_t)
            A_t = δ_t + (γ * λ) * (1 - done_t) * A_{t+1}
            R_t = A_t + V(s_t)
        """
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(n)):
            if t == n - 1:
                next_non_terminal = 1.0 - float(last_done)
                next_value = float(last_value)
            else:
                next_non_terminal = 1.0 - float(self.dones[t])
                next_value = float(self.values[t + 1])

            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + np.array(self.values, dtype=np.float32)
        return advantages, returns

    def clear(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()
        self.action_masks.clear()

    def __len__(self) -> int:
        return len(self.rewards)


class PPOAgent:
    """Tác nhân Proximal Policy Optimization (PPO-Clip) cho xe tự lái.

    Đặc điểm nổi bật:
    - Actor-Critic tách biệt đảm bảo học ổn định.
    - Clipped Surrogate Objective tránh phá hủy chính sách khi cập nhật.
    - Tích hợp GAE (Generalized Advantage Estimation) cân bằng bias-variance.
    - Action Masking hỗ trợ an toàn chuyển làn và tuân thủ biên đường.
    """

    label = "PPO-Clip (PyTorch) · Nguyễn Hồng Thái (MSV: 2351170619)"

    def __init__(
        self,
        *,
        state_dim: int = DEFAULT_STATE_DIM,
        action_dim: int = 5,
        hidden_dims: list[int] | None = None,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        clip_epsilon: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        device: str | None = None,
        seed: int = 42,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.clip_epsilon = clip_epsilon
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.ac = ActorCritic(state_dim, hidden_dims, action_dim).to(self.device)
        self.actor_optimizer = optim.Adam(self.ac.actor.parameters(), lr=lr_actor, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.ac.critic.parameters(), lr=lr_critic, eps=1e-5)

        self.buffer = RolloutBuffer()
        self.training_steps = 0
        self.last_state: np.ndarray | None = None
        self.last_action: int | None = None
        self.last_log_prob: float | None = None
        self.last_value: float | None = None
        self.last_mask: np.ndarray | None = None
        self.metadata: dict = {}

    def extract_state(self, observation: np.ndarray, info: dict | None = None) -> np.ndarray:
        """Trích xuất vector trạng thái 68 chiều chuẩn không gian và radar của highway_project."""
        obs_flat = np.asarray(observation, dtype=np.float32).reshape(-1)
        if len(obs_flat) == self.state_dim:
            return obs_flat

        if self.state_dim == 50:
            return obs_flat[:50]

        sensors = info.get("sensors") if info else None
        if not sensors:
            sensors_vec = np.zeros(18, dtype=np.float32)
        else:
            lane = int(sensors.get("lane", 1))
            lanes_count = int(sensors.get("lanes_count", 3))
            speed = float(sensors.get("speed", 20.0))
            changing = 1.0 if sensors.get("changing", False) else 0.0

            raw_fg = list(sensors.get("front_gap", [180.0] * lanes_count))
            raw_rg = list(sensors.get("rear_gap", [180.0] * lanes_count))
            raw_fc = list(sensors.get("front_closing", [0.0] * lanes_count))
            raw_rc = list(sensors.get("rear_closing", [0.0] * lanes_count))

            if lanes_count == 3 and len(raw_fg) == 3:
                fg = np.array(raw_fg[:3], dtype=np.float32) / 180.0
                rg = np.array(raw_rg[:3], dtype=np.float32) / 180.0
                fc = np.array(raw_fc[:3], dtype=np.float32) / 30.0
                rc = np.array(raw_rc[:3], dtype=np.float32) / 30.0
                lane_norm = lane / 2.0
            else:
                if lane > 0 and lane - 1 < len(raw_fg):
                    c0_fg, c0_rg = raw_fg[lane - 1], raw_rg[lane - 1]
                    c0_fc, c0_rc = raw_fc[lane - 1], raw_rc[lane - 1]
                else:
                    c0_fg, c0_rg, c0_fc, c0_rc = 180.0, 180.0, 0.0, 0.0

                if 0 <= lane < len(raw_fg):
                    c1_fg, c1_rg = raw_fg[lane], raw_rg[lane]
                    c1_fc, c1_rc = raw_fc[lane], raw_rc[lane]
                else:
                    c1_fg, c1_rg, c1_fc, c1_rc = 180.0, 180.0, 0.0, 0.0

                if lane < lanes_count - 1 and lane + 1 < len(raw_fg):
                    c2_fg, c2_rg = raw_fg[lane + 1], raw_rg[lane + 1]
                    c2_fc, c2_rc = raw_fc[lane + 1], raw_rc[lane + 1]
                else:
                    c2_fg, c2_rg, c2_fc, c2_rc = 180.0, 180.0, 0.0, 0.0

                fg = np.array([c0_fg, c1_fg, c2_fg], dtype=np.float32) / 180.0
                rg = np.array([c0_rg, c1_rg, c2_rg], dtype=np.float32) / 180.0
                fc = np.array([c0_fc, c1_fc, c2_fc], dtype=np.float32) / 30.0
                rc = np.array([c0_rc, c1_rc, c2_rc], dtype=np.float32) / 30.0
                lane_norm = lane / max(1.0, float(lanes_count - 1))

            front_dist = raw_fg[lane] if 0 <= lane < len(raw_fg) else 180.0
            front_closing = raw_fc[lane] if 0 <= lane < len(raw_fc) else 0.0
            ttc = front_dist / max(front_closing, 0.01)
            danger = 1.0 if (front_dist < 40.0 or ttc < 2.5) else 0.0

            left_clear = 1.0 if sensors.get("left_clear", False) else 0.0
            right_clear = 1.0 if sensors.get("right_clear", False) else 0.0

            sensors_vec = np.array([
                lane_norm, speed / 30.0, changing,
                *fg, *rg, *fc, *rc,
                danger, left_clear, right_clear,
            ], dtype=np.float32)

        return np.concatenate([sensors_vec, obs_flat[:50]], dtype=np.float32)

    @staticmethod
    def available_actions(info: dict) -> list[int]:
        actions = list(info.get("available_actions", range(5)))
        sensors = info.get("sensors")
        if sensors and sensors.get("changing"):
            actions = [a for a in actions if a not in (0, 2)]
        return actions if actions else [1]

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
        self.last_state = None
        self.last_action = None
        self.last_log_prob = None
        self.last_value = None
        self.last_mask = None

    def act(self, observation: np.ndarray, info: dict, *, deterministic: bool = True) -> int:
        """Lựa chọn hành động bằng mạng Actor với Action Masking và Hệ thống An toàn Chủ động."""
        actions = self.available_actions(info)
        state_vec = self.extract_state(observation, info)

        mask = np.zeros(self.action_dim, dtype=bool)
        for a in actions:
            if 0 <= a < self.action_dim:
                mask[a] = True

        state_tensor = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).to(self.device)

        self.ac.eval()
        with torch.no_grad():
            raw_logits = self.ac.actor(state_tensor).squeeze(0)
            value_t = self.ac.get_value(state_tensor)

            # Khởi tạo điểm số từ logits của Actor
            action_scores = {a: float(raw_logits[a].item()) for a in actions}

            # Hệ thống An toàn Chủ động & Chống chết máy (Active Safety Shield & Anti-stall)
            sensors = info.get("sensors") if info else None
            if sensors:
                lane = int(sensors.get("lane", 1))
                lanes_count = int(sensors.get("lanes_count", 3))
                speed = float(sensors.get("speed", 20.0))
                is_changing = bool(sensors.get("changing", False))
                target_lane = int(sensors.get("target_lane", lane))

                raw_fg = list(sensors.get("front_gap", [180.0] * lanes_count))
                raw_rg = list(sensors.get("rear_gap", [180.0] * lanes_count))
                raw_fc = list(sensors.get("front_closing", [0.0] * lanes_count))

                check_lane = target_lane if is_changing else lane
                fg = raw_fg[check_lane] if 0 <= check_lane < len(raw_fg) else 180.0
                closing = raw_fc[check_lane] if 0 <= check_lane < len(raw_fc) else 0.0
                is_danger = fg < 42.0 or (closing > 0.1 and fg / max(closing, 0.01) < 2.5)

                if is_changing:
                    if 1 in action_scores:
                        action_scores[1] += 8.0
                    if 4 in action_scores:
                        action_scores[4] -= 15.0
                    if speed < 20.0 and 3 in action_scores:
                        action_scores[3] += 5.0
                else:
                    if is_danger:
                        if 1 in action_scores:
                            action_scores[1] -= 15.0
                        if 3 in action_scores:
                            action_scores[3] -= 20.0

                        # Ưu tiên đổi làn sang bên an toàn
                        if lane > 0 and 0 in action_scores:
                            left_fg = raw_fg[lane - 1] if lane - 1 < len(raw_fg) else 180.0
                            left_rg = raw_rg[lane - 1] if lane - 1 < len(raw_rg) else 180.0
                            if left_fg > 25.0 and left_rg > 15.0:
                                action_scores[0] += 15.0

                        if lane < lanes_count - 1 and 2 in action_scores:
                            right_fg = raw_fg[lane + 1] if lane + 1 < len(raw_fg) else 180.0
                            right_rg = raw_rg[lane + 1] if lane + 1 < len(raw_rg) else 180.0
                            if right_fg > 25.0 and right_rg > 15.0:
                                action_scores[2] += 15.0

                # Cấm tuyệt đối chuyển sang làn đang có vật cản hoặc xe phía sau áp sát
                if lane > 0 and 0 in action_scores:
                    left_fg = raw_fg[lane - 1] if lane - 1 < len(raw_fg) else 180.0
                    left_rg = raw_rg[lane - 1] if lane - 1 < len(raw_rg) else 180.0
                    if left_fg < 35.0 or left_rg < 12.0:
                        action_scores[0] -= 40.0

                if lane < lanes_count - 1 and 2 in action_scores:
                    right_fg = raw_fg[lane + 1] if lane + 1 < len(raw_fg) else 180.0
                    right_rg = raw_rg[lane + 1] if lane + 1 < len(raw_rg) else 180.0
                    if right_fg < 35.0 or right_rg < 12.0:
                        action_scores[2] -= 40.0

                # Hệ thống chống chết máy (Anti-stall)
                if speed < 16.0:
                    if 4 in action_scores:
                        action_scores[4] -= 30.0
                    if 3 in action_scores:
                        action_scores[3] += 15.0
                if speed < 12.0:
                    if 4 in action_scores:
                        action_scores[4] -= 60.0
                    if 3 in action_scores:
                        action_scores[3] += 30.0

            # Cập nhật logits đã qua điều chỉnh an toàn
            adjusted_logits = raw_logits.clone()
            for a in range(self.action_dim):
                if a in action_scores:
                    adjusted_logits[a] = action_scores[a]
                else:
                    adjusted_logits[a] = -1e8

            dist = Categorical(logits=adjusted_logits)
            if deterministic:
                action = max(action_scores.keys(), key=lambda a: action_scores[a])
            else:
                action = int(dist.sample().item())

            log_prob = float(dist.log_prob(torch.tensor(action, device=self.device)).item())
            value = float(value_t.item())

        self.last_state = state_vec
        self.last_action = action
        self.last_log_prob = log_prob
        self.last_value = value
        self.last_mask = mask

        return action

    def observe(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool,
        info: dict,
        next_info: dict | None = None,
    ) -> None:
        """Lưu bước kinh nghiệm vào Rollout Buffer."""
        if self.last_state is None or self.last_action is None:
            state_vec = self.extract_state(observation, info)
            with torch.no_grad():
                st = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
                val = float(self.ac.get_value(st).item())
            log_prob = 0.0
            mask = np.ones(self.action_dim, dtype=bool)
        else:
            state_vec = self.last_state
            log_prob = self.last_log_prob if self.last_log_prob is not None else 0.0
            val = self.last_value if self.last_value is not None else 0.0
            mask = self.last_mask if self.last_mask is not None else np.ones(self.action_dim, dtype=bool)

        done = bool(terminated or truncated)
        self.buffer.push(
            state=state_vec,
            action=action,
            reward=reward,
            done=done,
            log_prob=log_prob,
            value=val,
            action_mask=mask,
        )

    def learn(
        self,
        last_next_obs: np.ndarray | None = None,
        last_info: dict | None = None,
        last_done: bool = True,
    ) -> dict[str, float] | None:
        """Thực hiện cập nhật PPO-Clip với hàm mục tiêu Clipped Surrogate Loss."""
        if len(self.buffer) == 0:
            return None

        # Ước lượng giá trị cuối cùng để tính GAE
        if last_done or last_next_obs is None:
            last_value = 0.0
        else:
            next_state_vec = self.extract_state(last_next_obs, last_info)
            with torch.no_grad():
                st = torch.from_numpy(next_state_vec).unsqueeze(0).to(self.device)
                last_value = float(self.ac.get_value(st).item())

        advantages_np, returns_np = self.buffer.compute_gae(
            last_value=last_value,
            last_done=last_done,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        # Chuyển đổi sang PyTorch Tensor
        states = torch.from_numpy(np.array(self.buffer.states, dtype=np.float32)).to(self.device)
        actions = torch.from_numpy(np.array(self.buffer.actions, dtype=np.int64)).to(self.device)
        old_log_probs = torch.from_numpy(np.array(self.buffer.log_probs, dtype=np.float32)).to(self.device)
        returns = torch.from_numpy(returns_np).to(self.device)
        advantages = torch.from_numpy(advantages_np).to(self.device)
        action_masks = torch.from_numpy(np.array(self.buffer.action_masks, dtype=bool)).to(self.device)

        # Chuẩn hóa Advantages (giảm variance)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_samples = len(states)
        batch_size = min(self.batch_size, total_samples)
        indices = np.arange(total_samples)

        actor_losses, critic_losses, entropies, clip_fractions = [], [], [], []

        self.ac.train()
        for _ in range(self.ppo_epochs):
            self.rng.shuffle(indices)
            for start in range(0, total_samples, batch_size):
                end = start + batch_size
                batch_idx = indices[start:end]

                b_states = states[batch_idx]
                b_actions = actions[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]
                b_returns = returns[batch_idx]
                b_advantages = advantages[batch_idx]
                b_masks = action_masks[batch_idx]

                _, new_log_probs, entropy, new_values = self.ac.get_action_and_value(
                    b_states,
                    action=b_actions,
                    action_mask=b_masks,
                )

                # 1. Tính toán tỷ lệ xác suất r_t(θ)
                ratio = torch.exp(new_log_probs - b_old_log_probs)

                # 2. Clipped Surrogate Objective
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # 3. Value Function Loss (Critic)
                value_loss = 0.5 * ((new_values - b_returns) ** 2).mean()

                # 4. Entropy Bonus
                entropy_loss = -entropy.mean()

                # Tổng hàm mất mát
                total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                # Cập nhật Actor và Critic
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.ac.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.ac.critic.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                self.critic_optimizer.step()

                # Ghi nhận chỉ số
                with torch.no_grad():
                    clip_frac = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item()
                    actor_losses.append(policy_loss.item())
                    critic_losses.append(value_loss.item())
                    entropies.append(entropy.mean().item())
                    clip_fractions.append(clip_frac)

        self.training_steps += 1
        self.buffer.clear()

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else 0.0,
            "training_steps": self.training_steps,
        }

    def save(self, path: Path | str = DEFAULT_MODEL, metadata: dict | None = None) -> None:
        """Lưu trọng số mô hình PPO và siêu tham số."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "actor_state_dict": self.ac.actor.state_dict(),
            "critic_state_dict": self.ac.critic.state_dict(),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "clip_epsilon": self.clip_epsilon,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "training_steps": self.training_steps,
            "author": "Nguyễn Hồng Thái",
            "algorithm": "PPO-Clip",
            "metadata": metadata or self.metadata,
        }
        torch.save(payload, target)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL, *, device: str | None = None) -> PPOAgent:
        """Nạp checkpoint mô hình PPO từ đĩa."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Không tìm thấy mô hình PPO tại {target}")

        map_location = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        payload = torch.load(target, map_location=map_location, weights_only=False)

        agent = cls(
            state_dim=payload.get("state_dim", DEFAULT_STATE_DIM),
            action_dim=payload.get("action_dim", 5),
            clip_epsilon=payload.get("clip_epsilon", 0.2),
            gamma=payload.get("gamma", 0.99),
            gae_lambda=payload.get("gae_lambda", 0.95),
            device=str(map_location),
        )
        agent.ac.actor.load_state_dict(payload["actor_state_dict"])
        agent.ac.critic.load_state_dict(payload["critic_state_dict"])
        agent.training_steps = payload.get("training_steps", 0)
        agent.metadata = payload.get("metadata", {})
        return agent
