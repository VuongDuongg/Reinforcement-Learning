"""REINFORCE (Monte-Carlo Policy-Gradient Control) với PyTorch cho bài toán xe tự lái né vật cản.

Thuật toán thuộc nhánh Policy-based (Học trực tiếp chính sách pi(a | s, theta)):
1. Mạng chính sách PolicyNetwork xuất phân phối xác suất Softmax cho 5 hành động rời rạc.
2. Trong mỗi episode, tác nhân chạy hết quỹ đạo và lưu lại (S_t, A_t, R_{t+1}).
3. Cuối episode, tính tổng phần thưởng chiết khấu Monte Carlo:
   G_t = sum_{k=t+1}^{T} gamma^(k-t-1) * R_k
4. Cập nhật tham số theta theo Policy Gradient:
   theta <- theta + alpha * G_t * grad(ln pi(A_t | S_t, theta))
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from .dqn_agent import DEFAULT_STATE_DIM, DQNAgent

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "reinforce_model.pth"


class PolicyNetwork(nn.Module):
    """Mạng nơ-ron tham số hóa chính sách pi(a | s, theta)."""

    def __init__(
        self,
        input_dim: int = DEFAULT_STATE_DIM,
        hidden_dims: list[int] | None = None,
        output_dim: int = 5,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]

        self.input_dim = int(input_dim)
        self.hidden_dims = list(hidden_dims)
        self.output_dim = int(output_dim)

        layers: list[nn.Module] = []
        prev_dim = self.input_dim
        for h_dim in self.hidden_dims:
            linear = nn.Linear(prev_dim, h_dim)
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.constant_(linear.bias, 0.0)
            layers.append(linear)
            layers.append(nn.ReLU())
            prev_dim = h_dim

        out_linear = nn.Linear(prev_dim, self.output_dim)
        nn.init.xavier_normal_(out_linear.weight, gain=0.1)
        nn.init.constant_(out_linear.bias, 0.0)
        layers.append(out_linear)

        self.net = nn.Sequential(*layers)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về logits thô trước Softmax."""
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về phân phối xác suất hành động pi(a | s, theta) qua Softmax."""
        return torch.softmax(self.net(x), dim=-1)


class ValueNetwork(nn.Module):
    """Mạng giá trị trạng thái V(s, phi) làm Baseline giảm phương sai cho REINFORCE."""

    def __init__(self, input_dim: int = DEFAULT_STATE_DIM, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]
        layers: list[nn.Module] = []
        prev_dim = int(input_dim)
        for h_dim in hidden_dims:
            linear = nn.Linear(prev_dim, h_dim)
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.constant_(linear.bias, 0.0)
            layers.append(linear)
            layers.append(nn.ReLU())
            prev_dim = h_dim
        out_linear = nn.Linear(prev_dim, 1)
        nn.init.xavier_normal_(out_linear.weight)
        nn.init.constant_(out_linear.bias, 0.0)
        layers.append(out_linear)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ReinforceAgent:
    """Tác nhân REINFORCE (Monte-Carlo Policy-Gradient) điều khiển xe tự hành."""

    label = "REINFORCE · Monte-Carlo Policy-Gradient (PyTorch)"

    def __init__(
        self,
        *,
        state_dim: int = DEFAULT_STATE_DIM,
        action_dim: int = 5,
        hidden_dims: list[int] | None = None,
        lr: float = 3e-4,
        value_lr: float = 1e-3,
        gamma: float = 0.96,
        entropy_coef: float = 0.005,
        use_baseline: bool = True,
        deterministic: bool = False,
        device: str | None = None,
        seed: int = 42,
    ):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = list(hidden_dims) if hidden_dims is not None else [128, 128]
        self.lr = float(lr)
        self.value_lr = float(value_lr)
        self.gamma = float(gamma)
        self.entropy_coef = float(entropy_coef)
        self.use_baseline = bool(use_baseline)
        self.deterministic = bool(deterministic)
        self.epsilon = 0.0  # Tương thích giao diện các agent khác khi eval

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.policy_net = PolicyNetwork(self.state_dim, self.hidden_dims, self.action_dim).to(self.device)
        self.value_net = ValueNetwork(self.state_dim, self.hidden_dims).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=self.value_lr)

        # Bộ nhớ quỹ đạo của 1 hoặc nhiều episode: (state_vec, available_actions, action, reward)
        self.trajectory: list[tuple[np.ndarray, list[int], int, float]] = []
        self.pending_episodes: list[list[tuple[np.ndarray, list[int], int, float]]] = []
        self.last_state: np.ndarray | None = None
        self.last_available: list[int] = list(range(self.action_dim))
        self.training_steps = 0
        self.training_episodes = 0
        self.metadata: dict = {}

    def extract_state(self, observation: np.ndarray, info: dict | None = None) -> np.ndarray:
        """Tái sử dụng bộ trích xuất đặc trưng 68 chiều (50 Kinematics + 18 radar cảm biến)."""
        return DQNAgent.extract_state(self, observation, info)

    @staticmethod
    def available_actions(info: dict | None) -> list[int]:
        """Lọc các hành động hợp lệ, khóa đổi làn liên tiếp khi xe đang chuyển làn dở."""
        return DQNAgent.available_actions(info or {})

    def reset(self, *, seed: int | None = None) -> None:
        """Xóa quỹ đạo episode cũ và đặt lại hạt giống ngẫu nhiên nếu có."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.trajectory.clear()
        self.last_state = None
        self.last_available = list(range(self.action_dim))

    def _masked_logits(self, logits: torch.Tensor, available: list[int]) -> torch.Tensor:
        """Che các hành động không khả dụng bằng -1e9 trước khi qua Softmax."""
        mask = torch.full_like(logits, -1e9)
        for a in available:
            if 0 <= int(a) < self.action_dim:
                mask[..., int(a)] = 0.0
        return logits + mask

    def act(self, observation: np.ndarray, info: dict | None = None) -> int:
        """Chọn hành động theo phân phối pi(a | s, theta).

        - Khi suy luận (deterministic=True): chọn hành động có xác suất cao nhất.
        - Khi huấn luyện (deterministic=False): lấy mẫu ngẫu nhiên theo xác suất Softmax.
        """
        actions = self.available_actions(info)
        state_vec = self.extract_state(observation, info)
        self.last_state = state_vec
        self.last_available = actions

        self.policy_net.eval()
        with torch.no_grad():
            state_t = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
            logits = self.policy_net.forward_logits(state_t).squeeze(0)
            masked = self._masked_logits(logits, actions)
            probs = torch.softmax(masked, dim=-1)

            if self.deterministic:
                best_idx = max(actions, key=lambda a: float(probs[a].item()))
                return int(best_idx)

            dist = Categorical(probs=probs)
            action = int(dist.sample().item())
            return action

    def observe(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool,
        info: dict | None = None,
        next_info: dict | None = None,
    ) -> None:
        """Ghi nhận bước chuyển (S_t, A_t, R_{t+1}) vào quỹ đạo của episode hiện tại."""
        state_vec = self.last_state if self.last_state is not None else self.extract_state(observation, info)
        avail = self.last_available if self.last_state is not None else self.available_actions(info)
        self.trajectory.append((state_vec.copy(), list(avail), int(action), float(reward)))
        self.training_steps += 1

    @staticmethod
    def compute_returns(rewards: list[float], gamma: float) -> np.ndarray:
        """Tính tổng phần thưởng chiết khấu Monte Carlo: G_t = R_{t+1} + gamma * G_{t+1}."""
        returns = np.zeros(len(rewards), dtype=np.float32)
        g = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            g = float(rewards[t]) + gamma * g
            returns[t] = g
        return returns

    def finish_episode(self) -> None:
        """Đóng gói quỹ đạo của episode vừa xong vào hàng đợi batch để chuẩn bị cập nhật."""
        if self.trajectory:
            self.pending_episodes.append(list(self.trajectory))
            self.trajectory.clear()

    def learn_batch(self) -> float | None:
        """Cập nhật tham số theta theo REINFORCE (Monte-Carlo Policy-Gradient với Baseline b)."""
        if self.trajectory:
            self.finish_episode()
        if not self.pending_episodes:
            return None

        all_states: list[np.ndarray] = []
        all_avails: list[list[int]] = []
        all_actions: list[int] = []
        all_returns: list[np.ndarray] = []
        ep_first_returns: list[float] = []

        for ep_traj in self.pending_episodes:
            ep_rewards = [step[3] for step in ep_traj]
            ep_ret = self.compute_returns(ep_rewards, self.gamma)
            all_states.extend(step[0] for step in ep_traj)
            all_avails.extend(step[1] for step in ep_traj)
            all_actions.extend(step[2] for step in ep_traj)
            all_returns.append(ep_ret)
            ep_first_returns.append(float(ep_ret[0]))

        returns_np = np.concatenate(all_returns).astype(np.float32)
        returns_t = torch.from_numpy(returns_np).to(self.device)
        states_t = torch.from_numpy(np.stack(all_states).astype(np.float32)).to(self.device)
        actions_t = torch.from_numpy(np.array(all_actions, dtype=np.int64)).to(self.device)

        if self.use_baseline:
            self.value_net.train()
            predicted_values = self.value_net(states_t)
            advantages_t = (returns_t - predicted_values.detach())
            value_loss = nn.functional.mse_loss(predicted_values, returns_t)
            self.value_optimizer.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(self.value_net.parameters(), max_norm=2.0)
            self.value_optimizer.step()
        else:
            advantages_t = returns_t

        self.policy_net.train()
        logits = self.policy_net.forward_logits(states_t)

        mask = torch.full_like(logits, -1e9)
        for row_idx, avail in enumerate(all_avails):
            for a in avail:
                if 0 <= int(a) < self.action_dim:
                    mask[row_idx, int(a)] = 0.0
        masked_logits = logits + mask

        dist = Categorical(logits=masked_logits)
        log_probs = dist.log_prob(actions_t)
        entropy = dist.entropy().mean()

        # Policy Gradient Ascent -> Gradient Descent trên -(A_t * ln pi)
        policy_loss = -(log_probs * advantages_t).mean()
        loss = policy_loss - self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=2.0)
        self.optimizer.step()

        num_eps = len(self.pending_episodes)
        self.pending_episodes.clear()
        self.training_episodes += num_eps
        return float(loss.item())

    def learn_episode(self) -> float | None:
        """Cập nhật tham số theta ngay sau 1 episode."""
        return self.learn_batch()

    def save(self, path: Path | str = DEFAULT_MODEL, *, metadata: dict | None = None) -> None:
        """Lưu trọng số mạng chính sách và siêu tham số ra file .pth."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "policy_net_state_dict": self.policy_net.state_dict(),
            "value_net_state_dict": self.value_net.state_dict(),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dims": self.hidden_dims,
            "lr": self.lr,
            "value_lr": self.value_lr,
            "gamma": self.gamma,
            "entropy_coef": self.entropy_coef,
            "training_steps": self.training_steps,
            "training_episodes": self.training_episodes,
            "metadata": json.dumps(
                {"algorithm": "reinforce_monte_carlo", **(metadata or {})},
                ensure_ascii=False,
            ),
        }
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: Path | str = DEFAULT_MODEL,
        device: str | None = None,
        *,
        deterministic: bool = True,
    ) -> "ReinforceAgent":
        """Nạp lại mô hình REINFORCE đã huấn luyện từ file .pth."""
        target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(Path(path), map_location=target_device, weights_only=False)

        agent = cls(
            state_dim=int(checkpoint.get("state_dim", DEFAULT_STATE_DIM)),
            action_dim=int(checkpoint.get("action_dim", 5)),
            hidden_dims=list(checkpoint.get("hidden_dims", [128, 128])),
            lr=float(checkpoint.get("lr", 3e-4)),
            value_lr=float(checkpoint.get("value_lr", 1e-3)),
            gamma=float(checkpoint.get("gamma", 0.96)),
            entropy_coef=float(checkpoint.get("entropy_coef", 0.005)),
            deterministic=deterministic,
            device=target_device,
        )
        agent.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        agent.policy_net.eval()
        if "value_net_state_dict" in checkpoint:
            agent.value_net.load_state_dict(checkpoint["value_net_state_dict"])
            agent.value_net.eval()
        agent.training_steps = int(checkpoint.get("training_steps", 0))
        agent.training_episodes = int(checkpoint.get("training_episodes", 0))
        raw_meta = checkpoint.get("metadata", "{}")
        agent.metadata = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
        return agent
