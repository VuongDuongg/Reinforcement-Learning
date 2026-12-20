"""REINFORCE (Monte-Carlo Policy-Gradient Control) bằng PyTorch cho xe tự hành né vật cản.

Mã giả chuẩn (Sutton & Barto):
  [Dòng 1] Đầu vào: chính sách khả vi pi(a | s, theta)
  [Dòng 2] Tham số: tốc độ học alpha > 0 (lr), hệ số chiết khấu gamma
  [Dòng 3] Khởi tạo tham số chính sách theta
  [Dòng 4] Lặp qua từng tập (episode):
  [Dòng 5]   Chạy hết 1 tập S_0, A_0, R_1, ..., S_{T-1}, A_{T-1}, R_T theo pi(. | ., theta)
  [Dòng 6]   Duyệt từng bước t = 0, 1, ..., T - 1:
  [Dòng 7]     G_t <- sum_{k=t+1}^{T} gamma^(k-t-1) * R_k = R_{t+1} + gamma * G_{t+1}
  [Dòng 8]     theta <- theta + alpha * (G_t - V(S_t)) * grad(ln pi(A_t | S_t, theta))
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


def _build_mlp(
    input_dim: int,
    hidden_dims: list[int],
    output_dim: int,
    *,
    output_gain: float = 1.0,
) -> nn.Sequential:
    """Dựng mạng nơ-ron nhiều lớp (Linear + ReLU) và khởi tạo trọng số ban đầu."""
    layers: list[nn.Module] = []
    prev_dim = int(input_dim)
    for h_dim in hidden_dims:
        linear = nn.Linear(prev_dim, int(h_dim))
        # Khởi tạo ngẫu nhiên nhỏ (thay cho toàn 0) để các nơ-ron phân biệt được đặc trưng
        nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
        nn.init.constant_(linear.bias, 0.0)
        layers.append(linear)
        layers.append(nn.ReLU())
        prev_dim = int(h_dim)

    out_linear = nn.Linear(prev_dim, int(output_dim))
    nn.init.xavier_normal_(out_linear.weight, gain=output_gain)
    nn.init.constant_(out_linear.bias, 0.0)
    layers.append(out_linear)
    return nn.Sequential(*layers)


class PolicyNetwork(nn.Module):
    """[Mã giả - Dòng 1 & 3] Mạng nơ-ron tham số hóa chính sách khả vi pi(a | s, theta)."""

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

        # [Mã giả - Dòng 3] Tạo các lớp Linear chứa tham số theta và gán giá trị khởi tạo ban đầu
        self.net = _build_mlp(self.input_dim, self.hidden_dims, self.output_dim, output_gain=0.1)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về 5 điểm số thô (logits) trước khi qua Softmax."""
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[Mã giả - Dòng 1] Trả về xác suất chọn 5 hành động pi(a | s, theta) qua Softmax."""
        return torch.softmax(self.net(x), dim=-1)


class ValueNetwork(nn.Module):
    """Mạng giá trị trạng thái V(s, phi) làm Baseline giảm phương sai cho REINFORCE."""

    def __init__(self, input_dim: int = DEFAULT_STATE_DIM, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]
        self.net = _build_mlp(int(input_dim), hidden_dims, 1, output_gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Ước lượng tổng thưởng kỳ vọng V(s) tại trạng thái hiện tại."""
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

        # [Mã giả - Dòng 2] Siêu tham số: tốc độ học alpha (lr) và hệ số chiết khấu gamma
        self.lr = float(lr)
        self.value_lr = float(value_lr)
        self.gamma = float(gamma)
        self.entropy_coef = float(entropy_coef)
        self.use_baseline = bool(use_baseline)
        self.deterministic = bool(deterministic)
        self.epsilon = 0.0  # Giữ tương thích giao diện chung khi đánh giá

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        # [Mã giả - Dòng 1, 2, 3] Khởi tạo mạng chính sách pi(a|s, theta), mạng baseline V(s) và bộ tối ưu Adam
        self.policy_net = PolicyNetwork(self.state_dim, self.hidden_dims, self.action_dim).to(self.device)
        self.value_net = ValueNetwork(self.state_dim, self.hidden_dims).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=self.value_lr)

        # Bộ nhớ quỹ đạo của 1 tập (trajectory) và hàng đợi nhiều tập (pending_episodes)
        self.trajectory: list[tuple[np.ndarray, list[int], int, float]] = []
        self.pending_episodes: list[list[tuple[np.ndarray, list[int], int, float]]] = []
        self.last_state: np.ndarray | None = None
        self.last_available: list[int] = list(range(self.action_dim))
        self.training_steps = 0
        self.training_episodes = 0
        self.metadata: dict = {}

    def extract_state(self, observation: np.ndarray, info: dict | None = None) -> np.ndarray:
        """Trích xuất véc-tơ trạng thái 68 chiều (50 ma trận xe + 18 cảm biến làn đường)."""
        return DQNAgent.extract_state(self, observation, info)

    @staticmethod
    def available_actions(info: dict | None) -> list[int]:
        """Lọc danh sách hành động hợp lệ, khóa đổi làn liên tiếp khi xe đang chuyển làn."""
        return DQNAgent.available_actions(info or {})

    def reset(self, *, seed: int | None = None) -> None:
        """Xóa quỹ đạo tập cũ để chuẩn bị chạy tập mới."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.trajectory.clear()
        self.last_state = None
        self.last_available = list(range(self.action_dim))

    def _masked_logits(
        self,
        logits: torch.Tensor,
        available: list[int] | list[list[int]],
    ) -> torch.Tensor:
        """Che các hành động bị khóa bằng -1e9 để xác suất sau Softmax bằng 0."""
        mask = torch.full_like(logits, -1e9)
        if logits.ndim == 1:
            for a in available:
                if 0 <= int(a) < self.action_dim:
                    mask[int(a)] = 0.0
        else:
            for row_idx, row_avail in enumerate(available):
                for a in row_avail:
                    if 0 <= int(a) < self.action_dim:
                        mask[row_idx, int(a)] = 0.0
        return logits + mask

    def act(self, observation: np.ndarray, info: dict | None = None) -> int:
        """[Mã giả - Dòng 5] Chọn hành động A_t dựa trên phân phối pi(. | S_t, theta).

        - Lúc chạy thật (deterministic=True): chọn hành động có xác suất cao nhất.
        - Lúc huấn luyện (deterministic=False): lấy mẫu ngẫu nhiên theo xác suất Softmax.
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
                best_action = max(actions, key=lambda a: float(probs[a].item()))
                return int(best_action)

            dist = Categorical(probs=probs)
            return int(dist.sample().item())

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
        """[Mã giả - Dòng 5] Ghi nhận bước (S_t, A_t, R_{t+1}) vào nhật ký quỹ đạo tập hiện tại."""
        state_vec = self.last_state if self.last_state is not None else self.extract_state(observation, info)
        avail = self.last_available if self.last_state is not None else self.available_actions(info)
        self.trajectory.append((state_vec.copy(), list(avail), int(action), float(reward)))
        self.training_steps += 1

    @staticmethod
    def compute_returns(rewards: list[float], gamma: float) -> np.ndarray:
        """[Mã giả - Dòng 6 & 7] Tính tổng thưởng chiết khấu ngược về cuối tập: G_t = R_{t+1} + gamma * G_{t+1}."""
        returns = np.zeros(len(rewards), dtype=np.float32)
        g = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            g = float(rewards[t]) + gamma * g
            returns[t] = g
        return returns

    def finish_episode(self) -> None:
        """Đóng gói quỹ đạo của tập vừa kết thúc vào hàng đợi chờ cập nhật."""
        if self.trajectory:
            self.pending_episodes.append(list(self.trajectory))
            self.trajectory.clear()

    def _collect_batch_tensors(self) -> tuple[torch.Tensor, list[list[int]], torch.Tensor, torch.Tensor]:
        """[Mã giả - Dòng 6 & 7] Tính G_t cho từng tập trong batch và gom thành các Tensor."""
        all_states: list[np.ndarray] = []
        all_avails: list[list[int]] = []
        all_actions: list[int] = []
        all_returns: list[np.ndarray] = []

        for ep_traj in self.pending_episodes:
            ep_rewards = [step[3] for step in ep_traj]
            ep_returns = self.compute_returns(ep_rewards, self.gamma)
            all_states.extend(step[0] for step in ep_traj)
            all_avails.extend(step[1] for step in ep_traj)
            all_actions.extend(step[2] for step in ep_traj)
            all_returns.append(ep_returns)

        returns_np = np.concatenate(all_returns).astype(np.float32)
        states_t = torch.from_numpy(np.stack(all_states).astype(np.float32)).to(self.device)
        actions_t = torch.from_numpy(np.array(all_actions, dtype=np.int64)).to(self.device)
        returns_t = torch.from_numpy(returns_np).to(self.device)
        return states_t, all_avails, actions_t, returns_t

    def _compute_advantages(self, states_t: torch.Tensor, returns_t: torch.Tensor) -> torch.Tensor:
        """Cập nhật Baseline V(S_t) và tính lợi thế A_t = G_t - V(S_t) để giảm phương sai."""
        if not self.use_baseline:
            return returns_t

        self.value_net.train()
        predicted_values = self.value_net(states_t)
        advantages_t = returns_t - predicted_values.detach()

        value_loss = nn.functional.mse_loss(predicted_values, returns_t)
        self.value_optimizer.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.value_net.parameters(), max_norm=2.0)
        self.value_optimizer.step()
        return advantages_t

    def _update_policy(
        self,
        states_t: torch.Tensor,
        all_avails: list[list[int]],
        actions_t: torch.Tensor,
        advantages_t: torch.Tensor,
    ) -> float:
        """[Mã giả - Dòng 8] Cập nhật tham số theta theo Policy Gradient:

        theta <- theta + alpha * (G_t - V(S_t)) * grad(ln pi(A_t | S_t, theta))
        """
        self.policy_net.train()
        logits = self.policy_net.forward_logits(states_t)
        masked_logits = self._masked_logits(logits, all_avails)

        dist = Categorical(logits=masked_logits)
        log_probs = dist.log_prob(actions_t)  # ln pi(A_t | S_t, theta)
        entropy = dist.entropy().mean()

        # PyTorch tối thiểu hóa hàm loss (trừ gradient), nên đặt dấu trừ để thành cộng (+) như mã giả
        policy_loss = -(log_probs * advantages_t).mean()
        loss = policy_loss - self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()  # Tính đạo hàm theo theta
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=2.0)
        self.optimizer.step()  # Thực hiện cập nhật theta
        return float(loss.item())

    def learn_batch(self) -> float | None:
        """[Mã giả - Dòng 6, 7, 8] Thực hiện một bước học Monte-Carlo Policy-Gradient trên batch."""
        if self.trajectory:
            self.finish_episode()
        if not self.pending_episodes:
            return None

        states_t, all_avails, actions_t, returns_t = self._collect_batch_tensors()
        advantages_t = self._compute_advantages(states_t, returns_t)
        loss_value = self._update_policy(states_t, all_avails, actions_t, advantages_t)

        num_eps = len(self.pending_episodes)
        self.pending_episodes.clear()
        self.training_episodes += num_eps
        return loss_value

    def learn_episode(self) -> float | None:
        """Cập nhật tham số theta ngay sau 1 tập chạy."""
        return self.learn_batch()

    def save(self, path: Path | str = DEFAULT_MODEL, *, metadata: dict | None = None) -> None:
        """Lưu trọng số theta (policy_net), baseline V(s) và siêu tham số ra tệp .pth."""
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
        """Nạp lại mô hình REINFORCE đã huấn luyện từ tệp .pth."""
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
