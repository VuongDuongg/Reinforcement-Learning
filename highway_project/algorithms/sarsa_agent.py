"""Episodic Semi-gradient SARSA (PyTorch) — Ngô Tuấn Anh (2351170570)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "sarsa_model.pth"
STATE_DIM = 22
ACTION_DIM = 5


# [Mã giả 1]: Input: a differentiable action-value function parameterization q̂: S × A × R^d → R
class SarsaNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int = STATE_DIM,
        hidden_dims: list[int] | None = None,
        output_dim: int = ACTION_DIM,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 64]

        layers: list[nn.Module] = []
        prev_dim = input_dim
        # [Mã giả 3]: Initialize value-function weights w ∈ R^d arbitrarily
        for h_dim in hidden_dims:
            linear = nn.Linear(prev_dim, h_dim)
            nn.init.kaiming_uniform_(linear.weight, nonlinearity="relu")
            nn.init.constant_(linear.bias, 0.0)
            layers.append(linear)
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim

        out_layer = nn.Linear(prev_dim, output_dim)
        nn.init.uniform_(out_layer.weight, -0.01, 0.01)
        nn.init.constant_(out_layer.bias, 0.0)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SarsaAgent:
    label = "Semi-gradient SARSA (PyTorch) · Ngô Tuấn Anh"

    def __init__(
        self,
        *,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dims: list[int] | None = None,
        seed: int = 42,
        epsilon: float = 0.0,
        learning_rate: float = 0.002,
        gamma: float = 0.94,
        grad_clip: float = 5.0,
        device: str | None = None,
    ):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = list(hidden_dims) if hidden_dims is not None else [64, 64]
        # [Mã giả 2]: Algorithm parameters: step size α > 0, small ε > 0 (và γ)
        self.epsilon = float(epsilon)
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.grad_clip = float(grad_clip)

        self.device = torch.device(device or "cpu")
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        # [Mã giả 3]: Initialize value-function weights w ∈ R^d arbitrarily
        self.q_net = SarsaNetwork(self.state_dim, self.hidden_dims, self.action_dim).to(self.device)
        self.optimizer = torch.optim.SGD(self.q_net.parameters(), lr=self.learning_rate)

        self.last_state: np.ndarray | None = None
        self.last_q_mean: float = 0.0
        self.training_steps: int = 0
        self.metadata: dict = {}

    def set_learning_rate(self, lr: float) -> None:
        self.learning_rate = float(lr)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    # [Mã giả 1]: Biểu diễn trạng thái S ∈ R^22 làm đầu vào cho hàm q̂(S, ·, w)
    @staticmethod
    def extract_state(info: dict) -> np.ndarray:
        sensor = info["sensors"]
        lane = int(sensor["lane"])
        lanes_count = int(sensor.get("lanes_count", len(sensor["front_gap"])))
        speed = float(sensor["speed"])
        changing = 1.0 if sensor.get("changing", False) else 0.0

        front_gap = sensor["front_gap"]
        rear_gap = sensor["rear_gap"]
        front_closing = sensor["front_closing"]
        rear_closing = sensor["rear_closing"]

        def side_features(lane_id: int) -> list[float]:
            if not 0 <= lane_id < lanes_count:
                return [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
            fg = float(front_gap[lane_id])
            rg = float(rear_gap[lane_id])
            fc = float(front_closing[lane_id])
            rc = float(rear_closing[lane_id])
            f_ttc = fg / max(fc, 0.01) if fc > 0.05 else 99.0
            r_ttc = rg / max(rc, 0.01) if rc > 0.05 else 99.0
            ttc_risk = min(1.0, 2.5 / max(min(f_ttc, r_ttc), 0.1)) if min(f_ttc, r_ttc) < 25.0 else 0.0
            safe = 1.0 if (fg > 25.0 and rg > 15.0 and f_ttc > 2.8 and r_ttc > 2.5) else 0.0
            return [
                1.0,
                min(fg, 180.0) / 180.0,
                float(np.exp(-fg / 35.0)),
                float(np.exp(-rg / 25.0)),
                float(ttc_risk),
                safe,
            ]

        curr_fg = float(front_gap[lane]) if 0 <= lane < lanes_count else 0.0
        curr_fc = float(front_closing[lane]) if 0 <= lane < lanes_count else 0.0
        curr_ttc = curr_fg / max(curr_fc, 0.01) if curr_fc > 0.05 else 99.0
        curr_ttc_risk = min(1.0, 3.0 / max(curr_ttc, 0.1)) if curr_ttc < 30.0 else 0.0

        lane_pos_norm = lane / max(1.0, float(lanes_count - 1))
        speed_norm = float(np.clip(speed / 30.0, 0.0, 1.2))
        low_speed = 1.0 if speed < 12.0 else 0.0
        high_speed = 1.0 if speed >= 26.0 else 0.0

        ego_feats = [lane_pos_norm, speed_norm, low_speed, high_speed, changing]
        left_feats = side_features(lane - 1)
        curr_feats = [
            min(curr_fg, 180.0) / 180.0,
            float(np.exp(-curr_fg / 35.0)),
            float(np.exp(-curr_fg / 12.0)),
            float(curr_ttc_risk),
            float(np.clip(curr_fc / 30.0, -1.0, 1.0)),
        ]
        right_feats = side_features(lane + 1)

        return np.array(ego_feats + left_feats + curr_feats + right_feats, dtype=np.float32)

    state = extract_state

    @staticmethod
    def available(info: dict) -> list[int]:
        actions = list(info["available_actions"])
        if info["sensors"]["changing"]:
            actions = [a for a in actions if a not in (0, 2)]
        return actions if actions else [1]

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.last_state = None

    def q_values(self, state: np.ndarray) -> np.ndarray:
        self.q_net.eval()
        with torch.no_grad():
            s_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(self.device)
            values = self.q_net(s_t).squeeze(0).cpu().numpy()
        self.last_q_mean = float(np.mean(values))
        return values

    # [Mã giả 5 & 11]: Choose A / A' as a function of q̂(S, ·, w) (e.g., ε-greedy)
    def choose_action(self, state: np.ndarray, valid_actions: list[int]) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_actions))
        q_vals = self.q_values(state)
        preference = [a for a in (1, 3, 4, 0, 2) if a in valid_actions]
        return int(max(preference, key=lambda a: float(q_vals[a])))

    def act(self, observation: np.ndarray, info: dict) -> int:
        state = self.extract_state(info)
        self.last_state = state
        return self.choose_action(state, self.available(info))

    # [Mã giả 9 & 12]: Cập nhật trọng số w theo Semi-gradient SARSA
    def learn(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray | None = None,
        next_action: int | None = None,
        *,
        terminated: bool,
    ) -> float:
        self.q_net.train()
        s_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(self.device)
        q_sa = self.q_net(s_t)[0, int(action)]

        with torch.no_grad():
            if terminated:
                # [Mã giả 9]: If S' is terminal ⇒ w ← w + α [R - q̂(S, A, w)] ∇q̂(S, A, w)
                td_target = torch.tensor(float(reward), dtype=torch.float32, device=self.device)
            else:
                if next_state is None or next_action is None:
                    raise ValueError("Cần truyền next_state và next_action khi terminated=False.")
                # [Mã giả 12]: w ← w + α [R + γ q̂(S', A', w) - q̂(S, A, w)] ∇q̂(S, A, w)
                ns_t = torch.from_numpy(np.asarray(next_state, dtype=np.float32)).unsqueeze(0).to(self.device)
                q_next = self.q_net(ns_t)[0, int(next_action)]
                td_target = float(reward) + self.gamma * q_next

        td_error = float((td_target - q_sa).item())
        loss = 0.5 * (td_target - q_sa).pow(2)

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=self.grad_clip)
        self.optimizer.step()

        self.training_steps += 1
        return td_error

    def save(self, path: str | Path = DEFAULT_MODEL, *, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "algorithm": "semi_gradient_sarsa_pytorch",
            "author": "Ngo Tuan Anh (2351170570)",
            "schema": 2,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dims": self.hidden_dims,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "grad_clip": self.grad_clip,
            "training_steps": self.training_steps,
            **(metadata or {}),
        }
        torch.save(
            {
                "model_state_dict": self.q_net.state_dict(),
                "training_steps": self.training_steps,
                "metadata": json.dumps(meta),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL, device: str = "cpu") -> SarsaAgent:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        metadata = json.loads(str(checkpoint.get("metadata", "{}")))
        agent = cls(
            state_dim=int(metadata.get("state_dim", STATE_DIM)),
            action_dim=int(metadata.get("action_dim", ACTION_DIM)),
            hidden_dims=list(metadata.get("hidden_dims", [64, 64])),
            learning_rate=float(metadata.get("learning_rate", 0.002)),
            gamma=float(metadata.get("gamma", 0.94)),
            grad_clip=float(metadata.get("grad_clip", 5.0)),
            device=device,
        )
        agent.q_net.load_state_dict(checkpoint["model_state_dict"])
        agent.training_steps = int(checkpoint.get("training_steps", metadata.get("training_steps", 0)))
        agent.metadata = metadata
        agent.q_net.eval()
        return agent


SemiGradientSarsaAgent = SarsaAgent
