
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "dqn_model.pth"  # Đường dẫn mặc định lưu trọng số DQN
DEFAULT_STATE_DIM = 68  # 18 đặc trưng cảm biến radar + 50 đặc trưng ma trận động học (10 xe x 5)


class QNetwork(nn.Module):
    """Mạng nơ-ron xấp xỉ hàm giá trị hành động Q(s, a; theta)."""

    def __init__(
        self,
        input_dim: int = DEFAULT_STATE_DIM,
        hidden_dims: list[int] | None = None,
        output_dim: int = 5,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]  # 2 tầng ẩn 128 nơ-ron

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            linear = nn.Linear(prev_dim, h_dim)
            # Khởi tạo Kaiming Normal phù hợp với hàm kích hoạt ReLU để tránh triệt tiêu/bùng nổ gradient
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.constant_(linear.bias, 0.0)
            layers.append(linear)
            layers.append(nn.ReLU())
            prev_dim = h_dim

        # Tầng đầu ra tuyến tính (không ReLU) xuất 5 giá trị Q tương ứng 5 hành động rời rạc
        out_linear = nn.Linear(prev_dim, output_dim)
        nn.init.xavier_normal_(out_linear.weight)
        nn.init.constant_(out_linear.bias, 0.0)
        layers.append(out_linear)

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Bộ nhớ lưu trữ kinh nghiệm tái nghiệm (Experience Replay)."""

    def __init__(
        self,
        capacity: int = 50000,
        state_dim: int = DEFAULT_STATE_DIM,
        reward_clip: float | None = None,
        seed: int = 42,
    ):
        self.capacity = int(capacity)
        self.state_dim = state_dim
        self.reward_clip = reward_clip
        self.rng = np.random.default_rng(seed)

        # Cấp phát sẵn mảng NumPy liền vùng (circular buffer) để ghi/lấy mẫu O(1)
        self.states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.terminateds = np.zeros((self.capacity, 1), dtype=np.float32)
        self.size = 0  # Số lượng mẫu hợp lệ hiện có
        self.ptr = 0   # Con trỏ vòng tròn ghi đè mẫu cũ nhất khi buffer đầy

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
        truncated: bool = False,
    ) -> None:
        state_flat = np.asarray(state, dtype=np.float32).reshape(-1)
        next_state_flat = np.asarray(next_state, dtype=np.float32).reshape(-1)

        self.states[self.ptr].fill(0.0)
        self.next_states[self.ptr].fill(0.0)
        dim = min(len(state_flat), self.state_dim)
        self.states[self.ptr, :dim] = state_flat[:dim]
        next_dim = min(len(next_state_flat), self.state_dim)
        self.next_states[self.ptr, :next_dim] = next_state_flat[:next_dim]

        self.actions[self.ptr] = int(action)
        r = float(reward)
        if self.reward_clip is not None and self.reward_clip > 0:
            r = float(np.clip(r, -self.reward_clip, self.reward_clip))
        self.rewards[self.ptr] = r

        # Nếu chỉ hết giờ (truncated) chứ không va chạm/đích thì vẫn bootstrap
        self.terminateds[self.ptr] = 1.0 if (terminated and not truncated) else 0.0

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Lấy mẫu ngẫu nhiên để phá vỡ tương quan chuỗi thời gian giữa các bước liên tiếp
        replace = self.size < batch_size
        indices = self.rng.choice(self.size, size=batch_size, replace=replace)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.terminateds[indices],
        )

    def __len__(self) -> int:
        return self.size


class DQNAgent:
    """Tác nhân Deep Q-Network gốc (DQN 2013 - mạng đơn, không Target Network)."""

    label = "DQN 2013 (PyTorch) · mạng đơn + Experience Replay"

    def __init__(
        self,
        *,
        state_dim: int = DEFAULT_STATE_DIM,
        action_dim: int = 5,
        hidden_dims: list[int] | None = None,
        lr: float = 5e-4,
        gamma: float = 0.98,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        buffer_size: int = 50000,
        batch_size: int = 64,
        learn_freq: int = 1,
        min_buffer_size: int | None = None,
        reward_clip: float | None = None,
        use_safety_shield: bool = True,
        target_update_freq: int | None = None,  # Giữ tương thích ngược, không dùng ở DQN 2013
        device: str | None = None,
        seed: int = 42,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.learn_freq = max(1, int(learn_freq))
        self.min_buffer_size = (
            max(batch_size, int(min_buffer_size))
            if min_buffer_size is not None
            else batch_size
        )
        self.reward_clip = reward_clip
        self.use_safety_shield = bool(use_safety_shield)
        self.target_update_freq = target_update_freq

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        # DQN 2013: chỉ dùng duy nhất một mạng Q-network và MSELoss
        self.q_net = QNetwork(state_dim, hidden_dims, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.buffer = ReplayBuffer(
            capacity=buffer_size,
            state_dim=state_dim,
            reward_clip=reward_clip,
            seed=seed,
        )

        self.env_steps = 0
        self.training_steps = 0
        self.last_state: np.ndarray | None = None
        self.last_q_mean: float = 0.0
        self.metadata: dict = {}

    def extract_state(self, observation: np.ndarray, info: dict | None = None) -> np.ndarray:
        """Trích xuất vector trạng thái không gian và radar (68 chiều)."""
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
                # Kịch bản 3 làn chuẩn: chuẩn hóa trực tiếp 3 làn (khoảng cách / 180m, tốc độ tiếp cận / 30 m/s)
                fg = np.array(raw_fg[:3], dtype=np.float32) / 180.0
                rg = np.array(raw_rg[:3], dtype=np.float32) / 180.0
                fc = np.array(raw_fc[:3], dtype=np.float32) / 30.0
                rc = np.array(raw_rc[:3], dtype=np.float32) / 30.0
                lane_norm = lane / 2.0
            else:
                # Chiếu ego-centric 3 kênh: [Làn trái, Làn hiện tại, Làn phải] để chạy được trên mọi số làn (2..6)
                # Làn biên không tồn tại được đánh dấu 0.0 (bị chặn) thay vì 180.0 (trống)
                if lane > 0 and lane - 1 < len(raw_fg):
                    c0_fg, c0_rg = raw_fg[lane - 1], raw_rg[lane - 1]
                    c0_fc, c0_rc = raw_fc[lane - 1], raw_rc[lane - 1]
                else:
                    c0_fg, c0_rg, c0_fc, c0_rc = 0.0, 0.0, 0.0, 0.0

                if 0 <= lane < len(raw_fg):
                    c1_fg, c1_rg = raw_fg[lane], raw_rg[lane]
                    c1_fc, c1_rc = raw_fc[lane], raw_rc[lane]
                else:
                    c1_fg, c1_rg, c1_fc, c1_rc = 0.0, 0.0, 0.0, 0.0

                if lane < lanes_count - 1 and lane + 1 < len(raw_fg):
                    c2_fg, c2_rg = raw_fg[lane + 1], raw_rg[lane + 1]
                    c2_fc, c2_rc = raw_fc[lane + 1], raw_rc[lane + 1]
                else:
                    c2_fg, c2_rg, c2_fc, c2_rc = 0.0, 0.0, 0.0, 0.0

                fg = np.array([c0_fg, c1_fg, c2_fg], dtype=np.float32) / 180.0
                rg = np.array([c0_rg, c1_rg, c2_rg], dtype=np.float32) / 180.0
                fc = np.array([c0_fc, c1_fc, c2_fc], dtype=np.float32) / 30.0
                rc = np.array([c0_rc, c1_rc, c2_rc], dtype=np.float32) / 30.0
                lane_norm = lane / max(1.0, float(lanes_count - 1))

            # Thời gian dự kiến va chạm (TTC): báo động nguy hiểm nếu xe trước < 40m hoặc TTC < 2.5 giây
            front_dist = raw_fg[lane] if 0 <= lane < len(raw_fg) else 180.0
            front_closing = raw_fc[lane] if 0 <= lane < len(raw_fc) else 0.0
            ttc = front_dist / max(front_closing, 0.01)
            danger = 1.0 if (front_dist < 40.0 or ttc < 2.5) else 0.0

            left_clear = 1.0 if sensors.get("left_clear", False) else 0.0
            right_clear = 1.0 if sensors.get("right_clear", False) else 0.0

            # Ghép 18 đặc trưng cảm biến + 50 đặc trưng kinematics thành vector 68 chiều
            sensors_vec = np.array(
                [
                    lane_norm,
                    speed / 30.0,
                    changing,
                    *fg,
                    *rg,
                    *fc,
                    *rc,
                    danger,
                    left_clear,
                    right_clear,
                ],
                dtype=np.float32,
            )

        return np.concatenate([sensors_vec, obs_flat[:50]], dtype=np.float32)

    @staticmethod
    def available_actions(info: dict) -> list[int]:
        actions = list(info.get("available_actions", range(5)))
        # Đợi hoàn tất chuyển làn rồi mới cho yêu cầu đổi làn tiếp
        sensors = info.get("sensors")
        if sensors and sensors.get("changing"):
            actions = [a for a in actions if a not in (0, 2)]
        return actions if actions else [1]

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.last_state = None

    def _apply_safety_shield(self, masked_q: dict[int, float], sensors: dict) -> dict[int, float]:
        """Chuẩn hóa điểm Q trước khi áp dụng lớp an toàn để tránh Q-value phình to phá vỡ luật."""
        # Chuẩn hóa Z-score đưa các giá trị Q về cùng thang đo (mean=0, std>=1)
        vals = np.array(list(masked_q.values()), dtype=np.float64)
        mean_v = float(vals.mean())
        std_v = float(vals.std())
        scale = max(std_v, 1.0)
        adj_q = {a: (v - mean_v) / scale for a, v in masked_q.items()}

        lane = int(sensors.get("lane", 1))
        lanes_count = int(sensors.get("lanes_count", 3))
        speed = float(sensors.get("speed", 20.0))
        is_changing = bool(sensors.get("changing", False))
        target_lane = int(sensors.get("target_lane", lane))

        raw_fg = list(sensors.get("front_gap", [180.0] * lanes_count))
        raw_rg = list(sensors.get("rear_gap", [180.0] * lanes_count))
        raw_fc = list(sensors.get("front_closing", [0.0] * lanes_count))

        # Nếu đang đổi làn thì kiểm tra nguy hiểm trên làn đích, ngược lại kiểm tra làn hiện tại
        check_lane = target_lane if is_changing else lane
        fg = raw_fg[check_lane] if 0 <= check_lane < len(raw_fg) else 180.0
        closing = raw_fc[check_lane] if 0 <= check_lane < len(raw_fc) else 0.0
        is_danger = fg < 42.0 or (closing > 0.1 and fg / closing < 2.5)
        is_emergency = fg < 28.0 or (closing > 1.0 and fg / closing < 1.8)

        def _adjust_side_lane(action_id: int, side_lane: int) -> None:
            if action_id not in adj_q or not (0 <= side_lane < lanes_count):
                return
            side_fg = raw_fg[side_lane] if side_lane < len(raw_fg) else 180.0
            side_rg = raw_rg[side_lane] if side_lane < len(raw_rg) else 180.0
            side_fc = raw_fc[side_lane] if side_lane < len(raw_fc) else 0.0

            if is_emergency:
                # Khẩn cấp sắp đâm ở làn hiện tại: cho phép lách nếu làn bên cạnh trống hơn rõ rệt và an toàn
                if side_fg > max(15.0, fg + 8.0) and side_rg >= 12.0 and side_fc <= 2.5:
                    adj_q[action_id] += 28.0
                    return
                if side_fg < 25.0 or side_rg < 10.0:
                    adj_q[action_id] -= 60.0
                return

            if not is_changing and is_danger and side_fg > 28.0 and side_rg > 15.0:
                adj_q[action_id] += 25.0
            if side_fg < 32.0 or side_rg < 12.0:
                adj_q[action_id] -= 60.0

        if is_changing:
            # Đang chuyển làn: ưu tiên giữ làn (1) để hoàn tất quỹ đạo, cấm phanh gấp (4)
            if 1 in adj_q:
                adj_q[1] += 15.0
            if 4 in adj_q:
                adj_q[4] -= 30.0
            if speed < 20.0 and not is_emergency and 3 in adj_q:
                adj_q[3] += 10.0
        else:
            if is_danger:
                # Phía trước có nguy cơ va chạm: phạt nặng đi thẳng (1) và tăng tốc (3)
                if 1 in adj_q:
                    adj_q[1] -= 30.0
                if 3 in adj_q:
                    adj_q[3] -= 45.0
            if is_emergency and 4 in adj_q:
                # Sắp đâm ở làn hiện tại: hỗ trợ phanh khẩn cấp (4) thay vì bị Anti-stall cản
                adj_q[4] += 25.0

        _adjust_side_lane(0, lane - 1)
        _adjust_side_lane(2, lane + 1)

        # Chống chết máy (Anti-stall): CHỈ kích hoạt khi phía trước thông thoáng,
        # tuyệt đối không ép đạp ga khi sắp đâm vào xe/vật cản phía trước
        can_boost = (not is_danger and fg >= 35.0) or (speed < 6.0 and fg >= 12.0)
        if can_boost and speed < 16.0:
            if 4 in adj_q:
                adj_q[4] -= 60.0
            if 3 in adj_q:
                adj_q[3] += 30.0
        if can_boost and speed < 12.0:
            if 4 in adj_q:
                adj_q[4] -= 120.0
            if 3 in adj_q:
                adj_q[3] += 60.0

        return adj_q

    def act(self, observation: np.ndarray, info: dict) -> int:
        actions = self.available_actions(info)
        state_vec = self.extract_state(observation, info)
        self.last_state = state_vec

        # Thăm dò epsilon-greedy theo mã giả DQN 2013
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(actions))

        # Khai thác: argmax_a Q(phi(s_t), a; theta)
        self.q_net.eval()
        with torch.no_grad():
            state_tensor = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
            q_values = self.q_net(state_tensor).cpu().numpy()[0]

        self.last_q_mean = float(np.mean(q_values))
        masked_q = {a: float(q_values[a]) for a in actions}

        # Áp dụng lớp an toàn (Action Masking + Safety Shield) khi được bật
        if self.use_safety_shield:
            sensors = info.get("sensors") if info else None
            if sensors:
                masked_q = self._apply_safety_shield(masked_q, sensors)

        # Thứ tự ưu tiên khi hai hành động có điểm Q bằng nhau: IDLE -> FASTER -> SLOWER -> LEFT -> RIGHT
        preference = [a for a in (1, 3, 4, 0, 2) if a in actions]
        best_action = max(preference, key=lambda a: (masked_q[a], -preference.index(a)))
        return int(best_action)

    def push_experience(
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
        """Lưu chuyển trạng thái (phi_t, a_t, r_t, phi_{t+1}) vào Replay Buffer mà chưa gọi learn()."""
        state = self.extract_state(observation, info)
        next_state = self.extract_state(next_observation, next_info if next_info is not None else info)
        self.buffer.push(
            state,
            action,
            reward,
            next_state,
            terminated=terminated,
            truncated=truncated,
        )

    def learn(self) -> float | None:
        # Chỉ kiểm tra batch_size tại learn() để tương thích API cũ và các unit test gọi trực tiếp learn()
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, terminateds = self.buffer.sample(self.batch_size)

        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).to(self.device)
        rewards_t = torch.from_numpy(rewards).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        terminateds_t = torch.from_numpy(terminateds).to(self.device)

        self.q_net.train()
        # Lấy giá trị Q(s, a; theta) tương ứng với hành động đã thực hiện trong quá khứ
        current_q = self.q_net(states_t).gather(1, actions_t)

        # Công thức Bellman của DQN 2013 (dùng chung q_net, không truyền gradient qua nhánh target):
        # y_j = r_j (nếu terminal), ngược lại r_j + gamma * max_{a'} Q(phi_{j+1}, a'; theta)
        with torch.no_grad():
            next_q_max = self.q_net(next_states_t).max(dim=1, keepdim=True).values
            target_q = rewards_t + (1.0 - terminateds_t) * self.gamma * next_q_max

        # Tính sai số bình phương trung bình (MSE) và cập nhật trọng số bằng Adam
        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)  # Cắt tỉa gradient tránh bùng nổ trọng số
        self.optimizer.step()

        self.training_steps += 1
        return float(loss.item())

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
    ) -> float | None:
        self.push_experience(
            observation,
            action,
            reward,
            next_observation,
            terminated,
            truncated,
            info=info,
            next_info=next_info,
        )
        self.env_steps += 1
        # Chỉ học khi buffer đã đủ min_buffer_size và đúng chu kỳ learn_freq
        if len(self.buffer) >= self.min_buffer_size and self.env_steps % self.learn_freq == 0:
            return self.learn()
        return None

    def update_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path = DEFAULT_MODEL, *, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "algorithm": "dqn_2013_pytorch",
            "schema": 3,
            "training_steps": self.training_steps,
            "env_steps": self.env_steps,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "reward_clip": self.reward_clip,
            "learn_freq": self.learn_freq,
            "use_safety_shield": self.use_safety_shield,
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
    def load(
        cls,
        path: str | Path = DEFAULT_MODEL,
        device: str = "cpu",
        *,
        use_safety_shield: bool | None = None,
    ) -> DQNAgent:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        metadata = json.loads(str(checkpoint.get("metadata", "{}")))
        state_dim = metadata.get("state_dim", DEFAULT_STATE_DIM)
        action_dim = metadata.get("action_dim", 5)

        # Mặc định bật Safety Shield khi load() không truyền tham số (chạy mô phỏng/UI),
        # không để metadata từ lần train --no-safety-shield tắt nhầm cơ chế chống chết máy.
        shield = True if use_safety_shield is None else bool(use_safety_shield)

        agent = cls(
            state_dim=state_dim,
            action_dim=action_dim,
            use_safety_shield=shield,
            device=device,
        )
        try:
            agent.q_net.load_state_dict(checkpoint["model_state_dict"])
        except RuntimeError:
            old_dim = checkpoint["model_state_dict"]["net.0.weight"].shape[1]
            agent = cls(
                state_dim=old_dim,
                action_dim=action_dim,
                use_safety_shield=shield,
                device=device,
            )
            agent.q_net.load_state_dict(checkpoint["model_state_dict"])

        agent.training_steps = checkpoint.get("training_steps", 0)
        agent.metadata = metadata
        agent.q_net.eval()
        return agent
