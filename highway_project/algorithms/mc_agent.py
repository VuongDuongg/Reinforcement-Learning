"""On-policy first-visit Monte Carlo control (for ε-soft policies) — phần của Sơn.

NGUỒN MÃ GIẢ
------------
Sutton & Barto (2018), "Reinforcement Learning: An Introduction", 2nd ed., MIT Press,
Mục 5.4 "Monte Carlo Control without Exploring Starts", trang 101:
"On-policy first-visit MC control (for ε-soft policies), estimates π ≈ π*".

Mã giả (đánh số [MC x] để đối chiếu với code):
    [MC 1]  Algorithm parameter: small ε > 0
    [MC 2]  Initialize:
                π ← an arbitrary ε-soft policy
                Q(s, a) ∈ R (arbitrarily), for all s ∈ S, a ∈ A(s)
                Returns(s, a) ← empty list, for all s ∈ S, a ∈ A(s)
    [MC 3]  Repeat forever (for each episode):
    [MC 4]      Generate an episode following π: S0, A0, R1, ..., S_{T−1}, A_{T−1}, R_T
    [MC 5]      G ← 0
    [MC 6]      Loop for each step of episode, t = T−1, T−2, ..., 0:
    [MC 7]          G ← γG + R_{t+1}
    [MC 8]          Unless the pair S_t, A_t appears in S0, A0, S1, A1, ..., S_{t−1}, A_{t−1}:
    [MC 9]              Append G to Returns(S_t, A_t)
    [MC 10]             Q(S_t, A_t) ← average(Returns(S_t, A_t))
    [MC 11]             A* ← argmax_a Q(S_t, a)            (with ties broken arbitrarily)
    [MC 12]             For all a ∈ A(S_t):
                            π(a|S_t) ← 1 − ε + ε/|A(S_t)|   if a = A*
                                       ε/|A(S_t)|           if a ≠ A*
File này chứa π, Q, Returns và phần cập nhật [MC 5]–[MC 12] (hàm update_from_episode).
Vòng lặp episode [MC 3]–[MC 4] nằm trong training/train_mc.py.

ĐẶC ĐIỂM SO VỚI CÁC THUẬT TOÁN TD (DQN, SARSA, Double Q-learning)
-----------------------------------------------------------------
* MC KHÔNG bootstrap: Q(S, A) học từ lợi nhuận thực G nhận được tới CUỐI episode, không dùng
  ước lượng Q(S', ·) của bước sau. Vì vậy không có thiên lệch do bootstrap, nhưng phương sai
  lớn (giao thông ngẫu nhiên) và phải đợi hết episode mới cập nhật được.
* On-policy: chính sách π dùng để lái cũng là chính sách được cải thiện. π luôn ε-soft
  (mọi hành động có xác suất ≥ ε/|A|), nên không cần giả thiết "exploring starts".
* Dạng bảng: đúng như mã giả. Trạng thái liên tục của môi trường được rời rạc hoá thành
  3 × 5 × 3 × 3 × 4 × 2 = 1080 ô (xem discretize).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "mc_model.npz"

N_ACTIONS = 5  # 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER
# (vị trí làn, phía trước, làn trái, làn phải, tốc độ, đang đổi làn)
STATE_SHAPE = (3, 5, 3, 3, 4, 2)


class OnPolicyMCAgent:
    label = "On-policy Monte Carlo control · Sơn"

    def __init__(self, *, seed: int = 42, epsilon: float = 0.1, gamma: float = 0.95):
        # [MC 1] Algorithm parameter: small ε > 0  (thêm hệ số chiết khấu γ dùng ở [MC 7])
        if not 0.0 < epsilon <= 1.0:
            raise ValueError("ε phải thuộc (0, 1] để π là ε-soft.")
        self.epsilon = float(epsilon)
        self.gamma = float(gamma)
        self.rng = np.random.default_rng(seed)

        # [MC 2] π ← an arbitrary ε-soft policy: chọn phân phối ĐỀU, π(a|s) = 1/|A|.
        # Phân phối đều là ε-soft với mọi ε ≤ 1.
        self.pi = np.full((*STATE_SHAPE, N_ACTIONS), 1.0 / N_ACTIONS, dtype=np.float64)
        # [MC 2] Q(s, a) ∈ R (arbitrarily) → chọn 0.
        self.q = np.zeros((*STATE_SHAPE, N_ACTIONS), dtype=np.float64)
        # [MC 2] Returns(s, a) ← empty list.
        # Lưu cả danh sách G cho 1080×5 cặp rất tốn bộ nhớ, nên chỉ lưu TỔNG và SỐ LẦN.
        # average(Returns) = returns_sum / returns_count cho kết quả giống hệt việc lưu list.
        self.returns_sum = np.zeros((*STATE_SHAPE, N_ACTIONS), dtype=np.float64)
        self.returns_count = np.zeros((*STATE_SHAPE, N_ACTIONS), dtype=np.int64)

        self.greedy = False            # True khi chạy demo/đánh giá: luôn chọn A* thay vì lấy mẫu π
        self.episodes_learned = 0
        self.metadata: dict = {}

    # ================================================================== LẤY THÔNG TIN MÔI TRƯỜNG
    @staticmethod
    def discretize(info: dict) -> tuple[int, ...]:
        """Rời rạc hoá info["sensors"] của môi trường thành một ô trạng thái S (tuple 6 số).

        info["sensors"] do LaneObstacleEnv._sensors() (environment/environment.py) tính ở mỗi
        reset/step: radar 180 m theo từng làn gồm lane, lanes_count, speed (m/s), changing,
        front_gap[k]/rear_gap[k] (m) và front_closing[k]/rear_closing[k] (m/s, > 0 là đang
        áp sát). Xe hỏng (vật cản) hiện ra trong front_gap như một xe đứng yên.

        Các chiều của ô trạng thái:
          lane_pos (3) : 0 = làn trái cùng, 1 = làn giữa, 2 = làn phải cùng. Dùng vị trí tương
                         đối nên cùng một bảng chạy được với 2..6 làn.
          front    (5) : khoảng cách/độ nguy hiểm phía trước cùng làn
                         0 trống (>100 m) · 1 xa · 2 vừa · 3 gần · 4 nguy cấp (<10 m hoặc TTC<1.5 s)
          left/right(3): 0 không có làn · 1 có làn nhưng bị chặn · 2 trống, chuyển sang an toàn
          speed    (4) : <10 · 10-18 · 18-25 · ≥25 m/s
          changing (2) : đang đổi làn dở hay không
        """
        s = info["sensors"]
        lane = int(s["lane"])
        n = int(s.get("lanes_count", len(s["front_gap"])))
        lane_pos = 0 if lane <= 0 else 2 if lane >= n - 1 else 1

        def ttc(gap: float, closing: float) -> float:
            return gap / closing if closing > 0.1 else np.inf

        gap = float(s["front_gap"][lane]) if 0 <= lane < n else 180.0
        t = ttc(gap, float(s["front_closing"][lane])) if 0 <= lane < n else np.inf
        if gap < 10 or t < 1.5:
            front = 4
        elif gap < 25 or t < 3.0:
            front = 3
        elif gap < 50 or t < 5.0:
            front = 2
        elif gap < 100:
            front = 1
        else:
            front = 0

        def side(k: int) -> int:
            if not 0 <= k < n:
                return 0
            fg, rg = float(s["front_gap"][k]), float(s["rear_gap"][k])
            ok = (fg > 25 and rg > 12
                  and ttc(fg, float(s["front_closing"][k])) > 3.0
                  and ttc(rg, float(s["rear_closing"][k])) > 3.0)
            return 2 if ok else 1

        v = float(s["speed"])
        speed = 0 if v < 10 else 1 if v < 18 else 2 if v < 25 else 3
        return (lane_pos, front, side(lane - 1), side(lane + 1), speed, int(bool(s.get("changing", False))))

    @staticmethod
    def available(info: dict) -> list[int]:
        """Hành động hợp lệ do HighwayEnv cung cấp (info["available_actions"]).
        Đang đổi làn dở thì không cho ra lệnh đổi làn tiếp (quy ước của môi trường)."""
        actions = [int(a) for a in info["available_actions"]]
        if info["sensors"].get("changing", False):
            actions = [a for a in actions if a not in (0, 2)]
        return actions or [1]

    # ================================================================== CHỌN HÀNH ĐỘNG THEO π
    def choose_action(self, state: tuple[int, ...], valid: list[int]) -> int:
        """Lấy mẫu A ~ π(·|S) (dùng ở [MC 4] "Generate an episode following π").

        π được định nghĩa trên cả 5 hành động. Ở bước nào môi trường cấm một số hành động
        (ví dụ đang ở làn trái cùng thì không có LANE_LEFT) thì bỏ các hành động đó đi và
        chuẩn hoá lại xác suất trên các hành động hợp lệ.
        Chế độ greedy (demo/đánh giá): chọn hành động có π lớn nhất, chính là A* ở [MC 11].
        """
        probs = self.pi[state][valid]
        if self.greedy:
            q = self.q[state]
            return int(max(valid, key=lambda a: (probs[valid.index(a)], q[a])))
        probs = probs / probs.sum()
        return int(self.rng.choice(valid, p=probs))

    def act(self, observation, info: dict) -> int:
        """Giao diện chung với run.py: (obs, info) → hành động 0..4."""
        return self.choose_action(self.discretize(info), self.available(info))

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    # ================================================================== CẬP NHẬT SAU MỖI EPISODE
    def update_from_episode(self, states: list, actions: list[int], rewards: list[float]) -> int:
        """Áp dụng [MC 5]–[MC 12] cho MỘT episode đã sinh xong.

        states[t] = S_t, actions[t] = A_t, rewards[t] = R_{t+1} (phần thưởng nhận SAU khi làm A_t),
        với t = 0..T−1. Trả về số cặp (S, A) được cập nhật (số lần "first visit").
        """
        T = len(actions)
        if not (len(states) == len(rewards) == T):
            raise ValueError("states, actions, rewards phải cùng độ dài T.")

        # Chuẩn bị cho [MC 8]: ghi lại lần xuất hiện ĐẦU TIÊN của mỗi cặp (S, A) trong episode.
        # "Unless S_t, A_t appears in S_0..A_{t−1}" ⇔ t chính là lần xuất hiện đầu tiên của cặp đó.
        first_visit: dict[tuple, int] = {}
        for t in range(T):
            first_visit.setdefault((states[t], actions[t]), t)

        # [MC 5] G ← 0
        G = 0.0
        updated = 0
        # [MC 6] Loop for each step of episode, t = T−1, T−2, ..., 0  (đi NGƯỢC từ cuối về đầu)
        for t in range(T - 1, -1, -1):
            s, a = states[t], actions[t]
            # [MC 7] G ← γG + R_{t+1}: lợi nhuận chiết khấu tính từ thời điểm t tới hết episode.
            G = self.gamma * G + float(rewards[t])

            # [MC 8] Chỉ cập nhật nếu đây là lần ĐẦU TIÊN cặp (S_t, A_t) xuất hiện (first-visit MC).
            if first_visit[(s, a)] != t:
                continue

            # [MC 9] Append G to Returns(S_t, A_t)
            self.returns_sum[s][a] += G
            self.returns_count[s][a] += 1
            # [MC 10] Q(S_t, A_t) ← average(Returns(S_t, A_t))
            self.q[s][a] = self.returns_sum[s][a] / self.returns_count[s][a]

            # [MC 11] A* ← argmax_a Q(S_t, a), khi bằng nhau thì chọn ngẫu nhiên ("ties broken arbitrarily")
            q_s = self.q[s]
            best = np.flatnonzero(q_s == q_s.max())
            a_star = int(self.rng.choice(best))

            # [MC 12] Với mọi a ∈ A(S_t): π(a|S_t) ← 1 − ε + ε/|A| nếu a = A*, ngược lại ε/|A|.
            # (π mới là ε-greedy theo Q, nên vẫn ε-soft và tổng xác suất = 1.)
            self.pi[s][:] = self.epsilon / N_ACTIONS
            self.pi[s][a_star] = 1.0 - self.epsilon + self.epsilon / N_ACTIONS
            updated += 1

        self.episodes_learned += 1
        return updated

    # ================================================================== LƯU / NẠP
    def save(self, path: str | Path = DEFAULT_MODEL, *, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "algorithm": "on_policy_first_visit_mc_control",
            "author": "Son",
            "source": "Sutton & Barto (2018), p.101",
            "epsilon": self.epsilon,
            "gamma": self.gamma,
            "episodes_learned": self.episodes_learned,
            "visited_pairs": int((self.returns_count > 0).sum()),
            **(metadata or {}),
        }
        np.savez_compressed(path, pi=self.pi, q=self.q, returns_sum=self.returns_sum,
                            returns_count=self.returns_count, metadata=json.dumps(meta, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL) -> OnPolicyMCAgent:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            agent = cls(epsilon=float(meta.get("epsilon", 0.1)), gamma=float(meta.get("gamma", 0.95)))
            if data["q"].shape != agent.q.shape:
                raise ValueError("Kích thước bảng không khớp phiên bản code hiện tại.")
            agent.pi, agent.q = data["pi"].copy(), data["q"].copy()
            agent.returns_sum, agent.returns_count = data["returns_sum"].copy(), data["returns_count"].copy()
        agent.metadata = meta
        agent.episodes_learned = int(meta.get("episodes_learned", 0))
        return agent
