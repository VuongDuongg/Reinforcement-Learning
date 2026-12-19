"""Double Q-learning với xấp xỉ hàm giá trị tuyến tính (NumPy).

NGUỒN MÃ GIẢ
------------
Sutton & Barto (2018), "Reinforcement Learning: An Introduction", 2nd ed., MIT Press,
Mục 6.7 "Maximization Bias and Double Learning", trang 136:
"Double Q-learning, for estimating Q1 ≈ Q2 ≈ q*".
Thuật toán gốc: H. van Hasselt (2010), "Double Q-learning", NIPS 23.

Mã giả trong sách (đánh số để đối chiếu với code, dùng ký hiệu [MG x]):
    [MG 1]  Algorithm parameters: step size α ∈ (0, 1], small ε > 0
    [MG 2]  Initialize Q1(s, a) and Q2(s, a), for all s, a, such that Q(terminal, ·) = 0
    [MG 3]  Loop for each episode:
    [MG 4]      Initialize S
    [MG 5]      Loop for each step of episode:
    [MG 6]          Choose A from S using the policy ε-greedy in Q1 + Q2
    [MG 7]          Take action A, observe R, S'
    [MG 8]          With 0.5 probability:
                        Q1(S,A) ← Q1(S,A) + α(R + γ Q2(S', argmax_a Q1(S',a)) − Q1(S,A))
    [MG 9]          else:
                        Q2(S,A) ← Q2(S,A) + α(R + γ Q1(S', argmax_a Q2(S',a)) − Q2(S,A))
    [MG 10]         S ← S'
    [MG 11]     until S is terminal
File này chứa phần "bộ não" (Q1, Q2, chọn hành động, công thức cập nhật [MG 1, 2, 6, 8, 9]).
Vòng lặp episode/bước [MG 3, 4, 5, 7, 10, 11] nằm trong training/train_double_q.py.

VÌ SAO DOUBLE Q-LEARNING?
-------------------------
Q-learning thường lấy target R + γ·max_a Q(S', a). Khi Q còn nhiễu (giao thông ngẫu nhiên,
xe khác đổi làn bất chợt), phép max luôn "nhặt" giá trị bị ước lượng QUÁ CAO, gọi là
maximization bias (sách, tr. 134-135). Với xe tự lái, điều này nghĩa là agent lạc quan quá mức
về các hành động mạo hiểm như tăng tốc hay đổi làn sát xe khác.
Double Q-learning tách việc CHỌN hành động tốt nhất (dùng Q1) khỏi việc ĐÁNH GIÁ nó (dùng Q2)
và ngược lại, nên ước lượng không còn bị đẩy lên một cách có hệ thống.

VÌ SAO XẤP XỈ TUYẾN TÍNH THAY CHO BẢNG?
--------------------------------------
Trạng thái thật (khoảng cách, vận tốc, số làn 2-6...) là liên tục nên không thể lập bảng
đầy đủ. Q-learning dạng bảng hiện có trong repo chỉ thăm được 153/648 ô và lái rất kém.
Ở đây mỗi bảng Q được thay bằng một hàm tuyến tính:
        Q_i(s, a) = W_i[a] · x(s)         (i = 1, 2;  W_i có kích thước 5 × d)
trong đó x(s) ∈ R^d là vector đặc trưng (xem extract_features). Gradient theo W_i[a] chính
là x(s), nên dòng cập nhật của bảng "Q(S,A) += α·δ" trở thành "W_i[A] += α·δ·x(S)", tức
dạng semi-gradient (sách, mục 9.3 và 10.1). Ngoài ra mọi trạng thái giống nhau sẽ dùng
chung trọng số, nên học được cả ở những trạng thái chưa từng gặp.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "double_q_model.npz"

# Hành động của môi trường (environment.py → ACTIONS):
# 0: LANE_LEFT, 1: IDLE (giữ làn/giữ tốc), 2: LANE_RIGHT, 3: FASTER, 4: SLOWER
N_ACTIONS = 5
FEATURE_NAMES = [
    "bias",                 # 0  hằng số 1 (hệ số tự do của hàm tuyến tính)
    "speed",                # 1  vận tốc / 30 m/s
    "too_slow",             # 2  >0 khi chạy dưới 15 m/s (môi trường phạt chạy chậm)
    "changing_lane",        # 3  đang trong quá trình đổi làn
    "front_near",           # 4  xe/vật cản phía trước cùng làn đang gần (thang 25 m)
    "front_very_near",      # 5  rất gần (thang 8 m), sắp đâm
    "front_ttc_danger",     # 6  nguy hiểm theo thời gian-tới-va-chạm (TTC)
    "left_exists",          # 7  có làn bên trái
    "left_free",            # 8  làn trái an toàn để chuyển sang
    "left_front_near",      # 9  xe phía trước ở làn trái gần
    "left_rear_near",       # 10 xe phía sau ở làn trái gần (dễ bị tông khi chuyển)
    "right_exists",         # 11 có làn bên phải
    "right_free",           # 12 làn phải an toàn
    "right_front_near",     # 13
    "right_rear_near",      # 14
    "left_better",          # 15 làn trái an toàn VÀ thoáng hơn làn hiện tại
    "right_better",         # 16 làn phải an toàn VÀ thoáng hơn làn hiện tại
    "danger_x_left_free",   # 17 phía trước nguy hiểm × làn trái trống  → gợi ý LANE_LEFT
    "danger_x_right_free",  # 18 phía trước nguy hiểm × làn phải trống → gợi ý LANE_RIGHT
    "danger_x_speed",       # 19 phía trước nguy hiểm × đang chạy nhanh → gợi ý SLOWER
    "free_road",            # 20 1 − mức nguy hiểm phía trước: đường thoáng
    "free_x_headroom",      # 21 đường thoáng × (1 − v/30): còn dư địa tăng tốc → gợi ý FASTER
    # (20, 21 được thêm sau lần train thử: thiếu chúng, hàm tuyến tính không phân biệt được
    #  "đang chậm trên đường trống" và agent cứ giữ ~39 km/h sau khi né vật cản.)
]
N_FEATURES = len(FEATURE_NAMES)


class DoubleQLearningAgent:
    label = "Double Q-learning · xấp xỉ tuyến tính"

    def __init__(
        self,
        *,
        seed: int = 42,
        epsilon: float = 0.0,
        learning_rate: float = 0.01,
        gamma: float = 0.95,
        td_clip: float = 30.0,
    ):
        # [MG 1] Algorithm parameters: step size α ∈ (0, 1], small ε > 0 (thêm hệ số chiết khấu γ)
        self.epsilon = float(epsilon)
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        # Chặn |δ| để một bước cập nhật không quá lớn (bổ sung kỹ thuật, không có trong mã giả).
        self.td_clip = float(td_clip)
        self.rng = np.random.default_rng(seed)

        # [MG 2] Initialize Q1(s, a) và Q2(s, a).
        # Với xấp xỉ tuyến tính, "khởi tạo Q" nghĩa là khởi tạo trọng số W1, W2 (5 hành động × d đặc trưng).
        # Đặt bằng 0 nên mọi Q ban đầu đều bằng 0 và hai bảng hoàn toàn đối xứng như trong sách.
        self.w1 = np.zeros((N_ACTIONS, N_FEATURES), dtype=np.float64)
        self.w2 = np.zeros((N_ACTIONS, N_FEATURES), dtype=np.float64)

        self.training_steps = 0
        self.updates_q1 = 0
        self.updates_q2 = 0
        self.metadata: dict = {}

    # ================================================================== LẤY THÔNG TIN MÔI TRƯỜNG
    @staticmethod
    def extract_features(info: dict) -> np.ndarray:
        """Chuyển thông tin môi trường thành vector đặc trưng x(s) ∈ [0, 1]^22.

        Cách lấy thông tin môi trường:
        env.reset() và env.step(a) đều trả về `info` (dict). Trong đó info["sensors"] được tính
        bởi LaneObstacleEnv._sensors() (environment/environment.py), mô phỏng radar quét 180 m
        trước và sau xe theo TỪNG làn:
            lane             : chỉ số làn hiện tại (0 = làn trái cùng)
            lanes_count      : tổng số làn (2..6)
            speed            : vận tốc xe ego (m/s)
            changing         : True nếu xe đang đổi làn dở
            front_gap[k]     : khoảng trống (m) tới xe/vật cản gần nhất PHÍA TRƯỚC ở làn k (180 = trống)
            rear_gap[k]      : khoảng trống (m) tới xe gần nhất PHÍA SAU ở làn k
            front_closing[k] : v_ego − v_xe_trước (m/s), > 0 nghĩa là đang lao tới gần
            rear_closing[k]  : v_xe_sau − v_ego (m/s), > 0 nghĩa là xe sau đang đuổi tới
        Xe hỏng (BrokenCar, vận tốc 0) cũng xuất hiện trong front_gap như một xe bình thường,
        nên agent không được "biết trước" vị trí vật cản. Nó chỉ thấy khi vật cản vào tầm radar.

        `observation` (ma trận Kinematics 10×5) không được dùng: thông tin theo làn của radar
        gọn hơn và không phụ thuộc vào số làn, nên phù hợp với hàm tuyến tính.
        """
        s = info["sensors"]
        lane = int(s["lane"])
        lanes_count = int(s.get("lanes_count", len(s["front_gap"])))
        speed = float(s["speed"])

        def ttc(gap: float, closing: float) -> float:
            # Thời gian (giây) trước khi khoảng trống về 0 nếu giữ nguyên vận tốc tương đối.
            return gap / closing if closing > 0.1 else np.inf

        def lane_info(k: int):
            """(tồn tại, trống an toàn, phía trước gần, phía sau gần, front_gap) của làn k."""
            if not 0 <= k < lanes_count:
                # Không có làn (mép đường): coi như "bị chặn" ở cả trước lẫn sau.
                return 0.0, 0.0, 1.0, 1.0, 0.0
            fg, rg = float(s["front_gap"][k]), float(s["rear_gap"][k])
            f_ttc = ttc(fg, float(s["front_closing"][k]))
            r_ttc = ttc(rg, float(s["rear_closing"][k]))
            # "Trống an toàn": đủ chỗ trước/sau và không có xe nào sắp đâm trong 3 giây.
            free = float(fg > 25.0 and rg > 12.0 and f_ttc > 3.0 and r_ttc > 3.0)
            return 1.0, free, float(np.exp(-fg / 25.0)), float(np.exp(-rg / 15.0)), fg

        # ---- làn hiện tại
        fg = float(s["front_gap"][lane]) if 0 <= lane < lanes_count else 180.0
        fc = float(s["front_closing"][lane]) if 0 <= lane < lanes_count else 0.0
        front_near = float(np.exp(-fg / 25.0))
        front_very_near = float(np.exp(-fg / 8.0))
        # TTC ≤ 3 s → 1 (max(…, 1e-3) tránh chia cho 0 khi đã dính sát xe trước).
        front_ttc_danger = float(np.clip(3.0 / max(ttc(fg, fc), 1e-3), 0.0, 1.0))
        danger = max(front_near, front_ttc_danger)

        # ---- làn trái / phải
        l_exist, l_free, l_front, l_rear, l_fg = lane_info(lane - 1)
        r_exist, r_free, r_front, r_rear, r_fg = lane_info(lane + 1)

        speed_n = float(np.clip(speed / 30.0, 0.0, 1.2))
        x = np.array([
            1.0,
            speed_n,
            float(np.clip(1.0 - speed / 15.0, 0.0, 1.0)),
            float(bool(s.get("changing", False))),
            front_near,
            front_very_near,
            front_ttc_danger,
            l_exist, l_free, l_front, l_rear,
            r_exist, r_free, r_front, r_rear,
            float(l_free and l_fg > fg + 10.0),
            float(r_free and r_fg > fg + 10.0),
            danger * l_free,
            danger * r_free,
            danger * speed_n,
            1.0 - danger,
            (1.0 - danger) * float(np.clip(1.0 - speed / 30.0, 0.0, 1.0)),
        ], dtype=np.float64)
        return x

    @staticmethod
    def available(info: dict) -> list[int]:
        """Hành động hợp lệ: lấy từ info["available_actions"] của HighwayEnv.

        Khi xe đang đổi làn dở thì không cho ra lệnh đổi làn tiếp (giống quy ước của môi trường).
        Đây KHÔNG phải luật né vật cản: việc né hay không vẫn hoàn toàn do Q học được quyết định.
        """
        actions = [int(a) for a in info["available_actions"]]
        if info["sensors"].get("changing", False):
            actions = [a for a in actions if a not in (0, 2)]
        return actions or [1]

    # ================================================================== HÀM GIÁ TRỊ
    @staticmethod
    def _q(w: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Q_i(s, ·) = W_i · x(s): vector 5 giá trị Q, mỗi phần tử ứng với một hành động."""
        return w @ x

    def q1(self, x: np.ndarray) -> np.ndarray:
        return self._q(self.w1, x)

    def q2(self, x: np.ndarray) -> np.ndarray:
        return self._q(self.w2, x)

    def q_values(self, x: np.ndarray) -> np.ndarray:
        """Q1 + Q2, dùng cho chính sách hành động [MG 6]."""
        return self.q1(x) + self.q2(x)

    # ================================================================== CHỌN HÀNH ĐỘNG
    def choose_action(self, x: np.ndarray, valid: list[int]) -> int:
        """[MG 6] Choose A from S using the policy ε-greedy in Q1 + Q2."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))         # khám phá: chọn ngẫu nhiên
        q = self.q_values(x)
        # Khai thác: argmax trên các hành động hợp lệ. Khi bằng nhau (lúc đầu mọi Q = 0)
        # ưu tiên giữ nguyên (IDLE) theo thứ tự (1, 3, 4, 0, 2).
        order = [a for a in (1, 3, 4, 0, 2) if a in valid]
        return int(max(order, key=lambda a: q[a]))

    def act(self, observation, info: dict) -> int:
        """Giao diện chung với run.py / GUI: nhận (obs, info) và trả hành động 0..4."""
        return self.choose_action(self.extract_features(info), self.available(info))

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    # ================================================================== CẬP NHẬT [MG 8] / [MG 9]
    def learn(
        self,
        x: np.ndarray,
        action: int,
        reward: float,
        x_next: np.ndarray | None,
        next_valid: list[int] | None,
        *,
        terminated: bool,
        update_q1: bool | None = None,
    ) -> float:
        """Một bước cập nhật Double Q-learning. Trả về sai số TD δ.

        update_q1: kết quả "tung đồng xu" 0.5. Để None thì agent tự tung (dùng khi train);
        truyền True/False để kiểm thử từng nhánh.
        """
        if update_q1 is None:
            # [MG 8] "With 0.5 probability" → tung đồng xu chọn bảng cần cập nhật.
            update_q1 = bool(self.rng.random() < 0.5)

        # Bảng ĐƯỢC CẬP NHẬT (w_upd) và bảng dùng để ĐÁNH GIÁ (w_eval):
        #   nhánh [MG 8]: cập nhật Q1, đánh giá bằng Q2
        #   nhánh [MG 9]: cập nhật Q2, đánh giá bằng Q1 (đổi vai hoàn toàn đối xứng)
        w_upd, w_eval = (self.w1, self.w2) if update_q1 else (self.w2, self.w1)

        if terminated:
            # Q(terminal, ·) = 0 [MG 2] ⇒ target chỉ còn R (va chạm −20, về đích +10, ...).
            target = float(reward)
        else:
            if x_next is None or not next_valid:
                raise ValueError("Cần x_next và next_valid khi chưa kết thúc.")
            # argmax_a Q_upd(S', a): bảng ĐANG CẬP NHẬT chọn hành động tốt nhất ở S'...
            q_upd_next = self._q(w_upd, x_next)
            a_star = max(next_valid, key=lambda a: q_upd_next[a])
            # ...nhưng giá trị của hành động đó lại do bảng CÒN LẠI đánh giá: Q_eval(S', a*).
            # Đây là điểm cốt lõi chống maximization bias. Q-learning thường sẽ dùng
            # max_a Q(S', a) của chính một bảng.
            target = float(reward) + self.gamma * float(self._q(w_eval, x_next)[a_star])

        # δ = target − Q_upd(S, A)
        delta = target - float(w_upd[action] @ x)
        delta = float(np.clip(delta, -self.td_clip, self.td_clip))

        # Q_upd(S,A) ← Q_upd(S,A) + α·δ.
        # Với Q_upd(S,A) = W_upd[A]·x(S) thì ∇_{W_upd[A]} Q = x(S), nên cập nhật là
        # W_upd[A] ← W_upd[A] + α·δ·x(S) (chỉ hàng của hành động A thay đổi).
        w_upd[action] += self.learning_rate * delta * x

        self.training_steps += 1
        if update_q1:
            self.updates_q1 += 1
        else:
            self.updates_q2 += 1
        return delta

    # ================================================================== LƯU / NẠP
    def save(self, path: str | Path = DEFAULT_MODEL, *, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "algorithm": "double_q_learning_linear",
            "source": "Sutton & Barto (2018), p.136; van Hasselt (2010)",
            "features": FEATURE_NAMES,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "td_clip": self.td_clip,
            "training_steps": self.training_steps,
            "updates_q1": self.updates_q1,
            "updates_q2": self.updates_q2,
            **(metadata or {}),
        }
        np.savez_compressed(path, w1=self.w1, w2=self.w2, metadata=json.dumps(meta, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL) -> DoubleQLearningAgent:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            agent = cls(
                learning_rate=float(meta.get("learning_rate", 0.01)),
                gamma=float(meta.get("gamma", 0.95)),
                td_clip=float(meta.get("td_clip", 30.0)),
            )
            if data["w1"].shape != agent.w1.shape:
                raise ValueError("Số đặc trưng của model không khớp phiên bản code hiện tại.")
            agent.w1, agent.w2 = data["w1"].copy(), data["w2"].copy()
        agent.metadata = meta
        agent.training_steps = int(meta.get("training_steps", 0))
        agent.updates_q1 = int(meta.get("updates_q1", 0))
        agent.updates_q2 = int(meta.get("updates_q2", 0))
        return agent

    def explain(self) -> str:
        """In trọng số (W1+W2)/2 để giải thích agent đã học được gì (tiện khi vấn đáp)."""
        names = ["LEFT", "IDLE", "RIGHT", "FASTER", "SLOWER"]
        w = (self.w1 + self.w2) / 2
        lines = ["feature".ljust(22) + "".join(n.rjust(9) for n in names)]
        for j, f in enumerate(FEATURE_NAMES):
            lines.append(f.ljust(22) + "".join(f"{w[a, j]:9.2f}" for a in range(N_ACTIONS)))
        return "\n".join(lines)
