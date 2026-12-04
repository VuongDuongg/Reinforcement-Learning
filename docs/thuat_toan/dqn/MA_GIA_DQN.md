# Mã Giả Thuật Toán Deep Q-Network (DQN 2013)

> **Mã nguồn đối chiếu:**  
> • [`highway_project/algorithms/dqn_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/dqn_agent.py)  
> • [`highway_project/training/train_dqn.py`](file:///d:/Hoc_Tang_Cuong/highway_project/training/train_dqn.py)

---

## 1. Mã Giả Tổng Thể (Pseudocode)

```text
THUẬT TOÁN: Deep Q-Network (DQN 2013 - Mạng đơn + Experience Replay)
ĐẦU VÀO:
  - Môi trường LaneObstacleEnv (2..6 làn, cảm biến radar 180m + ma trận kinematics)
  - Siêu tham số huấn luyện:
      M = 200 (số tập), γ = 0.98, lr = 1e-4, batch_size B = 64,
      capacity N = 50000, learn_freq = 2, min_buffer = 1000, eval_freq = 10
  - Tham số thăm dò: ε_init = 0.8, ε_min = 0.05

KHỞI TẠO:
  1. Khởi tạo bộ nhớ đệm kinh nghiệm ReplayBuffer D có dung lượng N
  2. Khởi tạo mạng nơ-ron Q(φ, a; θ) với kiến trúc [68 → 128 → 128 → 5]:
       - Tầng ẩn: khởi tạo Kaiming Normal + ReLU
       - Tầng ra: khởi tạo Xavier Normal (tuyến tính, 5 hành động)
  3. Khởi tạo bộ tối ưu Adam(θ, lr) và hàm mất mát L = MSELoss
  4. Khởi tạo env_steps ← 0, training_steps ← 0, best_score ← -∞

GIAI ĐOẠN 1: NẠP MỒI KINH NGHIỆM (WARMUP REPLAY BUFFER)
  5. Nạp chính sách giáo viên QLearningAgent (nếu có q_learning.npz)
  6. Lặp 40 tập ngắn (3 làn, mật độ 0/3/6 xe):
       Chạy giáo viên với ε = 0.05 để thu thập (φ_t, a_t, r_t, φ_{t+1}, done_t)
       Gọi push_experience() đẩy vào D (chỉ nạp, chưa cập nhật trọng số θ)

GIAI ĐOẠN 2: VÒNG LẶP HUẤN LUYỆN CHÍNH (CURRICULUM LEARNING)
  7. Với mỗi tập episode = 1 .. M:
       progress ← (episode - 1) / max(1, M - 1)
       Cấu hình mật độ giao thông:
         - Nếu progress < 0.25: traffic ← 0   (tập né vật cản tĩnh trước)
         - Ngược lại:           traffic ∈ {3, 6, 12} (chọn ngẫu nhiên)
       Cập nhật hệ số thăm dò: ε ← max(ε_min, 0.8 * (1 - progress)^1.8)
       obs_0, info_0 ← env.reset()
       φ_0 ← ExtractState(obs_0, info_0)   // Vector 68 chiều (18 radar 3 kênh + 50 kinematics)

       Lặp mỗi bước thời gian t cho đến khi terminated hoặc truncated:
         // a) Chọn hành động (Action Masking + ε-greedy)
         A_valid ← AvailableActions(info_t)   // Khóa 0 (Trái) & 2 (Phải) khi đang chuyển làn
         Với xác suất ε:
             Chọn ngẫu nhiên a_t ∈ A_valid
         Ngược lại:
             Tính Q_vals ← Q(φ_t, ·; θ)
             Nếu bật Safety Shield:
                 Q_vals ← ApplySafetyShield(Q_vals, sensors_t)
             a_t ← argmax_{a ∈ A_valid} Q_vals[a]

         // b) Thực thi bước môi trường và lưu kinh nghiệm
         obs_{t+1}, r_t, terminated, truncated, info_{t+1} ← env.step(a_t)
         φ_{t+1} ← ExtractState(obs_{t+1}, info_{t+1})
         done_t ← 1 nếu (terminated ∧ ¬truncated) ngược lại 0
         Lưu (φ_t, a_t, r_t, φ_{t+1}, done_t) vào D
         env_steps ← env_steps + 1

         // c) Cập nhật mạng Q (khi đủ min_buffer và đúng chu kỳ learn_freq)
         Nếu |D| ≥ min_buffer và (env_steps mod learn_freq == 0):
             Lấy mẫu ngẫu nhiên mini-batch {(φ_j, a_j, r_j, φ'_{j}, done_j)}_{j=1..B} từ D
             Với mỗi mẫu j (tính trong torch.no_grad()):
                 Nếu done_j == 1:
                     y_j ← r_j
                 Ngược lại:
                     y_j ← r_j + γ * max_{a'} Q(φ'_{j}, a'; θ)
             Tính mất mát MSE: L(θ) ← (1 / B) * Σ_j (y_j - Q(φ_j, a_j; θ))²
             Tính gradient ∇_θ L(θ), cắt tỉa gradient ||∇|| ≤ 10.0
             Cập nhật trọng số θ bằng Adam
             training_steps ← training_steps + 1

         φ_t ← φ_{t+1}, info_t ← info_{t+1}

       // d) Đánh giá định kỳ & Lưu Best Checkpoint (mỗi eval_freq = 10 tập)
       Nếu (episode mod eval_freq == 0) hoặc (episode == M):
           Đánh giá (ε = 0) trên tập validation cố định (traffic ∈ {0, 6, 12})
           val_score ← success_rate * 100 + mean_reward
           Nếu val_score > best_score:
               best_score ← val_score
               Lưu trọng số θ tốt nhất ra checkpoint dqn_model.pth

ĐẦU RA: Mô hình Q(φ, a; θ*) tốt nhất tại highway_project/models/dqn_model.pth
```

---

## 2. Ánh Xạ Mã Giả Với Hàm Trong Mã Nguồn

| Thành phần trong mã giả | Hàm / Lớp tương ứng | File |
| :--- | :--- | :--- |
| Mạng `Q(φ, a; θ)` | `QNetwork` | [`dqn_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/dqn_agent.py) |
| Bộ nhớ `ReplayBuffer D` | `ReplayBuffer` (`push`, `sample`) | [`dqn_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/dqn_agent.py) |
| `ExtractState(obs, info)` | `DQNAgent.extract_state()` | [`dqn_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/dqn_agent.py) |
| `AvailableActions(info)` | `DQNAgent.available_actions()` | [`dqn_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/dqn_agent.py) |
| `ApplySafetyShield()` | `DQNAgent._apply_safety_shield()` | [`dqn_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/dqn_agent.py) |
| Chọn hành động & lưu mẫu | `DQNAgent.act()`, `observe()` | [`dqn_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/dqn_agent.py) |
| Cập nhật Bellman & MSE | `DQNAgent.learn()` | [`dqn_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/dqn_agent.py) |
| Nạp mồi kinh nghiệm | `warmup_replay_buffer()` | [`train_dqn.py`](file:///d:/Hoc_Tang_Cuong/highway_project/training/train_dqn.py) |
| Đánh giá & lưu Best Checkpoint | `evaluate()`, `main()` | [`train_dqn.py`](file:///d:/Hoc_Tang_Cuong/highway_project/training/train_dqn.py) |
