# Thuật toán REINFORCE (Monte-Carlo Policy-Gradient Control)

Tài liệu này mô tả thuật toán **REINFORCE (Monte-Carlo Policy-Gradient Control)** được tích hợp vào dự án điều khiển xe tự hành né vật cản, thay thế hoàn toàn mô hình luật cứng (if-else) trước đây bằng mô hình học tăng cường sâu (Deep Reinforcement Learning) trên nền tảng **PyTorch**.

---

## 1. Bản chất thuật toán (Nhánh Policy-Based)

Khác với nhánh *Value-Based* (`Q-Learning`, `DQN`, `DDQN`) gián tiếp học giá trị $Q(s, a)$ rồi mới suy ra hành động bằng $\arg\max_a Q(s,a)$, **REINFORCE** học **trực tiếp mạng chính sách** $\pi(a \mid s, \theta)$:

- **Đầu vào:** Véc-tơ trạng thái 68 chiều (50 đặc trưng ma trận động học các xe lân cận + 18 đặc trưng cảm biến khoảng cách và tốc độ tiếp cận trên 3 làn đường).
- **Đầu ra:** Phân phối xác suất qua hàm **Softmax** cho 5 hành động rời rạc:
  `0: LANE_LEFT`, `1: IDLE`, `2: LANE_RIGHT`, `3: FASTER`, `4: SLOWER`.
- **Cơ chế học Monte-Carlo theo từng tập (episodic):** Tác nhân lái xe hết một tập để thu trọn quỹ đạo thực tế, tính tổng phần thưởng chiết khấu từ mỗi thời điểm về cuối chặng ($G_t$), rồi tăng xác suất cho các quyết định dẫn tới kết quả tốt và giảm xác suất cho các quyết định dẫn tới va chạm hoặc phanh đứng.

---

## 2. Mã giả chuẩn Sutton & Barto và giải thích tiếng Việt

### Mã giả gốc (Sutton & Barto — *REINFORCE: Monte-Carlo Policy-Gradient Control*)

```text
Input: a differentiable policy parameterization pi(a | s, theta)
Algorithm parameter: step size alpha > 0, discount factor gamma in (0, 1]
Initialize policy parameter theta in R^d'

Loop forever (for each episode):
    Generate an episode S_0, A_0, R_1, ..., S_{T-1}, A_{T-1}, R_T, following pi(. | ., theta)
    Loop for each step of the episode t = 0, 1, ..., T - 1:
        G <- sum_{k = t + 1}^{T} gamma^{k - t - 1} R_k
        theta <- theta + alpha * (G - b(S_t)) * grad_theta ln pi(A_t | S_t, theta)
```

*(Trong triển khai thực tế của dự án, dùng thêm hàm giá trị trạng thái $b(S_t) = V_\phi(S_t)$ làm Baseline để giảm phương sai giữa các quỹ đạo mà vẫn giữ nguyên hướng kỳ vọng gradient không chệch.)*

### Diễn giải từng bước bằng tiếng Việt

1. **Đầu vào & khởi tạo:**
   - Xây dựng mạng nơ-ron chính sách khả vi $\pi(a \mid s, \theta)$ (`PolicyNetwork`: `68 -> 128 -> 128 -> 5` kèm Softmax) và mạng ước lượng giá trị trạng thái nền $V_\phi(s)$ (`ValueNetwork`: `68 -> 128 -> 128 -> 1`).
   - Chọn tốc độ học $\alpha > 0$ cho trình tối ưu Adam và hệ số chiết khấu $\gamma = 0.96$.
2. **Lặp qua từng tập huấn luyện (Episode):**
   - Tác nhân quan sát trạng thái $S_t$, che các hành động chuyển làn không hợp lệ khi xe đang chuyển làn dở hoặc đang ở mép đường, rồi lấy mẫu hành động $A_t \sim \pi(\cdot \mid S_t, \theta)$ để chạy hết tập đến khi về đích hoặc kết thúc.
   - Ghi nhận toàn bộ quỹ đạo $(S_0, A_0, R_1, \dots, S_{T-1}, A_{T-1}, R_T)$.
3. **Tính tổng phần thưởng chiết khấu Monte-Carlo tại mỗi bước $t$:**
   $$G_t = \sum_{k=t+1}^{T} \gamma^{k-t-1} R_k = R_{t+1} + \gamma G_{t+1}$$
4. **Tính phần thưởng vượt trội (Advantage) và cập nhật tham số:**
   - Cập nhật mạng $V_\phi(S_t)$ theo sai số bình phương trung bình so với $G_t$, rồi tính lợi thế $A_t^{\text{adv}} = G_t - V_\phi(S_t)$.
   - Cập nhật tham số chính sách $\theta$ theo hướng tăng $\ln \pi(A_t \mid S_t, \theta)$ tỉ lệ với $A_t^{\text{adv}}$ (trong PyTorch là tối thiểu hóa hàm mất mát $-\ln \pi(A_t \mid S_t, \theta) \cdot A_t^{\text{adv}} - \beta H(\pi)$ kèm cắt ngưỡng gradient).

---

## 3. Ánh xạ 1-1 từ mã giả sang mã nguồn

| Thành phần trong mã giả / lý thuyết | Hàm / Lớp trong mã nguồn | Vị trí |
| --- | --- | --- |
| Chính sách $\pi(a \mid s, \theta)$ | `PolicyNetwork` (`68 -> 128 -> 128 -> 5`, Softmax) | [reinforce_agent.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/algorithms/reinforce_agent.py#L56-L83) |
| Hàm Baseline $b(S_t) = V_\phi(S_t)$ | `ValueNetwork` | [reinforce_agent.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/algorithms/reinforce_agent.py#L85-L96) |
| Trích xuất đặc trưng $S_t$ (68 chiều) & che hành động | `ReinforceAgent.extract_state`, `available_actions`, `_masked_logits` | [reinforce_agent.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/algorithms/reinforce_agent.py#L151-L184) |
| Lấy mẫu $A_t \sim \pi(\cdot \mid S_t, \theta)$ / suy luận tất định | `ReinforceAgent.act` (`Categorical.sample()` / `argmax`) | [reinforce_agent.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/algorithms/reinforce_agent.py#L186-L209) |
| Lưu bước quỹ đạo $(S_t, A_t, R_{t+1})$ | `ReinforceAgent.observe` | [reinforce_agent.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/algorithms/reinforce_agent.py#L211-L227) |
| Tính ngược $G_t = R_{t+1} + \gamma G_{t+1}$ | `ReinforceAgent.compute_returns` | [reinforce_agent.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/algorithms/reinforce_agent.py#L229-L237) |
| Cập nhật $\phi$ và $\theta$ theo Policy Gradient | `ReinforceAgent.learn_batch` / `_update_policy` / `learn_episode` | [reinforce_agent.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/algorithms/reinforce_agent.py#L244-L328) |
| Khởi động chính sách (Behavior Cloning warm-start) | `warmup_policy_from_teacher` | [train_reinforce.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/training/train_reinforce.py#L42-L137) |
| Vòng lặp huấn luyện theo lộ trình độ khó (Curriculum) | `run_one_episode` & `main` | [train_reinforce.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/training/train_reinforce.py#L187-L370) |

---

## 4. Kết quả thực nghiệm đã đo trên môi trường kiểm thử

Kết quả đánh giá từ tệp báo cáo [reinforce_report.json](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/results/reinforce_report.json) sau khi huấn luyện `48 episodes` (`5602` bước tương tác môi trường, batch `4` episodes, đánh giá trên `5` tập seed độc lập `1000000..1000004` cho mỗi mật độ xe):

| Mật độ xe (`traffic`) | Trước huấn luyện (Hoàn thành / Va chạm) | Sau huấn luyện (Hoàn thành / Va chạm) | Phần thưởng trung bình | Vận tốc trung bình |
| --- | --- | --- | --- | --- |
| `0` (Đường vắng + vật cản) | `0.0%` / `100.0%` | **`100.0%`** / `0.0%` | `+19.83` | `99.76 km/h` |
| `6` (Mật độ vừa + vật cản) | `0.0%` / `100.0%` | **`40.0%`** / `60.0%` | `-3.76` | `83.40 km/h` |
| `12` (Đông xe + vật cản) | `0.0%` / `100.0%` | **`60.0%`** / `40.0%` | `+3.77` | `88.47 km/h` |

*Kiểm thử đơn vị*: [test_reinforce.py](file:///d:/hoc_tang_cuong/Reinforcement-Learning/highway_project/tests/test_reinforce.py) đạt **5/5 test đạt yêu cầu** (kiểm tra tổng xác suất Softmax, công thức chiết khấu $G_t$, che hành động khi chuyển làn, cập nhật trọng số sau `learn_episode`, và lưu/nạp mô hình `.pth`).

---

## 5. Cách chạy nhanh

- **Chạy mô phỏng trực quan bằng mô hình REINFORCE:**
  Nhấn đúp [CHAY_REINFORCE.cmd](file:///d:/hoc_tang_cuong/Reinforcement-Learning/CHAY_REINFORCE.cmd) hoặc chạy lệnh:
  ```powershell
  .\.venv-highway\Scripts\python.exe -m highway_project.run --algo reinforce --mode agent
  ```
- **Chạy qua menu khởi động chung (chọn mục `[3]`):**
  ```powershell
  .\.venv-highway\Scripts\python.exe -m highway_project.launcher
  ```
- **Huấn luyện lại mô hình REINFORCE từ đầu:**
  ```powershell
  .\.venv-highway\Scripts\python.exe -m highway_project.training.train_reinforce --episodes 60 --eval-episodes 5
  ```
- **Chạy kiểm thử đơn vị:**
  ```powershell
  .\.venv-highway\Scripts\python.exe -m unittest highway_project.tests.test_reinforce
  ```
