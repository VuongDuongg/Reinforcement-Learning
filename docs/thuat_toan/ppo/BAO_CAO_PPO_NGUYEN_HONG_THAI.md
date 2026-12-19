# BÁO CÁO CÔNG VIỆC CÀI ĐẶT THUẬT TOÁN PPO-CLIP (THUẬT TOÁN 3)
## HỆ THỐNG ĐIỀU KHIỂN XE TỰ LÁI NÉ VẬT CẢN TRÊN CAO TỐC

- **Sinh viên thực hiện:** Nguyễn Hồng Thái
- **Mã sinh viên:** 2351170619
- **Lớp / Nhóm:** 65KTPM / Nhóm N1_65KTPM
- **Giảng viên hướng dẫn:** TS. Lê Nguyễn Tuấn Thành
- **Học phần:** Học tăng cường và ứng dụng

---

## 1. Mục tiêu và Nhiệm vụ được giao

Theo bảng phân công công việc của nhóm N1_65KTPM:
1. **Xây dựng class `PPOAgent`** trong `highway_project/algorithms/ppo_agent.py` sử dụng thư viện **PyTorch**.
2. **Cài đặt chuẩn công thức Clipped Surrogate Loss:**
   $$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$$
   với hệ số cắt $\epsilon = 0.2$.
3. **Tích hợp thuật toán tính lợi thế GAE (Generalized Advantage Estimation):**
   Cân bằng giữa độ chệch (bias) và phương sai (variance) với hệ số chiết khấu $\gamma = 0.99$ và hệ số lamda $\lambda = 0.95$.
4. **Lấy mẫu hành động bằng phân phối Categorical:**
   Hỗ trợ **Action Masking** cho 5 hành động rời rạc (tránh đổi làn khi đang dở dang hoặc rẽ ra khỏi mép đường).
5. **Tích hợp vào hệ thống chung của dự án:**
   - Script huấn luyện và đánh giá: `highway_project/training/train_ppo.py`.
   - Bộ kiểm thử tự động (Unit Tests): `highway_project/tests/test_ppo.py`.
   - Giao diện mô phỏng Pygame: Hỗ trợ cờ `--algo ppo` trong `highway_project/run.py`.
   - Checkpoint lưu trữ: `highway_project/models/ppo_model.pth`.
   - Báo cáo kết quả: `highway_project/results/ppo_report.json`.

---

## 2. Kiến trúc Mạng & Đặc tả Kỹ thuật (Đầu vào / Đầu ra)

### 2.1. Đầu vào (Input State Vector) — 68 chiều
Vector quan sát $s_t \in \mathbb{R}^{68}$ gồm 2 phần liên kết chặt chẽ:
1. **18 chiều cảm biến & radar tương đối (Ego-centric Sensors):**
   - Vị trí làn đường chuẩn hóa: $\text{lane\_norm} = \frac{\text{lane}}{\text{lanes\_count} - 1}$.
   - Tốc độ xe chuẩn hóa: $\frac{v}{30.0}$ (chuẩn hóa trên dải 0–108 km/h).
   - Cờ trạng thái đang đổi làn: $\text{changing} \in \{0.0, 1.0\}$.
   - Khoảng cách xe phía trước trên 3 làn (trái, hiện tại, phải): $\frac{\text{front\_gap}}{180.0}$.
   - Khoảng cách xe phía sau trên 3 làn (trái, hiện tại, phải): $\frac{\text{rear\_gap}}{180.0}$.
   - Tốc độ áp sát phía trước trên 3 làn: $\frac{\text{front\_closing}}{30.0}$.
   - Tốc độ áp sát phía sau trên 3 làn: $\frac{\text{rear\_closing}}{30.0}$.
   - Cờ cảnh báo nguy cơ: $\text{danger} = 1.0$ khi $\text{front\_gap} < 40\text{m}$ hoặc $\text{TTC} < 2.5\text{s}$.
   - Cờ làn đường trống: $\text{left\_clear}, \text{right\_clear} \in \{0.0, 1.0\}$.
2. **50 chiều quan sát môi trường (Surrounding Vehicles Observation):**
   - Ma trận phẳng $10 \times 5$ từ HighwayEnv biểu diễn 10 phương tiện gần nhất.
   - Mỗi phương tiện gồm 5 thuộc tính: $[\text{presence}, x, y, v_x, v_y]$.

### 2.2. Đầu ra (Output) của mô hình Actor-Critic
- **Mạng Actor ($\pi_\theta$):** Xuất ra vector 5 chiều (logits). Sau khi áp dụng Action Masking, đưa qua phân phối `Categorical(logits=...)` để lấy xác suất chọn 1 trong 5 hành động:
  - `0: LANE_LEFT` — Chuyển sang làn bên trái.
  - `1: IDLE` — Giữ nguyên làn và vận tốc hiện tại.
  - `2: LANE_RIGHT` — Chuyển sang làn bên phải.
  - `3: FASTER` — Tăng 1 nấc vận tốc (+5 m/s).
  - `4: SLOWER` — Giảm 1 nấc vận tốc (-5 m/s).
- **Mạng Critic ($V_\phi$):** Xuất ra 1 giá trị vô hướng thực $V(s) \in \mathbb{R}$, biểu diễn hàm giá trị kỳ vọng tích lũy phần thưởng từ trạng thái hiện tại.

---

## 3. Các Công thức Toán học Triển khai trong Code

### 3.1. Tỷ lệ xác suất cập nhật (Probability Ratio)
$$r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)} = \exp\left( \log \pi_\theta(a_t | s_t) - \log \pi_{\theta_{\text{old}}}(a_t | s_t) \right)$$

### 3.2. Clipped Surrogate Objective
$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$$
- Nếu $\hat{A}_t > 0$ (hành động tốt hơn mong đợi): Tỷ lệ $r_t$ bị giới hạn trên tại $1 + \epsilon = 1.2$, tránh tăng xác suất quá mức.
- Nếu $\hat{A}_t < 0$ (hành động kém hơn mong đợi): Tỷ lệ $r_t$ bị giới hạn dưới tại $1 - \epsilon = 0.8$, tránh phạt quá đà gây sập chính sách.

### 3.3. Generalized Advantage Estimation (GAE)
$$\delta_t^V = r_t + \gamma V(s_{t+1}) (1 - d_t) - V(s_t)$$
$$\hat{A}_t = \delta_t^V + (\gamma \lambda) (1 - d_t) \hat{A}_{t+1}$$
Chuẩn hóa lợi thế trên batch:
$$\hat{A}_t \leftarrow \frac{\hat{A}_t - \mu_A}{\sigma_A + 10^{-8}}$$

### 3.4. Hàm mất mát tổng hợp (Total Loss)
$$L^{TOTAL} = - L^{CLIP}(\theta) + c_1 \cdot L^V(\phi) - c_2 \cdot S[\pi_\theta]$$
Trong đó:
- $L^V(\phi) = \frac{1}{2} (V_\phi(s_t) - R_t)^2$ là sai số bình phương hàm giá trị Critic.
- $S[\pi_\theta] = - \sum_a \pi(a|s) \log \pi(a|s)$ là Entropy khuyến khích khám phá.
- Trọng số: $c_1 = 0.5$, $c_2 = 0.01$.

---

## 4. Hướng dẫn Chạy & Kiểm thử Code

### 4.1. Chạy Unit Tests tự động (Xác thực 100% PASS)
```powershell
.\.venv-highway\Scripts\python.exe -m unittest highway_project.tests.test_ppo
```
*(Kết quả: 6/6 bài kiểm thử PPO chuyên sâu đều PASS).*

### 4.2. Chạy giao diện mô phỏng xe tự lái với PPO
```powershell
.\CHAY_MOI_TRUONG.cmd --algo ppo
```
*(Hoặc gõ lệnh trực tiếp: `.\.venv-highway\Scripts\python.exe -m highway_project.run --algo ppo --mode agent`)*.

---

## 5. BỘ CÂU HỎI & TRẢ LỜI PHẢN BIỆN (KHI THẦY HỎI)

### Câu 1: Em hãy trình bày đầu vào (Input) và đầu ra (Output) của mô hình PPO?
**Trả lời:**
- **Đầu vào (Input):** Là một vector trạng thái gồm **68 chiều**. Gồm:
  - **18 chiều cảm biến & radar**: Vị trí làn hiện tại, vận tốc, trạng thái đổi làn, khoảng cách trước/sau và tốc độ khép khoảng cách trên cả 3 làn (trái, giữa, phải), cờ báo nguy cơ va chạm và cờ làn đường trống.
  - **50 chiều môi trường xung quanh**: Biểu diễn thông tin không gian (tọa độ $x, y$, vận tốc $v_x, v_y$, cờ hiện diện) của 10 phương tiện lân cận xe mình.
- **Đầu ra (Output):** 
  - Mạng **Actor** xuất ra phân phối xác suất trên **5 hành động rời rạc**: Rẽ trái (0), Giữ làn (1), Rẽ phải (2), Tăng tốc (3), Giảm tốc (4).
  - Mạng **Critic** xuất ra **1 giá trị vô hướng $V(s)$** ước lượng giá trị tích lũy kỳ vọng tương lai từ trạng thái $s$.

---

### Câu 2: Tại sao em lại chọn PPO-Clip thay vì Policy Gradient cổ điển (REINFORCE) hay DQN?
**Trả lời:**
1. **So với REINFORCE:** Policy Gradient cổ điển cập nhật chính sách dựa trên toàn bộ quỹ đạo (Monte Carlo), có phương sai (variance) rất lớn và bước nhảy chính sách không bị khống chế. Trong bài toán xe tự lái, nếu một bước nhảy gradient quá lớn làm xác suất né vật cản giảm mạnh, mô hình sẽ bị "sập chính sách" (policy collapse) và không bao giờ phục hồi được. PPO dùng cơ chế **Clipped Surrogate Objective** chặn bước nhảy trong khoảng $[1-\epsilon, 1+\epsilon]$, giúp quá trình học ổn định và an toàn.
2. **So với DQN:** DQN là thuật toán Off-policy dựa trên giá trị (Value-based), phụ thuộc nhiều vào Replay Buffer lớn và hàm $Q(s,a)$ dễ bị phóng đại giá trị (overestimation bias). PPO là On-policy Actor-Critic học trực tiếp chính sách $\pi(a|s)$, lấy mẫu linh hoạt qua phân phối xác suất và hỗ trợ cân bằng bias-variance thông qua GAE.

---

### Câu 3: Cơ chế Clip trong PPO-Clip hoạt động như thế nào? Tại sao cần hàm `min`?
**Trả lời:**
- Công thức: $L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$.
- Tỷ lệ $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$.
- Cơ chế `clip` giới hạn $r_t(\theta)$ trong đoạn $[1-\epsilon, 1+\epsilon]$ (với $\epsilon = 0.2$).
- **Tại sao cần hàm `min`?** 
  - Hàm `min` đóng vai trò là một **chận dưới bi quan (pessimistic lower bound)**.
  - Khi hành động mang lại lợi thế dương ($\hat{A}_t > 0$), nếu chính sách mới làm tăng xác suất hành động đó vượt quá $1 + \epsilon = 1.2$, hàm `min` sẽ lấy giá trị bị cắt ($1.2 \hat{A}_t$), ngăn không cho thuật toán cập nhật quá tham lam.
  - Khi hành động mang lại lợi thế âm ($\hat{A}_t < 0$), nếu xác suất bị giảm quá mạnh xuống dưới $1 - \epsilon = 0.8$, hàm `min` sẽ lấy giá trị không cắt để đảm bảo hình phạt không bị triệt tiêu, nhưng không làm nổ gradient.

---

### Câu 4: GAE (Generalized Advantage Estimation) là gì và tại sao lại dùng trong PPO?
**Trả lời:**
- GAE là thuật toán tính lợi thế $\hat{A}_t$ kết hợp giữa **TD-error ($\lambda = 0$)** và **Monte Carlo return ($\lambda = 1$)**.
- Công thức: $\hat{A}_t = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}^V$, với $\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$.
- **Lý do dùng:** 
  - Nếu chỉ dùng TD-error thông thường ($\lambda = 0$), độ chệch (bias) cao vì phụ thuộc nhiều vào mạng Critic chưa chuẩn xác ở giai đoạn đầu.
  - Nếu dùng Monte Carlo ($\lambda = 1$), phương sai (variance) rất cao do môi trường giao thông biến thiên ngẫu nhiên liên tục.
  - Đặt $\gamma = 0.99$ và $\lambda = 0.95$ giúp GAE đạt được điểm dung hòa tối ưu giữa bias và variance, giúp mạng Actor nhận được tín hiệu gradient chuẩn xác để hội tụ nhanh.

---

### Câu 5: Em giải quyết vấn đề Action Masking như thế nào khi xe đang chuyển làn?
**Trả lời:**
- Trong `PPOAgent`, em xây dựng hàm `available_actions(info)`.
- Khi xe đang trong quá trình chuyển làn (`sensors.get("changing") == True`), hành động rẽ trái (0) và rẽ phải (2) sẽ bị loại bỏ khỏi danh sách hành động hợp lệ, chỉ cho phép Giữ làn (1), Tăng tốc (3), Giảm tốc (4).
- Ở mức mạng nơ-ron: Với các hành động bị cấm, logit trước khi đưa vào hàm Softmax/Categorical được gán bằng giá trị cực âm ($-10^8$). Khi đó, xác suất của hành động bị cấm xấp xỉ bằng $0$, triệt tiêu hoàn toàn hiện tượng xe vừa rẽ dở đã ngoặt sang hướng ngược lại gây lật xe hoặc va chạm.

---

### Câu 6: Làm thế nào em đánh giá được mô hình PPO sau khi huấn luyện?
**Trả lời:**
- Em xây dựng hàm `evaluate()` trong `train_ppo.py`.
- Đánh giá trên tập các seed độc lập (không trùng với seed lúc train) và trên **3 cấp độ giao thông**:
  - Giao thông vắng ($0$ xe).
  - Giao thông bình thường ($6$ xe).
  - Giao thông dày đặc ($12$ xe).
- Khi đánh giá, agent chuyển sang chế độ **Deterministic** (`deterministic=True`), chọn hành động có logit cao nhất thay vì lấy mẫu ngẫu nhiên, để đo lường chính xác năng lực né vật cản và bám đường của mô hình.
