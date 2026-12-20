# Thuật Toán Episodic Semi-gradient SARSA (Mạng Nơ-ron PyTorch) — Xe Tự Hành Né Vật Cản

> **Thuật toán 2 — Thành viên phụ trách:** Ngô Tuấn Anh (MSV: `2351170570`)  
> **Nhóm thực hiện:** Nhóm 1 - Lớp 65KTPM - Đại học Thủy Lợi  
> **Nguồn lý thuyết & mã giả chuẩn:** Richard S. Sutton & Andrew G. Barto (2nd Edition), *Reinforcement Learning: An Introduction*, **Section 10.1 — Episodic Semi-gradient Sarsa for Estimating $\hat{q} \approx q_*$ (trang 244)**  
> **Nền tảng tích hợp:** `highway_project/` (Python + PyTorch + Gymnasium + Highway-Env + Pygame 60 FPS)

---

## 1. Giới Thiệu & Lý Do Chọn Episodic Semi-gradient SARSA

**Episodic Semi-gradient SARSA** là phiên bản nâng cấp trực tiếp từ **SARSA dạng bảng** (Mục 6.4) lên **xấp xỉ hàm bằng mạng nơ-ron sâu** (Mục 10.1, Sutton & Barto). Thay vì lưu bảng $Q[s, a]$ rời rạc, tác nhân sử dụng một mạng nơ-ron khả vi $\hat{q}(s, a, \mathbf{w})$ để nhận trực tiếp vector trạng thái liên tục từ cảm biến radar.

Trong bài toán xe tự hành né chướng ngại vật trên cao tốc (`LaneObstacleEnv`), **Episodic Semi-gradient SARSA** được lựa chọn vì **4 lý do cốt lõi**:

1. **Giữ trọn bản chất an toàn On-policy của SARSA:**  
   Khác với DQN (Off-policy, luôn cập nhật theo $\max_{a'} Q(S', a')$ giả định hành động tương lai hoàn hảo), **Semi-gradient SARSA cập nhật trực tiếp theo hành động $A'$ mà xe thực sự chọn** bằng chính sách $\epsilon$-greedy. Điều này tạo thành cặp đối sánh học thuật rõ nét trong nhóm: **Off-policy Deep RL (DQN 2013)** vs **On-policy Deep RL (Semi-gradient SARSA)**.
2. **Xử lý trạng thái liên tục mượt mà trên 2..6 làn và dải tốc độ 54–108 km/h:**  
   Mạng nơ-ron đọc trực tiếp vector đặc trưng liên tục 22 chiều theo góc nhìn Ego (`[Ego, Làn trái, Làn hiện tại, Làn phải]`), không bị mất thông tin do chia ô thô như bảng Q rời rạc.
3. **100% tự học từ phần thưởng môi trường — không cài luật né viết sẵn:**  
   Khác với các phương pháp chèn tầng heuristic `if-else` trong `act()`, toàn bộ hành vi tăng tốc bám sát `90–108 km/h` trên đường thoáng và chuyển làn né xe hỏng đều do trọng số mạng $\mathbf{w}$ tự học qua cập nhật bán đạo hàm.
4. **Cài đặt khớp 1-đối-1 từng dòng với khung mã giả sách giáo khoa Sutton & Barto (Mục 10.1, trang 244):**  
   Sử dụng `torch.optim.SGD` và hàm mất mát $\mathcal{L}(\mathbf{w}) = \frac{1}{2}\big(\text{stop\_grad}(y) - \hat{q}(S, A, \mathbf{w})\big)^2$ nên bước cập nhật gradient khớp chính xác từng dấu phép toán với công thức $\mathbf{w} \leftarrow \mathbf{w} + \alpha [y - \hat{q}(S, A, \mathbf{w})] \nabla \hat{q}(S, A, \mathbf{w})$.

---

## 2. Cơ Sở Toán Học & Khung Mã Giả Chuẩn (Sutton & Barto, Mục 10.1, tr. 244)

### 2.1. Quy Tắc Cập Nhật Bán Đạo Hàm (Semi-gradient Update)

Tại mỗi bước $t$, tác nhân thực hiện hành động $A_t$ tại trạng thái $S_t$, quan sát phần thưởng $R_{t+1}$ và trạng thái kế tiếp $S_{t+1}$:

* **Nếu $S_{t+1}$ là trạng thái kết thúc vật lý (va chạm hoặc cán đích):**
  $$\mathbf{w} \leftarrow \mathbf{w} + \alpha \Big[ R_{t+1} - \hat{q}(S_t, A_t, \mathbf{w}) \Big] \nabla_{\mathbf{w}} \hat{q}(S_t, A_t, \mathbf{w})$$
* **Nếu $S_{t+1}$ chưa kết thúc:** chọn $A_{t+1} \sim \pi_{\epsilon}(\cdot \mid S_{t+1}, \mathbf{w})$ rồi cập nhật:
  $$\mathbf{w} \leftarrow \mathbf{w} + \alpha \Big[ \underbrace{R_{t+1} + \gamma\, \hat{q}(S_{t+1}, A_{t+1}, \mathbf{w})}_{\text{Mục tiêu TD (đã chặn gradient)}} - \hat{q}(S_t, A_t, \mathbf{w}) \Big] \nabla_{\mathbf{w}} \hat{q}(S_t, A_t, \mathbf{w})$$

**Vì sao gọi là "bán đạo hàm" (Semi-gradient)?**  
Khi lấy đạo hàm theo $\mathbf{w}$, mục tiêu $y = R_{t+1} + \gamma\, \hat{q}(S_{t+1}, A_{t+1}, \mathbf{w})$ được xem là hằng số (đặt trong `torch.no_grad()`), nên gradient chỉ truyền ngược qua $\hat{q}(S_t, A_t, \mathbf{w})$, **không** truyền qua $\hat{q}(S_{t+1}, A_{t+1}, \mathbf{w})$.

### 2.2. Khung Mã Giả Gốc (Sutton & Barto, 2nd Ed., trang 244)

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Episodic Semi-gradient Sarsa for Estimating q̂ ≈ q*                         │
│                                                                            │
│ Input: a differentiable action-value function parameterization q̂: S×A×R^d→R│
│ Algorithm parameters: step size α > 0, small ε > 0                         │
│ Initialize value-function weights w ∈ R^d arbitrarily                      │
│                                                                            │
│ Loop for each episode:                                                     │
│   S, A ← initial state and action of episode (e.g., ε-greedy)              │
│   Loop for each step of episode:                                           │
│     Take action A, observe R, S'                                           │
│     If S' is terminal:                                                     │
│       w ← w + α [R − q̂(S, A, w)] ∇q̂(S, A, w)                              │
│       Go to next episode                                                   │
│     Choose A' as a function of q̂(S', ·, w) (e.g., ε-greedy)                │
│     w ← w + α [R + γ q̂(S', A', w) − q̂(S, A, w)] ∇q̂(S, A, w)              │
│     S ← S'                                                                 │
│     A ← A'                                                                 │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Kiến Trúc Mạng Nơ-ron, Đầu Vào & Đầu Ra

### 3.1. Đầu Vào: Vector Đặc Trưng Liên Tục 22 Chiều Theo Góc Nhìn Ego

Phương thức `SarsaAgent.extract_state(info)` chuyển dữ liệu radar 180 m thành vector liên tục $\mathbf{x}(S) \in \mathbb{R}^{22}$ chuẩn hóa gọn trong $[-1, 1]$ (hỗ trợ động mọi số làn từ **2 đến 6 làn**):

| Nhóm đặc trưng | Số chiều | Thành phần chi tiết |
| :--- | :---: | :--- |
| **Trạng thái xe Ego** | 5 | Vị trí làn chuẩn hóa `lane / (L - 1)`, vận tốc chuẩn hóa `speed / 30`, cờ tốc độ thấp (`< 12 m/s`), cờ tốc độ cao (`≥ 26 m/s`), cờ đang chuyển làn `changing`. |
| **Kênh Làn trái (`lane - 1`)** | 6 | Tồn tại làn (`0/1`), `front_gap / 180`, độ gần hàm mũ `exp(-fg/35)`, độ gần sau `exp(-rg/25)`, rủi ro TTC liên tục, cờ khoảng trống an toàn để nhập làn. |
| **Kênh Làn hiện tại (`lane`)** | 5 | `front_gap / 180`, `exp(-fg/35)`, độ sát khẩn cấp `exp(-fg/12)`, rủi ro TTC phía trước, tốc độ tiến lại chuẩn hóa `front_closing / 30`. |
| **Kênh Làn phải (`lane + 1`)** | 6 | Cấu trúc đối xứng hoàn toàn với kênh làn trái (`lane + 1`). Nếu ở làn biên không tồn tại làn cạnh, kênh trả về `[0, 0, 1, 1, 1, 0]`. |

### 3.2. Kiến Trúc Mạng `SarsaNetwork` (PyTorch)

```text
Input x(S) ∈ R^22
  → Linear(22, 64) → LayerNorm(64) → ReLU
  → Linear(64, 64) → LayerNorm(64) → ReLU
  → Linear(64, 5)  → q̂(S, a, w) cho 5 hành động [0..4]
```

* **`LayerNorm(64)` + `ReLU`:** `LayerNorm` hoạt động chuẩn xác ở `batch_size = 1` (khác với `BatchNorm`), giúp chuẩn gradient ổn định trong cập nhật online 1-bước, còn `ReLU` tạo kích hoạt thưa giúp hạn chế ghi đè trọng số giữa trạng thái đường thoáng và trạng thái có vật cản.
* **Khởi tạo đầu ra gần 0 (`Uniform[-0.01, 0.01]`):** mô phỏng sát giả thiết khởi tạo $\hat{q}(s, a, \mathbf{w}) \approx 0$ trong sách giáo khoa.
* **Đầu ra:** 5 giá trị hành động ứng với `0: LANE_LEFT`, `1: IDLE`, `2: LANE_RIGHT`, `3: FASTER`, `4: SLOWER`, chọn bằng $\epsilon$-greedy sau Action Masking biên làn (`available(info)`).

---

## 4. So Sánh Với Q-Learning & DQN 2013 Trong Dự Án

| Tiêu chí | Q-Learning (`q_agent.py`) | **Semi-gradient SARSA (`sarsa_agent.py` — Ngô Tuấn Anh)** | DQN 2013 (`dqn_agent.py` — Dương Quốc Vượng) |
| :--- | :--- | :--- | :--- |
| **Trường phái học** | Off-policy Tabular TD | **On-policy Deep TD (Sutton & Barto Mục 10.1)** | Off-policy Deep RL (Mnih et al., 2013) |
| **Bộ xấp xỉ hàm** | Bảng rời rạc `648 × 5` | **Mạng PyTorch `22 → 64 → 64 → 5` (`LayerNorm + ReLU`)** | Mạng PyTorch `68 → 128 → 128 → 5` (`ReLU`) |
| **Cơ chế cập nhật** | Bảng $Q$, dùng $\max_{a'} Q(s', a')$ | **Online 1-bước SGD, dùng $\hat{q}(S', A', \mathbf{w})$ (On-policy)** | Mini-batch Replay Buffer (50.000), dùng $\max_{a'} Q(s', a'; \theta)$ |
| **File trọng số** | `models/q_table.npz` | **`models/sarsa_model.pth`** | `models/dqn_model.pth` |
| **Luật né viết sẵn** | Không | **Không (100% mạng tự học)** | Có tầng Safety Shield trong `act()` |
| **Kết quả chuẩn (0 / 6 / 12 xe)** | 0% / 0% / 10% | **100% / 100% / 100% (0% va chạm, 89.4–99.3 km/h, 1.0–1.1 đổi làn)** | 100% / 100% / 100% |

---

## 5. Kết Quả Thực Nghiệm & Hướng Dẫn Chạy

### 5.1. Đánh Giá Chuẩn Trên 3 Mức Giao Thông (10 Seed Độc Lập `1.000.000..1.000.009`, `1000 m`, `ε = 0.0`)

Huấn luyện **260 episodes** (`35.564` bước cập nhật SGD online, $\alpha: 0.002 \to 0.0003$, $\gamma = 0.94$) theo curriculum đa kịch bản (`2–4 làn`, `0–18 xe`, vận tốc xuất phát `54–108 km/h`):

| Mức giao thông (10 episodes/mức) | Trước học (`before`) | Sau học Semi-gradient SARSA (`after`) | Tỷ lệ va chạm | Vận tốc trung bình | Đổi làn TB / 1000 m |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0 xe** (chỉ xe hỏng) | 0% | **100%** | **0%** | **99.3 km/h** | **1.0 lần** |
| **6 xe** | 0% | **100%** | **0%** | **94.7 km/h** | **1.0 lần** |
| **12 xe** | 0% | **100%** | **0%** | **89.4 km/h** | **1.1 lần** |

### 5.2. Kiểm Thử Mở Rộng Trên Toàn Bộ 21 Cấu Hình Menu Cài Đặt (`105` lượt chạy, `1000 m`, `2` vật cản ngẫu nhiên)

* **0/105 lượt hết giờ (`0%` timeout)** trên toàn bộ 21 cấu hình.
* **Khả năng bám tốc độ cao:** khi chọn `54 / 72 / 90 / 108 km/h` (3 làn, 8 xe), tốc độ trung bình tăng đều **`70.3 → 79.2 → 86.1 → 89.1 km/h`** (đỉnh lên tới **`107.9 km/h`**), đạt **`100%` (5/5)** ở các mức `54`, `90` và `108 km/h`, chỉ `0.8–1.4` lần đổi làn/1000 m.
* **Các kịch bản khó đạt `100%` (5/5), `0` va chạm:** `6 làn (20 xe)`, `Đường vắng (0 xe)`, `Preset 3 (5 làn · 38 xe · Nhanh · 86.4 km/h)`, `Preset 4 (4 làn · 0 xe)`, và cấu hình `4 làn · Dày đặc 38 xe · 108 km/h · Nhanh` (`81.6 km/h`, đỉnh `106.9 km/h`, `1.2` lần đổi làn).
* **Kịch bản hẹp `Preset 1 (2 làn · 8 xe · 90 km/h)`:** đạt **`80%` (4/5)**, tốc độ TB `85.7 km/h`, chỉ `0.6` lần đổi làn.

### 5.3. Lệnh Huấn Luyện, Kiểm Thử & Chạy Mô Phỏng

```powershell
# 1. Huấn luyện mạng Semi-gradient SARSA (lưu models/sarsa_model.pth và results/sarsa_report.json)
.\.venv-highway\Scripts\python.exe -m highway_project.train_sarsa --episodes 260

# 2. Chỉ chạy đánh giá lại mô hình đã lưu
.\.venv-highway\Scripts\python.exe -m highway_project.train_sarsa --evaluate-only

# 3. Chạy mô phỏng trực quan Pygame 60 FPS với Semi-gradient SARSA
.\.venv-highway\Scripts\python.exe -m highway_project.run --algo sarsa --mode agent --auto-reset

# 4. Chạy bộ 5 unit tests kiểm chứng toán học & tích hợp
.\.venv-highway\Scripts\python.exe -m unittest highway_project.tests.test_sarsa
```
