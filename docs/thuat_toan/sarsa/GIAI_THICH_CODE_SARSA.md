# GIẢI THÍCH CHI TIẾT MÃ NGUỒN & KỊCH BẢN BÁO CÁO EPISODIC SEMI-GRADIENT SARSA

> **Thuật toán 2 — Thành viên phụ trách:** Ngô Tuấn Anh (MSV: `2351170570`)  
> **Nhóm thực hiện:** Nhóm 1 - Lớp 65KTPM - Đại học Thủy Lợi  
> **Chuẩn mã giả đối chiếu 1-đối-1:** Sutton & Barto (2nd Ed.), **Section 10.1 — Episodic Semi-gradient Sarsa for Estimating $\hat{q} \approx q_*$ (trang 244)**  
> **Mã nguồn lõi:**
> * [`highway_project/algorithms/sarsa_agent.py`](file:///d:/PTAPP/Reinforcement-Learning/highway_project/algorithms/sarsa_agent.py) (`SarsaNetwork`, `SarsaAgent` — trích xuất 22 đặc trưng liên tục, $\epsilon$-greedy, cập nhật bán đạo hàm SGD, lưu/nạp `.pth`)
> * [`highway_project/training/train_sarsa.py`](file:///d:/PTAPP/Reinforcement-Learning/highway_project/training/train_sarsa.py) (Vòng lặp Episodic Semi-gradient SARSA 1-đối-1 sách giáo khoa & đánh giá độc lập)
> * [`highway_project/tests/test_sarsa.py`](file:///d:/PTAPP/Reinforcement-Learning/highway_project/tests/test_sarsa.py) (Bộ 5 unit tests kiểm chứng khớp toán học cập nhật trọng số $\mathbf{w}$ & đa làn 2..6)

---

## 1. ĐỐI CHIẾU 1-ĐỐI-1 GIỮA MÃ GIẢ SÁCH GIÁO KHOA VÀ MÃ THẬT

| Bước trong khung mã giả Sutton & Barto (Mục 10.1, tr. 244) | Dòng code thật tương ứng |
| :--- | :--- |
| `Input: differentiable parameterization q̂(s, a, w)` | `self.q_net = SarsaNetwork(22, [64, 64], 5)` (`sarsa_agent.py`, dòng 35–64 & 96) |
| `Initialize value-function weights w ∈ R^d arbitrarily` | Khởi tạo Kaiming/Uniform trong `SarsaNetwork.__init__` + `torch.optim.SGD` (`sarsa_agent.py`, dòng 51–62 & 99) |
| `Loop for each episode:` | `for episode in range(args.episodes):` (`train_sarsa.py`, dòng 159) |
| `S, A ← initial state and action of episode (ε-greedy)` | `state = agent.extract_state(info)` $\to$ `action = agent.choose_action(state, agent.available(info))` (`train_sarsa.py`, dòng 210–211) |
| `Loop for each step of episode:` | `while True:` (`train_sarsa.py`, dòng 217) |
| `Take action A, observe R, S'` | `next_obs, reward, terminated, truncated, next_info = env.step(action)` (`train_sarsa.py`, dòng 219) |
| `If S' is terminal: w ← w + α [R − q̂(S,A,w)] ∇q̂(S,A,w); Go to next episode` | `if terminated and not truncated: agent.learn(state, action, reward, terminated=True); break` (`train_sarsa.py`, dòng 225–229) |
| `Choose A' as a function of q̂(S', ·, w) (ε-greedy)` | `next_state = agent.extract_state(next_info)` $\to$ `next_action = agent.choose_action(next_state, agent.available(next_info))` (`train_sarsa.py`, dòng 232–233) |
| `w ← w + α [R + γ q̂(S',A',w) − q̂(S,A,w)] ∇q̂(S,A,w)` | `agent.learn(state, action, reward, next_state, next_action, terminated=False)` (`train_sarsa.py`, dòng 236–243 & `sarsa_agent.py`, dòng 225–267) |
| `S ← S'; A ← A'` | `state, action = next_state, next_action` (`train_sarsa.py`, dòng 247) |

---

## 2. GIẢI THÍCH CHI TIẾT TỪNG KHỐI CODE TRONG `sarsa_agent.py`

### 2.1. Kiến trúc mạng nơ-ron `SarsaNetwork` (dòng 35–64)
```python
class SarsaNetwork(nn.Module):
    def __init__(self, input_dim=22, hidden_dims=[64, 64], output_dim=5):
        super().__init__()
        # Mỗi tầng ẩn: Linear -> LayerNorm -> ReLU
        # Tầng đầu ra: Linear(64, 5) khởi tạo nhỏ Uniform[-0.01, 0.01]
```
* **Ý nghĩa:** Xây dựng hàm xấp xỉ khả vi $\hat{q}(S, \cdot, \mathbf{w})$ nhận vector 22 chiều và trả về 5 giá trị $Q$ ứng với 5 hành động.
* **Lý do dùng `LayerNorm` + `ReLU`:** Trong Semi-gradient SARSA online (cập nhật từng bước `batch_size = 1`), `LayerNorm` ổn định phân bố kích hoạt mà không cần thống kê theo batch như `BatchNorm`, còn `ReLU` giúp cô lập đặc trưng giữa trạng thái đường thoáng và trạng thái gặp vật cản, tránh hiện tượng quên thảm họa (*catastrophic forgetting*).

### 2.2. Trích xuất đặc trưng liên tục 22 chiều (`extract_state`, dòng 111–186)
* Đọc cảm biến radar 180 m từ `info["sensors"]` và chiếu theo hệ tọa độ gắn với xe (**Ego-centric 3 kênh**):
  1. **Ego (5 chiều):** vị trí làn tương đối `lane / (lanes_count - 1)`, tốc độ chuẩn hóa `speed / 30`, cờ tốc độ thấp (`< 12 m/s`), cờ tốc độ cao (`≥ 26 m/s`), cờ đang chuyển làn `changing`.
  2. **Làn trái (`lane - 1`, 6 chiều) & Làn phải (`lane + 1`, 6 chiều):** tồn tại làn, khoảng trống chuẩn hóa `fg/180`, độ gần hàm mũ `exp(-fg/35)`, độ gần sau `exp(-rg/25)`, rủi ro TTC, cờ an toàn nhập làn. Nếu ở mép đường, trả về vector chặn `[0, 0, 1, 1, 1, 0]`.
  3. **Làn hiện tại (`lane`, 5 chiều):** `fg/180`, `exp(-fg/35)`, `exp(-fg/12)` (nhạy mạnh khi tiến sát `< 15 m`), rủi ro TTC và vận tốc tiến lại `front_closing/30`.
* Nhờ cấu trúc chiếu tương đối `[Trái, Hiện tại, Phải]`, mạng **chạy mượt ngay trên mọi cao tốc từ 2 đến 6 làn** mà không phải đổi kích thước đầu vào.

### 2.3. Lọc hành động hợp lệ & Chính sách $\epsilon$-greedy (`available`, `choose_action`, dòng 191–217)
```python
    def choose_action(self, state: np.ndarray, valid_actions: list[int]) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_actions))
        q_vals = self.q_values(state)
        preference = [a for a in (1, 3, 4, 0, 2) if a in valid_actions]
        return int(max(preference, key=lambda a: float(q_vals[a])))
```
* `available(info)` chỉ giữ hành động hợp lệ biên làn và khóa rẽ trái/phải khi đang đổi làn dở.
* `choose_action()` chọn hành động hoàn toàn theo $\epsilon$-greedy trên đầu ra `q_net(S)` — **không chèn bất kỳ luật né vật cản `if-else` nào**.

### 2.4. Công thức cập nhật Bán đạo hàm (`learn`, dòng 225–267)
```python
        s_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(self.device)
        q_sa = self.q_net(s_t)[0, int(action)]

        with torch.no_grad():
            if terminated:
                td_target = torch.tensor(float(reward), dtype=torch.float32, device=self.device)
            else:
                ns_t = torch.from_numpy(np.asarray(next_state, dtype=np.float32)).unsqueeze(0).to(self.device)
                q_next = self.q_net(ns_t)[0, int(next_action)]
                td_target = float(reward) + self.gamma * q_next

        loss = 0.5 * (td_target - q_sa).pow(2)
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=self.grad_clip)
        self.optimizer.step()
```
* **Chứng minh khớp toán học tuyệt đối với sách giáo khoa:**  
  Vì `td_target` nằm trong `torch.no_grad()`, đạo hàm của hàm mất mát theo trọng số $\mathbf{w}$ là:
  $$\nabla_{\mathbf{w}} \mathcal{L}(\mathbf{w}) = -\big(\text{td\_target} - \hat{q}(S, A, \mathbf{w})\big) \nabla_{\mathbf{w}} \hat{q}(S, A, \mathbf{w})$$
  Khi `torch.optim.SGD` thực hiện bước $\mathbf{w} \leftarrow \mathbf{w} - \alpha \nabla_{\mathbf{w}} \mathcal{L}(\mathbf{w})$, ta thu được đúng:
  $$\mathbf{w} \leftarrow \mathbf{w} + \alpha \big[\text{td\_target} - \hat{q}(S, A, \mathbf{w})\big] \nabla_{\mathbf{w}} \hat{q}(S, A, \mathbf{w})$$
  Điều này đã được kiểm chứng tự động tới sai số $10^{-6}$ trong bài unit test đầu tiên của `test_sarsa.py`.

### 2.5. Lưu & nạp trọng số mạng (`save`, `load`, dòng 269–313)
* Lưu `model_state_dict`, `training_steps` và `metadata` (`algorithm = "semi_gradient_sarsa_pytorch"`, `state_dim = 22`, `hidden_dims = [64, 64]`, `alpha`, `gamma`) bằng `torch.save` tại `highway_project/models/sarsa_model.pth`, nạp lại an toàn với `weights_only=True`.

---

## 3. GIẢI THÍCH CÁCH HUẤN LUYỆN TRONG `train_sarsa.py`

1. **Curriculum Learning đa kịch bản (260 episodes, `35.564` bước SGD online):**
   * **25% đầu:** chạy `traffic = 0` trên `2–3 làn` với vận tốc xuất phát `72–108 km/h` để mạng học vững kỹ năng tăng tốc và né xe hỏng tĩnh.
   * **75% sau:** mở rộng ra `2–4 làn`, mật độ `0 / 6 / 12 / 18 xe`, dòng xe `slow / normal / fast`, vận tốc xuất phát `54–108 km/h` và trộn 50% kịch bản 2 vật cản ngẫu nhiên.
   * **Giảm dần $\epsilon$ và bước học $\alpha$:** $\epsilon$ giảm từ `0.75 → 0.02`, bước học $\alpha$ giảm tuyến tính từ `0.002 → 0.0003` giúp hội tụ mịn cuối quá trình học online.
   * **Kiểm định định kỳ (mỗi 15 episodes):** đánh giá trên 8 tình huống đại diện (`2/3/4 làn`, `0/8/16 xe`) để lưu giữ bộ trọng số tốt nhất.
2. **Đánh giá độc lập (`evaluate`):**
   * Chạy với $\epsilon = 0.0$ trên 10 hạt giống tách biệt (`1.000.000..1.000.009`) ở `0 / 6 / 12 xe`: đạt **`100% / 100% / 100%` thành công**, **`0%` va chạm**, vận tốc TB **`99.3 / 94.7 / 89.4 km/h`**, chỉ **`1.0–1.1` lần đổi làn/1000 m**.

---

## 4. TÍCH HỢP MÔI TRƯỜNG & KIỂM THỬ TỰ ĐỘNG (`test_sarsa.py`)

* **`run.py` / `view.py` / `launcher.py`:** hỗ trợ `--algo sarsa`, tự nhận diện `sarsa_model.pth`, hiển thị tiêu đề **`SEMI-GRADIENT SARSA (PYTORCH)`**, nút chọn trực tiếp **`Semi-gradient SARSA`** trong Menu `M` (Mục 6) và mục `[2]` trong `launcher.py`.
* **`plot_results.py`:** vẽ cột đối sánh **Q-Learning vs Semi-gradient SARSA (PyTorch) vs DQN** trong `results/dqn_performance.png`.
* **5 Unit Tests trong `highway_project/tests/test_sarsa.py`** (toàn dự án **31/31 tests PASS**):
  1. `test_semi_gradient_sarsa_matches_exact_textbook_weight_update`: tính tay gradient trên bản sao mạng và xác nhận `learn()` cho ra đúng bộ trọng số $\mathbf{w}_{\text{mới}}$ theo công thức Sutton & Barto Mục 10.1 (sai số $< 10^{-6}$).
  2. `test_semi_gradient_sarsa_terminal_ignores_next_state`: kiểm chứng nhánh terminal dùng đúng mục tiêu $R$.
  3. `test_sarsa_action_masking_and_changing_lock`: kiểm chứng khóa đổi làn khi `changing=True`.
  4. `test_sarsa_save_load_roundtrip_pth`: xác nhận lưu/nạp checkpoint `.pth` bảo toàn đầu ra $\hat{q}(S, \cdot, \mathbf{w})$.
  5. `test_sarsa_works_across_dynamic_lanes_2_to_6`: xác nhận mạng chạy ổn định trên đủ cấu hình `2, 3, 4, 5, 6` làn.

---

## 5. BỘ CÂU HỎI VẶN THẦY HAY HỎI & ĐÁP ÁN NHANH

1. **Tại sao gọi là "Semi-gradient" (bán đạo hàm) chứ không phải "Full gradient"?**  
   *Trả lời:* Vì mục tiêu TD $y = R + \gamma \hat{q}(S', A', \mathbf{w})$ cũng phụ thuộc vào $\mathbf{w}$, nhưng ta coi $y$ là hằng số (`torch.no_grad()`) và chỉ lấy đạo hàm phần $\hat{q}(S, A, \mathbf{w})$. Do chỉ lấy một nửa đạo hàm nên gọi là bán đạo hàm — đúng định nghĩa trong Sutton & Barto Mục 9.3 & 10.1.
2. **Semi-gradient SARSA khác DQN 2013 của thành viên khác trong nhóm ở điểm nào?**  
   *Trả lời:* Khác 3 điểm lớn: (1) **On-policy vs Off-policy** (dùng $\hat{q}(S', A', \mathbf{w})$ của hành động thực sự chọn thay vì $\max_{a'} Q(S', a'; \theta)$); (2) **Cập nhật online từng bước SGD** chuẩn sách Sutton & Barto Mục 10.1 thay vì lấy mẫu mini-batch từ Replay Buffer; (3) **100% mạng tự quyết định** theo $\epsilon$-greedy, không dùng lớp Safety Shield viết sẵn trong `act()`.
3. **Nâng cấp từ SARSA bảng lên Semi-gradient SARSA mạng nơ-ron mang lại lợi ích gì thực tế?**  
   *Trả lời:* Nhận trực tiếp 22 đặc trưng liên tục (không bị rời rạc hóa thô), hết hẳn lỗi hết giờ trên toàn bộ 21 cấu hình menu (`0/105` timeout), tốc độ đường thoáng tăng từ `83.8–86.3 km/h` lên **`89.4–99.3 km/h`** (đỉnh **`107.9 km/h`** khi đặt `108 km/h`), và cải thiện rõ rệt kịch bản hẹp `2 làn` (`60% → 80%`).
