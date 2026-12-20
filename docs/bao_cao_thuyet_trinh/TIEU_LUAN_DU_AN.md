# TIỂU LUẬN HỌC PHẦN HỌC TĂNG CƯỜNG

> **TRƯỜNG ĐẠI HỌC THỦY LỢI — KHOA CÔNG NGHỆ THÔNG TIN**  
> **Đề tài:** Nghiên cứu và xây dựng hệ thống xe tự lái né tránh chướng ngại vật trên đường cao tốc đa làn sử dụng Học tăng cường (Reinforcement Learning)  
> **Học phần:** Học tăng cường và ứng dụng  
> **Giảng viên hướng dẫn:** TS. Lê Nguyễn Tuấn Thành  
> **Nhóm thực hiện:** Nhóm 1 – Lớp 65KTPM  
> 1. Nguyễn Đình Tuấn Sơn *(Trưởng nhóm)* – MSV: `2351170616`  
> 2. Lê Tuấn Khanh – MSV: `2351170601`  
> 3. Dương Quốc Vượng – MSV: `2351170634`  
> 4. Ngô Tuấn Anh – MSV: `2351170570`  
> 5. Nguyễn Hồng Thái – MSV: `2351170619`  
> 6. Nguyễn Khắc Sỹ – MSV: `2351170617`

---

## MỤC LỤC

1. [Chương 1: Tổng quan đề tài và cơ sở bài toán](#chương-1-tổng-quan-đề-tài-và-cơ-sở-bài-toán)
2. [Chương 2: Thiết kế môi trường mô phỏng và mô hình hóa MDP](#chương-2-thiết-kế-môi-trường-mô-phỏng-và-mô-hình-hóa-mdp)
3. [Chương 3: Thuật toán Học tăng cường](#chương-3-thuật-toán-học-tăng-cường)
4. [Chương 4: Kiến trúc phần mềm, giao diện mô phỏng và kiểm thử](#chương-4-kiến-trúc-phần-mềm-giao-diện-mô-phỏng-và-kiểm-thử)
5. [Chương 5: Kết quả thực nghiệm và đánh giá so sánh](#chương-5-kết-quả-thực-nghiệm-và-đánh-giá-so-sánh)
6. [Chương 6: Kết luận và hướng phát triển](#chương-6-kết-luận-và-hướng-phát-triển)

---

## CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI VÀ CƠ SỞ BÀI TOÁN

### 1.1. Đặt vấn đề
Điều hướng xe tự hành (Autonomous Driving) trên đường cao tốc là bài toán ra quyết định tuần tự dưới điều kiện bất định cao: dòng xe xung quanh thay đổi tốc độ và chuyển làn liên tục, trong khi trên mặt đường có thể xuất hiện bất ngờ các chướng ngại vật tĩnh (như xe chết máy dừng khẩn cấp). Các bộ điều khiển dựa trên tập luật cứng thường đòi hỏi tinh chỉnh thủ công cho từng tình huống cụ thể, khó tổng quát hóa khi mật độ giao thông hoặc số làn đường thay đổi.

Học tăng cường (Reinforcement Learning – RL) giải quyết bài toán này bằng cách để tác nhân (Agent) tự học chính sách điều khiển tối ưu thông qua tương tác thử – sai với môi trường, tối đa hóa tổng phần thưởng kỳ vọng dài hạn dựa trên các mục tiêu: **an toàn (không va chạm, không chệch làn)**, **hiệu suất lưu thông (duy trì tốc độ cao)** và **đến đích ổn định**.

### 1.2. Mục tiêu và phạm vi nghiên cứu
* Xây dựng môi trường cao tốc đa làn chuẩn hóa theo API **Gymnasium** trên nền động lực học **HighwayEnv**, hỗ trợ cấu hình động từ **2 đến 6 làn đường**, nhiều cấp mật độ giao thông và chướng ngại vật tĩnh (`BrokenCar`).
* Mô hình hóa bài toán thành **Quy trình Quyết định Markov (MDP)** với hàm phần thưởng đa mục tiêu rõ ràng.
* Triển khai, huấn luyện và so sánh nhiều họ thuật toán Học tăng cường khác nhau (Value-based, Tabular/Linear, Policy Gradient, Monte Carlo) cùng bộ điều khiển đối sánh chuẩn (Rule-based Baseline).
* Xây dựng giao diện mô phỏng trực quan **Pygame 60 FPS** cho phép thay đổi số làn, mật độ giao thông, vận tốc và chuyển đổi thuật toán trực tiếp khi xe đang chạy (**Live Reconfiguration**) mà không cần khởi động lại tập.

---

## CHƯƠNG 2: THIẾT KẾ MÔI TRƯỜNG MÔ PHỎNG VÀ MÔ HÌNH HÓA MDP

Mã nguồn môi trường lõi được cài đặt trong [`highway_project/environment/environment.py`](file:///d:/Hoc_Tang_Cuong/highway_project/environment/environment.py) thông qua lớp `LaneObstacleEnv(HighwayEnv)`, đăng ký với Gymnasium dưới định danh `LaneObstacle-v0`.

### 2.1. Quy tắc và thông số vật lý môi trường

| Tham số cấu hình | Giá trị mặc định | Phạm vi / Mô tả |
| :--- | :---: | :--- |
| **Số làn cao tốc (`lanes_count`)** | `3 làn` | Hỗ trợ động từ `2` đến `6` làn một chiều |
| **Mật độ giao thông (`vehicles_count`)** | `normal (20 xe)` | Các mức preset: `none (0)`, `sparse (8)`, `normal (20)`, `dense (38)` hoặc `0..60` |
| **Chiều dài chặng (`route_length`)** | `1000.0 m` | Tính từ vị trí xuất phát `start_x = 80.0 m` tới đích `goal_x` |
| **Thời gian tối đa (`duration`)** | `90.0 giây` | Giới hạn một tập mô phỏng trước khi bị cắt (`truncated`) |
| **Tần số mô phỏng / quyết định** | `30 Hz` / `10 Hz` | Môi trường tích phân vật lý 30 bước/giây; tác nhân quyết định mỗi `0.1 giây` |
| **Tốc độ xuất phát / tối đa Ego** | `20 m/s` (`72 km/h`) / `30 m/s` (`108 km/h`) | Phân lưới 7 mức tốc độ mục tiêu `[0, 5, 10, 15, 20, 25, 30] m/s` |
| **Vật cản tĩnh (`BrokenCar`)** | `1` (hoặc `0..3` khi chạy CLI) | Xe hỏng bất động $v = 0\text{ m/s}$, đặt cách điểm xuất phát từ `60 m` trở lên |
| **Dòng xe giao thông (`IDMVehicle`)** | `unpredictable_traffic = True` | Tốc độ `14–28 m/s`, ngẫu nhiên hóa độ nhường đường (`POLITENESS`) và chuyển làn |

### 2.2. Mô hình hóa Quy trình Quyết định Markov (MDP)

Bài toán điều hướng xe tự lái né chướng ngại vật được hình thức hóa thành bộ 5 thành phần của Quy trình Quyết định Markov:
$$\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$$

#### 2.2.1. Không gian Trạng thái và Quan sát ($\mathcal{S}$ / $\mathcal{O}$)
Trên thực tế, tác nhân chỉ quan sát được cục bộ xung quanh xe thông qua 2 kênh dữ liệu môi trường trả về ở mỗi bước:

1. **Ma trận quan sát chuẩn Gymnasium (`obs`):**  
   Mảng số thực chuẩn hóa $\mathbf{o}_t \in [-1, 1]^{10 \times 5}$ (trải phẳng thành 50 giá trị), mô tả tối đa **10 đối tượng gần nhất** theo thứ tự khoảng cách (`order="sorted"`): dòng 0 là xe điều khiển (Ego), 9 dòng còn lại là xe giao thông hoặc vật cản lân cận (đệm `0` nếu ít hơn 10 đối tượng). Mỗi dòng gồm 5 thuộc tính:
   $$[\text{presence},\; x,\; y,\; v_x,\; v_y]$$
   trong đó tọa độ $(x, y)$ và vận tốc $(v_x, v_y)$ của các xe xung quanh được tính tương đối so với xe Ego (`absolute=False`, `normalize=True`).

2. **Khối cảm biến Radar đa làn (`info["sensors"]`, tầm quét $180\text{ m}$):**  
   Cung cấp các đại lượng đo trực tiếp theo từng làn $l \in \{0, \dots, L-1\}$:
   * `lane`, `lanes_count`, `target_lane`, `changing`: chỉ số làn hiện tại, tổng số làn và trạng thái đang chuyển làn.
   * `speed`, `speed_kmh`: vận tốc hiện tại của xe Ego.
   * `front_gap[l]`, `rear_gap[l]`: khoảng cách trống phía trước và phía sau trên làn $l$ (tối đa $180\text{ m}$).
   * `front_closing[l] = v_ego - v_front`, `rear_closing[l] = v_rear - v_ego`: tốc độ tiệm cận tương đối trên từng làn.
   * `left_clear`, `right_clear`: cờ an toàn nhanh kiểm tra khoảng trống trước $> 20\text{ m}$ và sau $> 15\text{ m}$ ở hai làn kề bên.

Do cảm biến giới hạn trong $180\text{ m}$ và ma trận `obs` chỉ lấy tối đa 10 đối tượng, bài toán mang tính **quan sát một phần (POMDP)** và được xấp xỉ thành trạng thái Markov đầu vào cho từng thuật toán (chẳng hạn vector 68 chiều ego-centric trong DQN/PPO hoặc vector đặc trưng 22 chiều trong Double Q-Learning/SARSA).

#### 2.2.2. Không gian Hành động ($\mathcal{A}$)
Không gian hành động là tập hữu hạn **5 siêu hành động chiến thuật rời rạc (`DiscreteMetaAction`)**:
$$\mathcal{A} = \{0: \text{LANE\_LEFT},\; 1: \text{IDLE},\; 2: \text{LANE\_RIGHT},\; 3: \text{FASTER},\; 4: \text{SLOWER}\}$$

| ID | Tên hành động | Tác động điều khiển ở tầng chấp hành |
| :---: | :--- | :--- |
| `0` | `LANE_LEFT` | Đặt làn mục tiêu sang làn bên trái (`lane - 1`); bị khóa nếu đang ở làn 0 |
| `1` | `IDLE` | Duy trì vận tốc mục tiêu hiện tại và tiếp tục bám tâm làn |
| `2` | `LANE_RIGHT` | Đặt làn mục tiêu sang làn bên phải (`lane + 1`); bị khóa nếu đang ở làn ngoài cùng |
| `3` | `FASTER` | Tăng tốc độ mục tiêu thêm một bậc trong lưới `[0, 5, 10, 15, 20, 25, 30] m/s` |
| `4` | `SLOWER` | Giảm tốc độ mục tiêu xuống một bậc trong lưới tốc độ |

Môi trường đồng thời cung cấp `info["available_actions"]` để hỗ trợ **Action Masking**, ngăn tác nhân chọn hành động rẽ ra ngoài mép đường.

#### 2.2.3. Hàm Xác suất Chuyển trạng thái ($\mathcal{P}$)
$$\mathcal{P}(s' \mid s, a) = \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a)$$
Quá trình chuyển trạng thái không mang tính tất định hoàn toàn do chịu chi phối đồng thời bởi:
* **Động lực học xe Ego:** bộ điều khiển cấp thấp của HighwayEnv thực hiện gia tốc và đánh lái bám tâm làn ở tần số $30\text{ Hz}$ trong khoảng bước quyết định $\Delta t = 0.1\text{ s}$.
* **Tính ngẫu nhiên của dòng xe giao thông (`IDMVehicle`):** các xe khác tự quyết định tăng tốc, phanh và vượt làn dựa trên mô hình IDM/MOBIL với hệ số nhường đường và vận tốc mục tiêu ngẫu nhiên.

#### 2.2.4. Hàm Phần thưởng Đa mục tiêu ($\mathcal{R}$)
Tại mỗi bước thời gian $t$, tổng phần thưởng môi trường trả về được cài đặt trong `_rewards()` tại [`environment.py#L204-L244`](file:///d:/Hoc_Tang_Cuong/highway_project/environment/environment.py#L204-L244) là tổng của **8 thành phần**:

$$R(s_t, a_t, s_{t+1}) = R_{\text{collision}} + R_{\text{offroad}} + R_{\text{speed}} + R_{\text{low\_speed}} + R_{\text{lane}} + R_{\text{success}} + R_{\text{timeout}} + R_{\text{danger}}$$

| Thành phần thưởng/phạt | Điều kiện kích hoạt trong `environment.py` | Giá trị mặc định | Mục đích định hướng |
| :--- | :--- | :---: | :--- |
| `collision` | Xe Ego đâm va chạm (`crashed = True`) | **`-20.0`** | Ràng buộc an toàn tuyệt đối (kết thúc tập) |
| `offroad` | Xe đi ra khỏi mặt đường (`not on_road`) | **`-10.0`** | Giữ xe di chuyển trong phạm vi làn hợp lệ (kết thúc tập) |
| `success` | Xe cán đích `x >= goal_x` an toàn | **`+10.0`** | Thưởng lớn cho việc hoàn thành toàn bộ tuyến đường |
| `timeout` | Hết thời gian `duration = 90.0 s` chưa về đích | **`-10.0`** | Phạt nặng hành vi đứng yên hoặc né tránh tiêu cực câu giờ |
| `speed` | Xe chạy bình thường không va chạm/rời đường | `+0.15 * (v / 30.0)` | Khuyến khích duy trì tốc độ lưu thông cao |
| `low_speed` | Vận tốc giảm xuống `v < 10.0 m/s` (`36 km/h`) | `-0.25 * (1 - v / 10.0)` | Hạn chế xe giảm tốc quá chậm giữa cao tốc |
| `lane_change` | Tác nhân chọn hành động `0` hoặc `2` | `-0.02` | Giảm chuyển làn lạng lách không cần thiết |
| `danger` | Cùng làn có `gap < 10 m` hoặc `TTC < 2.0 s` | `-0.15` | Cảnh báo sớm giữ khoảng cách an toàn với xe trước |

#### 2.2.5. Hệ số Chiết khấu ($\gamma$) và Điều kiện Dừng
* **Hệ số chiết khấu:** $\gamma \in [0.95, 0.99]$ (cụ thể $\gamma = 0.98$ cho DQN/Q-Learning/SARSA, $\gamma = 0.95$ cho Double Q-Learning, $\gamma = 0.99$ cho PPO) giúp tác nhân cân bằng giữa phần thưởng tốc độ tức thời và mục tiêu về đích dài hạn.
* **Điều kiện dừng chuẩn Gymnasium:**
  * `terminated = True`: khi xảy ra va chạm (`crashed`), xe rời mặt đường (`not on_road`), hoặc về đích thành công (`_success()`).
  * `truncated = True`: khi hết thời gian tối đa của tập (`90.0 s`). Khi `truncated` nhưng chưa `terminated`, các thuật toán TD vẫn bootstrap giá trị tương lai để tránh làm sai lệch kỳ vọng cuối chặng.

---

## CHƯƠNG 3: THUẬT TOÁN HỌC TĂNG CƯỜNG

Bài toán xe tự lái né vật cản trên cao tốc đa làn là bài toán ra quyết định tuần tự dưới bất định cao, kết hợp **không gian trạng thái liên tục nhiều chiều** (tọa độ, vận tốc các xe lân cận và radar $180\text{ m}$ qua $2..6$ làn) với **không gian hành động rời rạc gồm 5 siêu hành động**. Để đánh giá toàn diện từng trường phái trong Học tăng cường trên cùng một môi trường MDP, dự án triển khai **7 thuật toán / tác nhân**; mỗi thuật toán dưới đây trình bày gồm **Lý do lựa chọn** và **Mã giả thuật toán** *(phần mã giả được để trống để tự bổ sung vào sau)*.

---

### 3.1. Tabular Q-Learning ([`q_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/q_agent.py))

* **Lý do lựa chọn:**
  * Là thuật toán nền tảng cổ điển (Off-policy TD Control dạng bảng tra cứu), giúp thiết lập điểm xuất phát dễ hiểu và kiểm chứng trực tiếp **giới hạn của phương pháp tra bảng ("Lời nguyền số chiều")** khi rời rạc hóa không gian cao tốc liên tục thành $648$ nhóm trạng thái.
  * Đóng vai trò chính sách giáo viên ban đầu cung cấp tập dữ liệu kinh nghiệm khởi động (warmup) cho thuật toán học sâu DQN.
* **Mã giả thuật toán:**
```text
[ĐỂ TRỐNG — TỰ THÊM MÃ GIẢ TABULAR Q-LEARNING VÀO ĐÂY]
```

---

### 3.2. On-policy First-visit Monte Carlo ([`mc_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/mc_agent.py))

* **Lý do lựa chọn:**
  * Đại diện cho nhánh **học từ cuối tập không dùng bootstrap (Monte Carlo Control)**: cập nhật giá trị hành động trực tiếp từ tổng lợi nhuận thực tế $G_t$ sau khi kết thúc toàn bộ tập mô phỏng với chính sách $\epsilon$-soft.
  * Giúp loại bỏ hoàn toàn thiên lệch do ước lượng bootstrap (như ở các phương pháp TD) để so sánh độ ổn định và phương sai trong môi trường giao thông ngẫu nhiên.
* **Mã giả thuật toán:**
```text
[ĐỂ TRỐNG — TỰ THÊM MÃ GIẢ ON-POLICY FIRST-VISIT MONTE CARLO VÀO ĐÂY]
```

---

### 3.3. Double Q-Learning xấp xỉ tuyến tính ([`double_q_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/double_q_agent.py))

* **Lý do lựa chọn:**
  * Đại diện cho phương pháp **xấp xỉ hàm tuyến tính (Linear Function Approximation) kết hợp hai bộ ước lượng $W_1, W_2$** trên $22$ đặc trưng kỹ thuật thiết kế cho lái xe cao tốc.
  * Tách riêng vai trò chọn hành động tối ưu và lượng giá hành động đó giữa hai ma trận trọng số để khắc phục **thiên lệch thổi phồng giá trị $Q$ (Overestimation Bias)** của toán tử $\max$ trong Q-Learning chuẩn, đồng thời giữ mô hình gọn nhẹ, dễ giải thích.
* **Mã giả thuật toán:**
```text
[ĐỂ TRỐNG — TỰ THÊM MÃ GIẢ DOUBLE Q-LEARNING VÀO ĐÂY]
```

---

### 3.4. Episodic Semi-gradient SARSA ([`sarsa_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/sarsa_agent.py))

* **Lý do lựa chọn:**
  * Đại diện cho nhóm **On-policy TD Control kết hợp mạng nơ-ron (`SarsaNetwork [22 → 64 → 64 → 5]`)**, cập nhật theo đúng bộ năm $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$ mà tác nhân thực sự trải qua.
  * Nhờ học trực tiếp theo hành động đang bám chính sách $\epsilon$-greedy (thay vì giả định $\max$ lạc quan), SARSA hình thành phong cách lái thận trọng, an toàn hơn khi mật độ xe và hành vi cắt làn xung quanh biến động khó đoán.
* **Mã giả thuật toán:**
```text
[ĐỂ TRỐNG — TỰ THÊM MÃ GIẢ EPISODIC SEMI-GRADIENT SARSA VÀO ĐÂY]
```

---

### 3.5. Deep Q-Network — DQN 2013 ([`dqn_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/dqn_agent.py))

* **Lý do lựa chọn:**
  * Giải quyết hiệu quả **không gian trạng thái liên tục nhiều chiều** (kết hợp ma trận kinematics $50$ chiều và cảm biến radar chiếu 3 kênh Ego-Centric $18$ chiều thành vector $68$ chiều dùng được cho cả $2..6$ làn đường) mà không cần rời rạc hóa thủ công.
  * Phù hợp tự nhiên với **5 hành động rời rạc** (tính $Q$ cho cả 5 hành động trong một lượt truyền xuôi $< 1\text{ ms}$) và dùng bộ đệm **Experience Replay** để phá vỡ tương quan chuỗi thời gian giữa các bước lái xe liên tiếp.
* **Mã giả thuật toán:**
```text
[ĐỂ TRỐNG — TỰ THÊM MÃ GIẢ DEEP Q-NETWORK (DQN) VÀO ĐÂY]
```

---

### 3.6. Proximal Policy Optimization — PPO-Clip ([`ppo_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/ppo_agent.py))

* **Lý do lựa chọn:**
  * Đại diện cho họ **Policy Gradient / Actor-Critic** tối ưu trực tiếp phân phối chính sách $\pi_\theta(a \mid s)$ thay vì suy diễn gián tiếp qua bảng hay mạng giá trị $Q$.
  * Sử dụng hàm mục tiêu cắt tỉa $\text{Clip}(\text{ratio}, 1-\epsilon, 1+\epsilon)$ kết hợp ước lượng lợi thế tổng quát (GAE) nhằm ngăn các bước cập nhật quá mạnh làm sụp đổ chính sách trong môi trường cao tốc có nhiễu lớn.
* **Mã giả thuật toán:**
```text
[ĐỂ TRỐNG — TỰ THÊM MÃ GIẢ PROXIMAL POLICY OPTIMIZATION (PPO-CLIP) VÀO ĐÂY]
```

---

### 3.7. Rule-based Baseline — IDM + MOBIL + FSM ([`baseline_agent.py`](file:///d:/Hoc_Tang_Cuong/highway_project/algorithms/baseline_agent.py))

* **Lý do lựa chọn:**
  * Đóng vai trò **mốc đối chứng chuẩn (Benchmark)** dựa trên tập luật vật lý giao thông kinh điển: mô hình bám xe **IDM**, tiêu chuẩn chuyển làn **MOBIL** và máy trạng thái hữu hạn **FSM** (4 chế độ hành vi).
  * Giúp lượng hóa xem các thuật toán Học tăng cường tự học có đạt độ an toàn và tốc độ lưu thông ngang bằng hoặc vượt qua bộ điều khiển thiết kế bằng luật chuyên gia hay không.
* **Mã giả thuật toán:**
```text
[ĐỂ TRỐNG — TỰ THÊM MÃ GIẢ RULE-BASED BASELINE (IDM + MOBIL + FSM) VÀO ĐÂY]
```

---

## CHƯƠNG 4: KIẾN TRÚC PHẦN MỀM, GIAO DIỆN MÔ PHỎNG VÀ KIỂM THỬ

### 4.1. Cấu trúc module hóa dự án
* `highway_project/environment/`: Định nghĩa môi trường Gymnasium `LaneObstacleEnv` và hàm `make_env()`.
* `highway_project/algorithms/`: Cài đặt các tác nhân RL độc lập hoàn toàn với môi trường.
* `highway_project/gui/`: Giao diện đồ họa **Pygame 60 FPS** (`view.py`) cùng bộ đệm nội suy chuyển động tuyến tính `MotionBuffer` (`motion.py`) giữa các chu kỳ quyết định `10 Hz`.
* `highway_project/training/`: Các script huấn luyện, vẽ đồ thị `plot_results.py` và đối sánh chuẩn `benchmark_all.py`.
* `highway_project/run.py` & `CHAY_MOI_TRUONG.cmd`: Điểm khởi chạy hợp nhất, hỗ trợ **Menu Cài đặt nổi (phím `M`)** và **Tái cấu hình trực tiếp (Live Reconfiguration)** cho phép đổi số làn (`2..6`), mật độ xe, vận tốc và thuật toán AI ngay giữa đường chạy mà không reset tiến trình xe.

### 4.2. Kiểm thử tự động toàn hệ thống
Dự án được kiểm chứng bằng bộ **53 bài unit tests** trải đều trên môi trường, thuật toán và giao diện tại [`highway_project/tests/`](file:///d:/Hoc_Tang_Cuong/highway_project/tests):

```powershell
.\.venv-highway\Scripts\python.exe -m unittest discover -s highway_project -t .
# Kết quả thực tế: Ran 53 tests in 5.274s -> OK (PASS 100%)
```

---

## CHƯƠNG 5: KẾT QUẢ THỰC NGHIỆM VÀ ĐÁNH GIÁ SO SÁNH

Các số liệu dưới đây được ghi nhận trực tiếp từ các tệp báo cáo JSON thực nghiệm trong [`highway_project/results/`](file:///d:/Hoc_Tang_Cuong/highway_project/results).

### 5.1. Kết quả huấn luyện và đánh giá DQN 2013 (`dqn_report.json`)
* **Thông số thực thi thực tế:** `120 episodes`, `lr = 1e-4`, `learn_freq = 2`, `5.518` bước cập nhật gradient, tổng thời gian `412.0 giây` (~6 phút 56 giây), chọn **Best Checkpoint tại Episode 110** (`val_success = 1.000` trên cả 3 mức `[0, 6, 12]`, `val_reward = 34.9`).
* **So sánh Trước vs Sau huấn luyện (chạy thuần DQN `--no-safety-shield`, không dùng luật bảo vệ):**

| Mật độ xe | Trước train (`Before`) Thành công | Trước train Thưởng TB | Sau train (`After`) Thành công | Sau train Va chạm | Sau train Thưởng TB | Tốc độ TB sau train |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0 xe`** | `0.0%` | `-51.47` | **`100.0%`** | **`0.0%`** | **`+60.02`** | `84.6 km/h` |
| **`6 xe`** | `0.0%` | `-51.47` | **`100.0%`** | **`0.0%`** | **`+60.05`** | `88.8 km/h` |
| **`12 xe`** | `0.0%` | `-51.47` | **`60.0%`** | `40.0%` | `+31.41` | `91.2 km/h` |

* **Kiểm chứng trên cấu hình vận hành thực tế (`CHAY_MOI_TRUONG.cmd`, `use_safety_shield = True`, 3 làn, `normal 20 xe`, `2 vật cản ngẫu nhiên`):** Thử nghiệm 10 seed (`10, 42, 100, 202, 303, 1000..1004`) đạt **10/10 (`100%`) về đích an toàn**, dải tốc độ `60.1 – 108.0 km/h`.

### 5.2. Tổng hợp kết quả các thuật toán trên 3 mức giao thông (`0 / 6 / 12 xe`)

| Thuật toán | Nguồn dữ liệu | Thành công (`0 / 6 / 12` xe) | Thưởng TB (`0 / 6 / 12` xe) | Tốc độ TB | Nhận xét |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **DQN 2013 (Thuần)** | `dqn_report.json` | `100% / 100% / 60%` | `+60.02 / +60.05 / +31.41` | `84.6–91.2 km/h` | Mạng đơn không Target Network hội tụ nhanh ở `0/6` xe, giảm nhẹ khi đông xe |
| **Semi-gradient SARSA** | `sarsa_report.json` | **`100% / 100% / 100%`** | `+60.04 / +60.06 / +60.08` | `89.4–99.3 km/h` | Học On-policy với 22 đặc trưng ổn định tuyệt đối sau 260 tập |
| **Double Q-Learning (Tuyến tính)** | `double_q_report.json` | **`100% / 100% / 100%`** | `+57.32 / +57.32 / +57.32` | `86.2 km/h` | 22 đặc trưng kỹ thuật + 2 bảng trọng số đạt tỷ lệ hoàn thành 100% |
| **Tabular Q-Learning** | `q_learning_report.json` | `0% / 0% / 10%` | `+0.41 / -1.68 / -2.34` | `9.6–20.3 km/h` | Không gian rời rạc 648 trạng thái bị giới hạn nặng ở thang thưởng mới |
| **PPO-Clip (Thử nghiệm 50 tập)** | `ppo_report.json` | `0% / 0% / 0%` | `+0.29 / +0.33 / -7.68` | `1.1–32.1 km/h` | Cần thêm số tập rollout lớn hơn để chính sách Actor hội tụ |

### 5.3. Đối sánh trực tiếp qua `benchmark_comparison.json` (kịch bản chuẩn 3 làn, `normal` 20 xe)

| Thuật toán | Số tập | Tỷ lệ va chạm | Tỷ lệ thành công | Tốc độ TB | Phần thưởng TB ($\pm$ Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rule-based Baseline (IDM+MOBIL)** | `10` | `0.0%` | `100.0%` | `80.82 km/h` | `60.07 (±0.06)` |
| **DQN 2013 (Đã huấn luyện)** | `10` | **`0.0%`** | **`100.0%`** | **`82.57 km/h`** | **`59.16 (±1.18)`** |
| **Double Dueling DQN (Bản benchmark trước)** | `10` | `20.0%` | `80.0%` | `88.01 km/h` | `46.89 (±22.34)` |
| **Q-Learning (Dạng bảng)** | `10` | `80.0%` | `20.0%` | `57.22 km/h` | `0.06 (±27.67)` |

### 5.4. Đồ thị trực quan hóa kết quả

![Đồ thị hiệu năng huấn luyện và đánh giá DQN](../../highway_project/results/dqn_performance.png)

---

## CHƯƠNG 6: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 6.1. Kết luận
Dự án đã xây dựng thành công một nền tảng mô phỏng Học tăng cường cho bài toán xe tự lái né vật cản trên cao tốc đa làn chuẩn **Gymnasium**, mô hình hóa chặt chẽ theo **MDP 5 thành phần** $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$ và tích hợp nhiều họ thuật toán từ bảng Q, tuyến tính đến Deep RL cùng giao diện Pygame 60 FPS trực quan. Toàn bộ **53 bài unit test** đều đạt `PASS 100%`, chứng minh tính ổn định và khả năng mở rộng của hệ thống.

### 6.2. Hướng phát triển
* Mở rộng huấn luyện và tinh chỉnh siêu tham số cho **PPO-Clip** ở quy mô rollout lớn hơn để khai thác chính sách ngẫu nhiên mượt mà trong dòng xe dày đặc (`dense = 38 xe`).
* Nghiên cứu tích hợp mô hình điều khiển liên tục (Continuous Action: góc lái $\delta$ và gia tốc $a$) kết hợp **Soft Actor-Critic (SAC)** hoặc **DDPG** nhằm mô phỏng quỹ đạo chuyển làn sát thực tế vật lý hơn.
* Hỗ trợ đa tác nhân (Multi-Agent RL) cho phép nhiều xe tự hành cùng phối hợp nhường đường và vượt vật cản trên cùng đoạn cao tốc.
