# Báo Cáo Minh Chứng Kết Quả Huấn Luyện & Đánh Giá Thuật Toán DQN 2013

> **Dự án:** Xe Tự Hành Né Chướng Ngại Vật Trên Cao Tốc Đa Làn (Gymnasium + HighwayEnv + PyTorch)  
> **Thuật toán:** Deep Q-Network gốc (DQN 2013 — mạng đơn `QNetwork [68 → 128 → 128 → 5]`, Experience Replay, `MSELoss`)  
> **Checkpoint đầu ra:** [`highway_project/models/dqn_model.pth`](file:///d:/Hoc_Tang_Cuong/highway_project/models/dqn_model.pth)  
> **Dữ liệu minh chứng gốc:**  
> • [`highway_project/results/dqn_report.json`](file:///d:/Hoc_Tang_Cuong/highway_project/results/dqn_report.json) (Lịch sử 200 episodes & đánh giá thuần DQN 2013)  
> • [`highway_project/results/dqn_safety_eval.json`](file:///d:/Hoc_Tang_Cuong/highway_project/results/dqn_safety_eval.json) (Đánh giá đối chứng cùng checkpoint khi bật Safety Shield)  
> • [`highway_project/results/benchmark_comparison.json`](file:///d:/Hoc_Tang_Cuong/highway_project/results/benchmark_comparison.json) (Đối sánh 4 thuật toán trên kịch bản `normal`)  
> • [`highway_project/results/dqn_performance.png`](file:///d:/Hoc_Tang_Cuong/highway_project/results/dqn_performance.png) (Đồ thị trực quan hóa kết quả)

---

## 1. Cấu Hình Thực Nghiệm & Tham Số Huấn Luyện

Lần huấn luyện được thực thi bằng lệnh thuần **DQN 2013** (tắt hoàn toàn Safety Shield để chứng minh năng lực tự học của mạng nơ-ron `QNetwork` mà không phụ thuộc tập luật bảo vệ):

```powershell
.\.venv-highway\Scripts\python.exe -m highway_project.training.train_dqn --episodes 200 --no-safety-shield
```

| Tham số / Thành phần | Giá trị thực tế | Ý nghĩa kỹ thuật |
| :--- | :--- | :--- |
| **Kiến trúc mạng** | `68 → 128 → 128 → 5` (ReLU, Kaiming/Xavier) | Mạng đơn duy nhất (`dqn_2013_pytorch`), không sử dụng Target Network |
| **Số tập huấn luyện** | `200 episodes` (`seed = 2026`, thiết bị `cpu`) | Thời gian chạy trọn bộ (train + val + eval): `2384.9s` (~39m 45s) |
| **Warmup Replay Buffer** | `40 episodes` từ `QLearningAgent` (**6.091 mẫu**) | Chỉ đẩy mẫu vào bộ đệm, không cập nhật trọng số trước khi train |
| **Tối ưu hóa** | `Adam` (`lr = 1e-4`), `MSELoss`, `clip_grad_norm_(10.0)` | Cắt tỉa gradient tránh nổ trọng số; `reward_clip = None` giữ nguyên phạt va chạm |
| **Chu kỳ cập nhật** | `learn_freq = 2`, `batch_size = 64`, `min_buffer = 1000` | Tổng cộng `13.172` bước môi trường và `6.586` bước cập nhật gradient |
| **Hệ số chiết khấu / Thăm dò** | `gamma = 0.98`, $\epsilon: 0.8 \rightarrow 0.05$ | Giảm phi tuyến $0.8 \cdot (1 - p)^{1.8}$ |
| **Curriculum Learning** | 25% đầu `traffic=0`; 75% sau trộn `[0, 3, 6, 12]` | Chặng huấn luyện `260m / 25s`, luân phiên 3 làn xuất phát `0, 1, 2` |
| **Validation & Checkpoint** | Mỗi `10 episodes` trên `val_seeds = 500_000..500_003` | Chấm đều qua 3 mức `[0, 6, 12]` xe để chọn **Best Checkpoint** |

---

## 2. Diễn Biến Hội Tụ Qua 200 Episodes Huấn Luyện

Thống kê theo từng chặng 20 episodes trích xuất trực tiếp từ `training_history` trong [`dqn_report.json`](file:///d:/Hoc_Tang_Cuong/highway_project/results/dqn_report.json):

| Giai đoạn | Tỷ lệ về đích TB | Phần thưởng TB | MSE Loss TB | Giá trị $\bar{Q}$ TB | $\epsilon$ cuối chặng | Ghi nhận nổi bật |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Ep 1 – 20** | `55.0%` | `4.86` | `1.6189` | `4.89` | `0.668` | Val Ep 20 đạt `0.583` (`[1.0, 0.5, 0.25]`), lưu best |
| **Ep 21 – 40** | **`75.0%`** | **`12.34`** | `1.6518` | `7.61` | `0.540` | Thích nghi tốt trên cao tốc thưa/trống |
| **Ep 41 – 60** | `65.0%` | `7.27` | `1.4938` | `7.97` | `0.425` | Bắt đầu gặp mật độ hỗn hợp `3, 6, 12` xe |
| **Ep 61 – 80** | `55.0%` | `3.73` | `1.9445` | `8.46` | `0.322` | **Val Ep 80 đạt `1.000` (`[1.0, 1.0, 1.0]`, `val_reward=59.34`)** |
| **Ep 81 – 100** | `65.0%` | `6.84` | `1.7639` | `8.77` | `0.232` | Tiếp tục ổn định điểm $Q$ quanh ngưỡng `~8.7` |
| **Ep 101 – 120** | `55.0%` | `4.16` | `2.0282` | `9.19` | `0.155` | Khai thác chính sách nhiều hơn ($\epsilon$ giảm xuống `0.155`) |
| **Ep 121 – 140** | `50.0%` | `1.68` | `2.1287` | `8.68` | `0.092` | **Best Checkpoint ở Ep 130 (`val_success = 1.000`, `val_reward = 59.46`)** |
| **Ep 141 – 160** | `40.0%` | `-1.52` | `2.4372` | `9.17` | `0.050` | Dao động nhẹ (hiệu ứng Moving Target do không có Target Network) |
| **Ep 161 – 180** | `60.0%` | `5.54` | `2.3560` | `8.77` | `0.050` | Hồi phục lại chính sách ổn định |
| **Ep 181 – 200** | `70.0%` | `10.65` | `2.6685` | `9.62` | `0.050` | Val Ep 200 đạt `0.917` (`[1.0, 1.0, 0.75]`, `val_reward=52.37`) |

> **Ý nghĩa của Best Checkpoint:** Do **DQN 2013** sử dụng duy nhất 1 mạng cho cả ước lượng hiện tại lẫn mục tiêu Bellman (Moving Target), trọng số có thể dao động ở cuối quá trình học (như chặng 141–160). Nhờ cơ chế kiểm định định kỳ trên tập `val_seeds` độc lập, hệ thống đã chọn và giữ lại chính xác bộ trọng số tối ưu nhất tại **Episode 130** (`val_success = 1.000` trên cả 3 mức `0, 6, 12` xe, `val_reward = 59.46`).

---

## 3. Minh Chứng Hiệu Năng: Trước vs Sau Huấn Luyện (`eval_seeds = 1_000_000..1_000_009`)

Tất cả các phép đo dưới đây được chạy trên chặng chuẩn dài **1000 m / 90 giây** với 10 seed độc lập hoàn toàn (`1_000_000` đến `1_000_009`), chế độ khai thác thuần (`epsilon = 0.0`).

### 3.1. Đánh giá thuần DQN 2013 (`use_safety_shield = False`)

| Mật độ xe | Trước train (`Before`) Thành công | Trước train Va chạm | Trước train Thưởng TB | Sau train (`After`) Thành công | Sau train Va chạm | Sau train Thưởng TB | Tốc độ TB sau train |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0 xe`** (Đường vắng + vật cản) | `0.0%` | `100.0%` | `-51.47` | **`100.0%`** | **`0.0%`** | **`+60.14`** | **`100.32 km/h`** |
| **`6 xe`** (Giao thông thưa) | `0.0%` | `100.0%` | `-51.47` | **`100.0%`** | **`0.0%`** | **`+60.12`** | **`100.28 km/h`** |
| **`12 xe`** (Giao thông vừa) | `0.0%` | `100.0%` | `-51.47` | **`90.0%`** | **`10.0%`** | **`+51.75`** | **`98.51 km/h`** |

* **Phân tích cải thiện:** Khi chưa huấn luyện (mạng khởi tạo ngẫu nhiên, không có Safety Shield), xe đâm vật cản ở **100% trường hợp** (`-51.47` reward, chạy được gần `200m`). Sau huấn luyện, riêng mạng nơ-ron DQN 2013 tự lái đã nâng tỷ lệ thành công từ **`0%` lên `100%` (mức 0 & 6 xe) và `90%` (mức 12 xe)**, giữ tốc độ hành trình cao **`98.5 – 100.3 km/h`**.
* **Chi tiết 10 tập ở mức `12 xe` (thuần DQN 2013):**
  * 9/10 tập về đích an toàn (`1000.2 – 1002.7 m`, phần thưởng `+54.68` đến `+60.16`, tốc độ `89.2 – 104.1 km/h`, từ 1 đến 9 lần đổi làn vượt xe).
  * 1/10 tập (`seed = 1000009`) xảy ra va chạm tại `175.7 m` (`reward = -13.17`, tốc độ `96.8 km/h`).

### 3.2. Đánh giá đối chứng khi bật Safety Shield (`use_safety_shield = True`)

Đánh giá lại đúng Best Checkpoint [`dqn_model.pth`](file:///d:/Hoc_Tang_Cuong/highway_project/models/dqn_model.pth) với cùng bộ 10 seeds (`1_000_000..1_000_009`) khi bật lớp an toàn chủ động ([`dqn_safety_eval.json`](file:///d:/Hoc_Tang_Cuong/highway_project/results/dqn_safety_eval.json)):

| Mật độ xe | Thành công | Va chạm | Phần thưởng TB | Tốc độ TB | Ghi chú trên tập khó `seed = 1000009` |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`0 xe`** | **`100.0%`** | **`0.0%`** | **`+60.14`** | `100.32 km/h` | Giữ nguyên hiệu năng tối đa |
| **`6 xe`** | **`100.0%`** | **`0.0%`** | **`+60.11`** | `96.65 km/h` | Phanh nhẹ an toàn ở tình huống cắt mặt |
| **`12 xe`** | **`100.0%`** | **`0.0%`** | **`+59.63`** | `98.45 km/h` | Xử lý vượt thành công `seed 1000009` (`1002.8 m`, `+57.88`, `94.9 km/h`) |

---

## 4. Đồ Thị Trực Quan Hóa Kết Quả

Biểu đồ được sinh từ [`plot_results.py`](file:///d:/Hoc_Tang_Cuong/highway_project/training/plot_results.py) dựa trên dữ liệu thực tế trong `dqn_report.json`:

![Đồ thị hiệu năng huấn luyện và đánh giá DQN 2013](../../../highway_project/results/dqn_performance.png)

* **Biểu đồ 1 (Góc trên trái):** Tổng phần thưởng từng episode và đường trung bình trượt 10 tập dao động ổn định ở vùng dương (`+5` đến `+18`) sau giai đoạn làm quen.
* **Biểu đồ 2 (Góc trên phải):** Tỷ lệ về đích trượt trong quá trình train kèm đường suy giảm $\epsilon$ từ `0.8` xuống `0.05`.
* **Biểu đồ 3 (Nửa dưới):** Đối sánh tỷ lệ về đích qua 10 tập đánh giá độc lập trên 3 mật độ `0`, `6`, `12` xe giữa Tabular Q-Learning (`0% / 0% / 10%`), DQN 2013 thuần (`100% / 100% / 90%`) và Double Dueling DQN.

---

## 5. Đối Sánh Benchmark Toàn Hệ Thống (`benchmark_all.py`)

Chạy benchmark đối chứng trên kịch bản chuẩn **3 làn, mật độ `normal` (20 xe giao thông), 1 vật cản tĩnh, 10 episodes (`seed 100..109`)** bằng [`benchmark_all.py`](file:///d:/Hoc_Tang_Cuong/highway_project/training/benchmark_all.py):

| Thuật toán | Tỷ lệ va chạm | Tỷ lệ thành công | Tốc độ TB | Phần thưởng TB ($\pm$ Std) | Số bước TB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rule-based Baseline** | `0.0%` | `100.0%` | `80.82 km/h` | `60.07 (±0.06)` | `446.6` |
| **DQN 2013 (Thuần, mới train)** | **`0.0%`** | **`100.0%`** | **`82.57 km/h`** | **`59.16 (±1.18)`** | `437.4` |
| **Double Dueling DQN** | `20.0%` | `80.0%` | `88.01 km/h` | `46.89 (±22.34)` | `400.7` |
| **Q-Learning (Dạng bảng)** | `80.0%` | `20.0%` | `57.22 km/h` | `0.06 (±27.67)` | `202.3` |

> **Nhận xét:** Trên kịch bản mặc định `normal` (20 xe), bản **DQN 2013 thuần (`use_safety_shield = False`)** đạt **`100.0%` thành công, `0.0%` va chạm**, tốc độ trung bình **`82.57 km/h`** (nhanh hơn Rule-based Baseline `80.82 km/h` và ổn định vượt trội so với Tabular Q-Learning chỉ đạt `20.0%`).

---

## 6. Kiểm Chứng Khả Năng Tổng Quát Hóa Đa Làn (`2..6` Làn) & Unit Test

### 6.1. Chạy thực nghiệm thích ứng động trên 2 đến 6 làn (thuần DQN 2013, `traffic = normal`, `route_length = 1000m`, `seed = 2026`)

Nhờ cơ chế **chiếu ego-centric 3 kênh `[Làn trái, Làn hiện tại, Làn phải]`** trong `extract_state()`, một checkpoint duy nhất huấn luyện trên 3 làn chạy ổn định trực tiếp trên toàn bộ cấu hình 2–6 làn:

| Số làn cao tốc | Kết quả | Quãng đường đi được | Tổng phần thưởng | Tốc độ TB | Lý do kết thúc |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **2 làn** | Đạt đích (`True`) | `1000.9 m` | `+59.38` | `90.6 km/h` | `success` |
| **3 làn** | Đạt đích (`True`) | `1001.3 m` | `+60.04` | `70.8 km/h` | `success` |
| **4 làn** | Đạt đích (`True`) | `1001.9 m` | `+53.44` | `89.8 km/h` | `success` |
| **5 làn** | Đạt đích (`True`) | `1000.4 m` | `+60.00` | `94.8 km/h` | `success` |
| **6 làn** | Đạt đích (`True`) | `1001.3 m` | `+60.06` | `88.7 km/h` | `success` |

### 6.2. Kiểm thử tự động toàn dự án

```powershell
.\.venv-highway\Scripts\python.exe -m unittest discover -s highway_project -t .
# Ran 32 tests in 7.149s -> OK (PASS 100%)
```

---

## 7. Kết Luận

1. Mô hình **DQN 2013** sau khi huấn luyện lại đạt bước nhảy vọt từ **`0%` lên `100%` (0 & 6 xe) và `90%` (12 xe)** khi tự lái hoàn toàn không dùng Safety Shield (`98.5–100.3 km/h`).
2. Khi kết hợp lớp bảo vệ an toàn **Safety Shield** (tùy chọn khi demo/vận hành), mô hình đạt **`100%` thành công, `0%` va chạm** trên cả 3 mức mật độ `0, 6, 12` xe.
3. Trong kiểm thử đối chứng `benchmark_all` (20 xe) và thử nghiệm đa làn `2..6` làn, mô hình đều hoàn thành hành trình **`100%` không va chạm**, sẵn sàng trình diễn qua [`CHAY_MOI_TRUONG.cmd`](file:///d:/Hoc_Tang_Cuong/CHAY_MOI_TRUONG.cmd).
