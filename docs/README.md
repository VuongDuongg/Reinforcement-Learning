# Danh Mục Tài Liệu Nghiên Cứu & Báo Cáo Dự Án (Docs Directory)

Kho tài liệu được tổ chức phân tầng rõ ràng theo từng chủ đề chuyên môn, giúp việc tra cứu mã nguồn, lý thuyết toán học và báo cáo trở nên thuận tiện và nhanh chóng.

```text
docs/
├── README.md                      # Mục lục & hướng dẫn tra cứu tổng quan (File này)
├── moi_truong/                    # 1. TÀI LIỆU VỀ MÔI TRƯỜNG & QUY TẮC MDP
│   ├── GIAI_THICH_CODE_MOI_TRUONG.md     # Giải thích chi tiết từng dòng code môi trường cao tốc
│   ├── GIAI_THICH_CODE_MOI_TRUONG.docx   # Bản Word định dạng chuyên nghiệp sẵn sàng in ấn
│   ├── BAO_CAO_QUY_TAC_MOI_TRUONG_VA_MDP.md   # Lý thuyết toán học Markov Decision Process (MDP)
│   ├── BAO_CAO_QUY_TAC_MOI_TRUONG_VA_MDP.docx # Bản Word báo cáo quy tắc môi trường & MDP
│   ├── DE_XUAT_MOI_TRUONG.md             # Đề xuất cải tiến môi trường (làn, xe, chướng ngại vật)
│   └── KIEN_THUC_CHUNG_MOI_TRUONG_THAY_THANH.md # Ghi chú & yêu cầu bài toán từ giảng viên
├── thuat_toan/                    # 2. TÀI LIỆU VỀ THUẬT TOÁN HỌC TĂNG CƯỜNG (RL)
│   ├── dqn/                              # Chuyên đề Thuật toán 1: Deep Q-Network & MARL
│   │   ├── BAO_CAO_KET_QUA_DQN.md        # Báo cáo minh chứng kết quả huấn luyện & đánh giá DQN 2013
│   │   ├── BAO_CAO_KET_QUA_DQN.docx      # Bản Word báo cáo kết quả kèm đồ thị nhúng
│   │   ├── GIAI_THICH_CODE_DQN.md        # Giải thích chi tiết mã nguồn DQN 2013, QNetwork, Buffer & Train
│   │   ├── MA_GIA_DQN.md                 # Mã giả (Pseudocode) chuẩn DQN 2013 & ánh xạ mã nguồn
│   │   ├── THUAT_TOAN_DQN.md             # Lý thuyết DQN 2013, kiến trúc mạng & phân tích so sánh
│   │   └── BAO_CAO_TH2.md                # Thuật toán đa tác nhân (MARL) & Q-learning (NetLogo)
│   └── ddqn/                             # Chuyên đề Thuật toán 2: Double Dueling DQN (Ngô Tuấn Anh)
│       ├── THUAT_TOAN_DDQN.md            # Lý thuyết Double Dueling DQN, kiến trúc V(s)/A(s,a) & Soft Update
│       └── GIAI_THICH_CODE_DDQN.md       # Giải thích chi tiết mã nguồn DuelingQNetwork, train_ddqn & tích hợp GUI
├── bao_cao_thuyet_trinh/          # 3. SLIDE BÁO CÁO & THUYẾT TRÌNH
│   └── SLIDE_THUYET_TRINH_BUOI_2.md      # Đề cương & nội dung slide thuyết trình nhóm buổi 2
├── hinh_anh/                      # 4. HÌNH ẢNH GIAO DIỆN & MINH HỌA KẾT QUẢ
│   ├── preview_main_view.png             # Ảnh giao diện chính tinh gọn 4 nút điều khiển
│   ├── preview_menu_view.png             # Ảnh Bảng Menu Cài Đặt nổi trung tâm (Popup Settings)
│   ├── preview_gui_dashboard.png         # Ảnh bảng đo cảm biến radar và telemetry
│   └── preview_interactive.png           # Ảnh minh họa xe né vật cản trên cao tốc
├── cong_cu/                       # 5. CÔNG CỤ XUẤT TÀI LIỆU
│   └── export_docx.py                    # Script tự động xuất markdown sang Word docx chuẩn đẹp
└── superpowers/                   # 6. KẾ HOẠCH PHÁT TRIỂN & TIẾN ĐỘ THỰC HIỆN
    └── plans/                            # Kế hoạch chi tiết theo từng nhiệm vụ
```

---

## 1. Tài Liệu Môi Trường & Quy Tắc MDP (`docs/moi_truong/`)

| Tên Tài Liệu | Định Dạng | Mô Tả Tóm Tắt |
| :--- | :---: | :--- |
| [**`GIAI_THICH_CODE_MOI_TRUONG.md`**](file:///d:/Hoc_Tang_Cuong/docs/moi_truong/GIAI_THICH_CODE_MOI_TRUONG.md) | Markdown | Phân tích chi tiết toàn bộ mã nguồn `LaneObstacleEnv`: không gian trạng thái, không gian hành động, hàm phần thưởng đa mục tiêu, cảm biến radar 180m và cơ chế vật lý. |
| [**`GIAI_THICH_CODE_MOI_TRUONG.docx`**](file:///d:/Hoc_Tang_Cuong/docs/moi_truong/GIAI_THICH_CODE_MOI_TRUONG.docx) | Word .docx | Bản Word thiết kế theo phong cách Corporate Tech Palette, kẻ bảng và định dạng code block sẵn sàng in ấn/nộp bài. |
| [**`BAO_CAO_QUY_TAC_MOI_TRUONG_VA_MDP.md`**](file:///d:/Hoc_Tang_Cuong/docs/moi_truong/BAO_CAO_QUY_TAC_MOI_TRUONG_VA_MDP.md) | Markdown | Đặc tả mô hình Markov Decision Process (MDP): Bộ 5 thành phần $(S, A, P, R, \gamma)$, phương trình Bellman và các ràng buộc biên cao tốc. |
| [**`BAO_CAO_QUY_TAC_MOI_TRUONG_VA_MDP.docx`**](file:///d:/Hoc_Tang_Cuong/docs/moi_truong/BAO_CAO_QUY_TAC_MOI_TRUONG_VA_MDP.docx) | Word .docx | Bản Word báo cáo quy tắc môi trường và MDP. |
| [**`DE_XUAT_MOI_TRUONG.md`**](file:///d:/Hoc_Tang_Cuong/docs/moi_truong/DE_XUAT_MOI_TRUONG.md) | Markdown | Bản đề xuất thiết kế môi trường: chuyển đổi sang HighwayEnv + Gymnasium, hỗ trợ 2..6 làn và 3 cấp độ mật độ xe. |
| [**`KIEN_THUC_CHUNG_MOI_TRUONG_THAY_THANH.md`**](file:///d:/Hoc_Tang_Cuong/docs/moi_truong/KIEN_THUC_CHUNG_MOI_TRUONG_THAY_THANH.md) | Markdown | Tổng hợp kiến thức nền tảng, ghi chú và các lưu ý quan trọng từ bài giảng của thầy. |

---

## 2. Tài Liệu Về Thuật Toán Học Tăng Cường (`docs/thuat_toan/`)

| Tên Tài Liệu | Mô Tả Tóm Tắt |
| :--- | :--- |
| [**`dqn/BAO_CAO_KET_QUA_DQN.md`**](file:///d:/Hoc_Tang_Cuong/docs/thuat_toan/dqn/BAO_CAO_KET_QUA_DQN.md) | **Báo cáo minh chứng kết quả huấn luyện & đánh giá DQN 2013 ([`.docx`](file:///d:/Hoc_Tang_Cuong/docs/thuat_toan/dqn/BAO_CAO_KET_QUA_DQN.docx)):**<br>• Thống kê hội tụ 200 episodes & Best Checkpoint ở Episode 130 (`val_success = 1.000`).<br>• So sánh Before (`0%`) vs After (`100% / 100% / 90%`) thuần DQN 2013 và đối chứng Safety Shield (`100%`).<br>• Kết quả benchmark đối sánh 4 thuật toán, kiểm thử đa làn `2..6` và đồ thị minh họa. |
| [**`dqn/GIAI_THICH_CODE_DQN.md`**](file:///d:/PTAPP/Reinforcement-Learning/docs/thuat_toan/dqn/GIAI_THICH_CODE_DQN.md) | **Giải thích chi tiết toàn bộ mã nguồn thuật toán Deep Q-Network (Thuật toán 1 - Dương Quốc Vượng):**<br>• Phân tích kiến trúc mạng nơ-ron sâu `QNetwork` (2 tầng ẩn `[128, 128]`, khởi tạo Kaiming/Xavier).<br>• Cấu trúc bộ đệm kinh nghiệm tái nghiệm `ReplayBuffer` (50,000 transitions, xử lý cờ terminated/truncated).<br>• Giải thuật chiếu tương đối 3 kênh theo góc nhìn Ego (`extract_state`), tự động thích ứng với cao tốc 2..6 làn.<br>• Tầng an toàn chủ động trong `act()`: Action Masking, Safe Lane Filter, bảo toàn chuyển làn và Anti-stall chống chết máy.<br>• Công thức toán học DQN 2013 (mạng đơn không Target Network) và hàm mất mát `MSELoss` trong `learn()`, cắt tỉa gradient.<br>• Vòng lặp huấn luyện Curriculum Learning và bộ 8 bài unit test trong `test_dqn.py`. |
| [**`dqn/MA_GIA_DQN.md`**](file:///d:/Hoc_Tang_Cuong/docs/thuat_toan/dqn/MA_GIA_DQN.md) | **Mã giả (Pseudocode) thuật toán DQN 2013:**<br>• Trình bày từng bước từ khởi tạo, Warmup Replay Buffer, Curriculum Learning, cập nhật Bellman MSELoss đến lưu Best Checkpoint, kèm bảng ánh xạ trực tiếp sang `dqn_agent.py` và `train_dqn.py`. |
| [**`dqn/THUAT_TOAN_DQN.md`**](file:///d:/PTAPP/Reinforcement-Learning/docs/thuat_toan/dqn/THUAT_TOAN_DQN.md) | **Tài liệu chuyên sâu về lý thuyết thuật toán Deep Q-Network (DQN 2013):**<br>• Tại sao DQN phù hợp với bài toán xe né vật cản.<br>• Phân tích phạm vi áp dụng (khi nào nên dùng DQN, khi nào không nên dùng).<br>• So sánh chi tiết hiệu năng giữa Tabular Q-learning và DQN.<br>• Kiến trúc mạng nơ-ron (68 đầu vào, 2 tầng ẩn ReLU [128, 128], 5 đầu ra $Q$).<br>• Cơ chế chiếu tương đối 3 kênh thích ứng động cho 2..6 làn đường.<br>• Đặc tả dữ liệu trả về `(obs, reward, terminated, truncated, info, sensors)` chuẩn Gymnasium API.<br>• Hướng dẫn tùy biến kịch bản qua Menu Cài Đặt và tham số dòng lệnh CLI. |
| [**`ddqn/THUAT_TOAN_DDQN.md`**](file:///d:/PTAPP/Reinforcement-Learning/docs/thuat_toan/ddqn/THUAT_TOAN_DDQN.md) | **Lý thuyết thuật toán Double Dueling DQN (Thuật toán 2 - Ngô Tuấn Anh):**<br>• 3 trụ cột toán học: Kiến trúc Dueling tách nhánh $V(s)$ và $A(s, a)$ (Mean Centering chống không định danh), Double Q-Learning chống Overestimation Bias, và Soft Target Update (Polyak Averaging $\tau = 0.005$).<br>• Sơ đồ kiến trúc mạng `DuelingQNetwork` và bảng so sánh đối sánh Q-Learning vs Double DQN vs Double Dueling DQN.<br>• Hướng dẫn huấn luyện, chạy mô phỏng và kiểm thử. |
| [**`ddqn/GIAI_THICH_CODE_DDQN.md`**](file:///d:/PTAPP/Reinforcement-Learning/docs/thuat_toan/ddqn/GIAI_THICH_CODE_DDQN.md) | **Giải thích chi tiết mã nguồn Double Dueling DQN (`ddqn_agent.py` & `train_ddqn.py`):**<br>• Phân tích từng dòng code lớp `DuelingQNetwork`, `forward_streams()`, `DoubleDuelingDQNAgent(DQNAgent)`.<br>• Cơ chế `soft_update_target()` tại chỗ và vòng học `learn()` với Huber Loss + Gradient Clipping.<br>• Chi tiết tích hợp `--algo ddqn`, chuyển thuật toán trực tiếp không reset xe trong `run.py` / `view.py` và bộ 6 unit tests trong `test_ddqn.py`. |
| [**`dqn/BAO_CAO_TH2.md`**](file:///d:/PTAPP/Reinforcement-Learning/docs/thuat_toan/dqn/BAO_CAO_TH2.md) | **Báo cáo thực hành 2 (NetLogo MARL4AV):**<br>• Thuật toán học tăng cường đa tác nhân (Multi-Agent RL).<br>• Bảng Q-learning cục bộ phân tán.<br>• Phân tích hành vi hợp tác và tránh va chạm giữa các xe tự hành. |

---

## 3. Slide Báo Cáo & Thuyết Trình (`docs/bao_cao_thuyet_trinh/`)

| Tên Tài Liệu | Mô Tả Tóm Tắt |
| :--- | :--- |
| [**`SLIDE_THUYET_TRINH_BUOI_2.md`**](file:///d:/Hoc_Tang_Cuong/docs/bao_cao_thuyet_trinh/SLIDE_THUYET_TRINH_BUOI_2.md) | Kịch bản trình bày, cấu trúc slide, số liệu thực nghiệm và kết luận phân tích cho buổi báo cáo nhóm trước hội đồng/lớp học. |

---

## 4. Hình Ảnh Giao Diện & Kết Quả (`docs/hinh_anh/`)

- [**`preview_main_view.png`**](file:///d:/Hoc_Tang_Cuong/docs/hinh_anh/preview_main_view.png): Màn hình chính khi đóng Menu — siêu tinh gọn chỉ với 4 nút điều khiển ở đáy.
- [**`preview_menu_view.png`**](file:///d:/Hoc_Tang_Cuong/docs/hinh_anh/preview_menu_view.png): Bảng Menu Cài Đặt nổi trung tâm (Popup Settings) — phân nhóm rõ ràng (số làn, mật độ xe, tốc độ, kịch bản mẫu, chế độ lái).
- [**`preview_gui_dashboard.png`**](file:///d:/Hoc_Tang_Cuong/docs/hinh_anh/preview_gui_dashboard.png): Toàn cảnh giao diện HUD 60 FPS với thẻ telemetry và cảm biến an toàn.

---

## 5. Công Cụ Hỗ Trợ Xuất Tài Liệu (`docs/cong_cu/`)

- [**`export_docx.py`**](file:///d:/Hoc_Tang_Cuong/docs/cong_cu/export_docx.py): Script Python sử dụng thư viện `python-docx` để tự động render toàn bộ tài liệu giải thích code sang file Word `.docx` chuẩn xuất bản.
  ```powershell
  & "d:\Hoc_Tang_Cuong\.venv-highway\Scripts\python.exe" docs\cong_cu\export_docx.py
  ```
