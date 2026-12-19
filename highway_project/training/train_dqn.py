"""Huấn luyện Deep Q-Network (DQN 2013 - PyTorch) với Replay Warmup, Curriculum Learning và Best Checkpoint.

Cấu trúc tổng thể của script:
1. warmup_replay_buffer(): Nạp trước kinh nghiệm từ Q-Learning vào Replay Buffer (không học sớm).
2. evaluate(): Đánh giá hiệu năng của agent ở chế độ khai thác thuần (epsilon = 0.0) trên tập seed cố định.
3. main(): Điều phối toàn bộ quy trình từ đọc tham số CLI -> Warmup -> Vòng lặp huấn luyện
   (Curriculum + DQN 2013) -> Validation định kỳ & lưu Best Checkpoint -> So sánh before/after -> Xuất JSON.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# Import tác nhân DQN 2013, tác nhân giáo viên Q-Learning (dùng cho warmup) và hàm tạo môi trường Gymnasium
from ..algorithms.dqn_agent import DEFAULT_MODEL, DQNAgent
from ..algorithms.q_agent import QLearningAgent
from ..environment.environment import make_env


def warmup_replay_buffer(agent: DQNAgent, env, num_episodes: int = 35) -> int:
    """[MỞ RỘNG SO VỚI DQN 2013 GỐC] Khởi động bộ đệm Replay Buffer bằng kinh nghiệm từ Q-Learning.

    Mục đích:
    - Tránh "khởi đầu lạnh" (cold start): ở các tập đầu, chọn hành động ngẫu nhiên gần như chỉ va chạm (-20),
      rất hiếm khi né được vật cản để nhận thưởng về đích (+10).
    - Vì DQN là thuật toán Off-Policy, có thể nạp trực tiếp dữ liệu từ tác nhân giáo viên (teacher)
      vào Replay Buffer để tạo phân phối dữ liệu đa dạng ban đầu.
    - Chỉ gọi push_experience() (chưa gọi learn()) để tránh mạng nơ-ron quá khớp vào dữ liệu teacher.

    Trả về số mẫu đã nạp (0 nếu chưa có file checkpoint q_learning.npz).
    """
    # Thử nạp mô hình Q-Learning đã huấn luyện trước làm giáo viên; nếu chưa có thì bỏ qua bước warmup
    try:
        teacher = QLearningAgent.load()
    except FileNotFoundError:
        print(
            "Không tìm thấy checkpoint Q-learning để warmup; bỏ qua bước warmup teacher.",
            flush=True,
        )
        return 0

    # Đặt epsilon nhỏ (5%) để teacher chủ yếu chạy theo chính sách tốt nhưng vẫn có nhiễu đa dạng trạng thái
    teacher.epsilon = 0.05
    # Dùng bộ sinh số ngẫu nhiên cục bộ cố định seed=1234 để dữ liệu warmup tái lập được giữa các lần chạy
    rng = np.random.default_rng(1234)
    print(f"Khởi động Replay Buffer với {num_episodes} episodes kinh nghiệm (chỉ nạp, chưa train)...", flush=True)

    for ep in range(num_episodes):
        # Xoay vòng cả 3 làn xuất phát (0, 1, 2) và chọn mật độ giao thông nhẹ-trung bình [0, 3, 6]
        lane_id = ep % 3
        traffic = int(rng.choice([0, 3, 6]))
        # Cấu hình chặng ngắn 260m (25s) với 1 vật cản cố định nằm đúng làn xuất phát để tăng mật độ tình huống né
        config = {
            "vehicles_count": traffic,
            "obstacle_count": 1,
            "obstacle_distance": float(rng.uniform(65, 120)),
            "initial_lane_id": lane_id,
            "route_length": 260.0,
            "duration": 25.0,
            "random_obstacles": False,
        }
        env.unwrapped.configure(config)
        obs, info = env.reset(seed=int(rng.integers(0, 1_000_000)))
        teacher.reset(seed=42)

        # Cho teacher chạy hết 1 tập và đẩy từng bước chuyển trạng thái (s, a, r, s', d) vào Replay Buffer của DQN
        while True:
            action = teacher.act(obs, info)
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            # Chỉ lưu trải nghiệm vào bộ đệm, KHÔNG gọi observe()/learn() để chưa cập nhật trọng số mạng ở bước này
            agent.push_experience(
                obs,
                action,
                reward,
                next_obs,
                terminated,
                truncated,
                info=info,
                next_info=next_info,
            )
            obs, info = next_obs, next_info
            if terminated or truncated:
                break

    print(f"Đã nạp {len(agent.buffer)} mẫu vào Replay Buffer.", flush=True)
    return len(agent.buffer)


def evaluate(agent: DQNAgent, *, traffic: int, seeds: list[int], config: dict | None = None) -> dict:
    """Đánh giá hiệu năng của agent trên một tập seeds cố định ở chế độ khai thác thuần (epsilon = 0.0).

    Lưu ý:
    - Nếu không truyền `config`, môi trường chạy theo cấu hình mặc định trong environment.py (route_length=1000m, duration=90s).
    - Trong quá trình đánh giá KHÔNG gọi observe() hay learn(), chỉ đọc obs/info để suy luận hành động.
    """
    env = make_env(config={"vehicles_count": traffic, **(config or {})})
    episodes = []
    # Lưu lại epsilon hiện tại rồi ép về 0.0 để đo chính xác chính sách tham lam (greedy) của mạng
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0  # Hoàn toàn khai thác khi đánh giá

    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            agent.reset(seed=seed)
            total_reward, speeds, lane_changes = 0.0, [], 0
            while True:
                # Chỉ dùng act() để lấy hành động từ mạng (và lớp an toàn nếu đang bật)
                action = agent.act(obs, info)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                # Quy đổi tốc độ từ m/s sang km/h để dễ đọc trên báo cáo
                speeds.append(info["speed"] * 3.6)
                # Đếm số lần yêu cầu chuyển làn (0: LANE_LEFT, 2: LANE_RIGHT)
                lane_changes += int(action in (0, 2))
                if terminated or truncated:
                    break
            # Ghi nhận đầy đủ chỉ số chi tiết của từng tập đánh giá
            episodes.append(
                {
                    "seed": seed,
                    "success": bool(info["is_success"]),
                    "crashed": bool(info["crashed"]),
                    "distance_m": float(info["distance_m"]),
                    "reward": float(total_reward),
                    "mean_speed_kmh": float(np.mean(speeds)) if speeds else 0.0,
                    "lane_change_requests": int(lane_changes),
                    "end_reason": str(info["end_reason"]),
                }
            )
    finally:
        # Đảm bảo luôn đóng môi trường và khôi phục epsilon cũ kể cả khi phát sinh lỗi
        env.close()
        agent.epsilon = old_epsilon

    # Tổng hợp 4 chỉ số trung bình trên toàn bộ tập seeds cùng chi tiết từng tập
    return {
        "traffic": traffic,
        "episodes": len(episodes),
        "success_rate": float(sum(row["success"] for row in episodes) / len(episodes)),
        "collision_rate": float(sum(row["crashed"] for row in episodes) / len(episodes)),
        "mean_reward": float(np.mean([row["reward"] for row in episodes])),
        "mean_speed_kmh": float(np.mean([row["mean_speed_kmh"] for row in episodes])),
        "details": episodes,
    }


def main():
    # =========================================================================
    # PHẦN 1: KHAI BÁO VÀ ĐỌC THAM SỐ DÒNG LỆNH (CLI)
    # =========================================================================
    parser = argparse.ArgumentParser(description="Huấn luyện Deep Q-Network (DQN 2013 - PyTorch).")
    parser.add_argument("--episodes", type=int, default=200, help="Số episode huấn luyện")
    parser.add_argument("--seed", type=int, default=2026, help="Hạt giống ngẫu nhiên")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate cho Adam")
    parser.add_argument("--learn-freq", type=int, default=2, help="Số bước môi trường giữa 2 lần gọi learn()")
    parser.add_argument("--min-buffer-size", type=int, default=1000, help="Số mẫu tối thiểu trước khi bắt đầu học")
    parser.add_argument(
        "--reward-clip",
        type=float,
        default=0.0,
        help="Ngưỡng cắt phần thưởng [-r, r] (mặc định 0 = tắt để giữ nguyên tín hiệu phạt va chạm)",
    )
    parser.add_argument(
        "--no-safety-shield",
        action="store_true",
        help="Tắt lớp an toàn trong act() để huấn luyện & đánh giá thuần DQN 2013",
    )
    parser.add_argument("--eval-freq", type=int, default=10, help="Chu kỳ (episode) đánh giá validation và lưu best model")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Số episode đánh giá mỗi mức traffic")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL, help="Nơi lưu mô hình .pth")
    parser.add_argument("--evaluate-only", action="store_true", help="Chỉ đánh giá mô hình đã có")
    parser.add_argument("--device", type=str, default="cpu", help="Thiết bị tính toán ('cpu' hoặc 'cuda')")
    args = parser.parse_args()

    # Kiểm tra hợp lệ tham số đầu vào
    if args.episodes < 1 or args.eval_episodes < 1:
        parser.error("Số episode phải lớn hơn 0")

    # Thiết lập các cờ điều khiển và biến theo dõi Best Checkpoint
    use_safety_shield = not args.no_safety_shield
    reward_clip = args.reward_clip if args.reward_clip > 0 else None
    start_time = time.perf_counter()
    logs = []
    best_episode = None
    best_score = -float("inf")
    best_val_success = 0.0

    # =========================================================================
    # PHẦN 2: PHÂN NHÁNH CHẾ ĐỘ CHỈ ĐÁNH GIÁ (--evaluate-only) HOẶC HUẤN LUYỆN
    # =========================================================================
    if args.evaluate_only:
        # Chế độ chỉ kiểm thử: nạp trực tiếp trọng số .pth đã lưu và nhảy xuống Phần 4
        agent = DQNAgent.load(args.output, device=args.device, use_safety_shield=use_safety_shield)
        print(f"Nạp mô hình từ {args.output} để đánh giá (safety_shield={use_safety_shield})...", flush=True)
    else:
        # [THUẬT TOÁN GỐC DQN 2013 - DÒNG 1 & 2]:
        # Khởi tạo Replay Buffer D (capacity=50000) và mạng đơn Q(phi, a; theta) với trọng số ngẫu nhiên
        agent = DQNAgent(
            seed=args.seed,
            device=args.device,
            lr=args.lr,
            learn_freq=args.learn_freq,
            min_buffer_size=args.min_buffer_size,
            reward_clip=reward_clip,
            use_safety_shield=use_safety_shield,
        )
        rng = np.random.default_rng(args.seed)
        env = make_env()

        # [MỞ RỘNG]: Tập seed cố định cho validation (500_000..500_001), tách biệt hoàn toàn với eval_seeds (1_000_000+)
        # để tránh rò rỉ dữ liệu (data leakage) khi chọn Best Checkpoint
        val_seeds = list(range(500_000, 500_002))
        val_config = {"route_length": 500.0, "duration": 50.0}

        # [MỞ RỘNG]: Nạp kinh nghiệm ban đầu từ Q-Learning vào buffer mà chưa cập nhật trọng số
        warmed_samples = warmup_replay_buffer(agent, env, num_episodes=40)
        # Nếu không có dữ liệu warmup, hạ ngưỡng min_buffer_size xuống 256 để mạng bắt đầu tự học sớm hơn
        if warmed_samples == 0 and agent.min_buffer_size > 256:
            agent.min_buffer_size = max(agent.batch_size, 256)
            print(
                f"Không có dữ liệu warmup -> tự giảm min_buffer_size xuống {agent.min_buffer_size} để học sớm hơn.",
                flush=True,
            )

        print(
            f"Bắt đầu huấn luyện DQN 2013 ({args.episodes} episodes, lr={args.lr}, "
            f"learn_freq={args.learn_freq}, min_buffer={agent.min_buffer_size}, "
            f"reward_clip={reward_clip}, safety_shield={use_safety_shield}) trên {agent.device}...",
            flush=True,
        )

        # =====================================================================
        # PHẦN 3: VÒNG LẶP HUẤN LUYỆN CHÍNH (CURRICULUM + LÕI DQN 2013 + VAL)
        # =====================================================================
        try:
            # [THUẬT TOÁN GỐC DQN 2013 - VÒNG LẶP NGOÀI]: for episode = 1, M do
            for episode in range(args.episodes):
                # Tính tiến độ huấn luyện p thuộc [0.0, 1.0]
                progress = episode / max(1, args.episodes - 1)

                # [MỞ RỘNG - CURRICULUM LEARNING]:
                # 25% số tập đầu chỉ chạy traffic=0 để học vững phản xạ né vật cản tĩnh;
                # 75% sau trộn ngẫu nhiên [0, 3, 6, 12] (cố ý giữ lại 0 để chống quên thảm họa trên đường trống)
                traffic = 0 if progress < 0.25 else int(rng.choice([0, 3, 6, 12]))
                initial_lane = int(episode % 3)  # Luân phiên xuất phát ở cả 3 làn 0, 1, 2
                config = {
                    "vehicles_count": traffic,
                    "obstacle_count": 1,
                    "obstacle_distance": float(rng.uniform(65, 140)),  # Ngẫu nhiên hóa khoảng cách tới vật cản
                    "initial_lane_id": initial_lane,
                    "route_length": 260.0,  # Chặng huấn luyện ngắn giúp tăng mật độ tình huống né và giảm thời gian chạy
                    "duration": 25.0,
                    "random_obstacles": False,  # Đặt vật cản đầu tiên nằm đúng làn ego để bắt buộc xe phải né
                }
                env.unwrapped.configure(config)

                # [THUẬT TOÁN GỐC DQN 2013]: Khởi tạo trạng thái đầu tập (obs, info)
                seed = int(rng.integers(0, 1_000_000))
                obs, info = env.reset(seed=seed)
                agent.reset(seed=seed)

                # [MỞ RỘNG]: Lịch giảm epsilon phi tuyến từ 0.8 về mức sàn 0.05 (ưu tiên thăm dò mạnh ở đầu, ổn định ở cuối)
                agent.epsilon = max(0.05, 0.8 * (1.0 - progress) ** 1.8)

                total_reward = 0.0
                ep_losses: list[float] = []

                # [THUẬT TOÁN GỐC DQN 2013 - VÒNG LẶP TRONG]: for t = 1, T do
                while True:
                    # 1. Chọn hành động a_t theo chính sách epsilon-greedy (kèm action masking & safety shield nếu bật)
                    action = agent.act(obs, info)

                    # 2. Thực thi a_t trên môi trường, nhận (s_{t+1}, r_t, terminated, truncated, info_{t+1})
                    next_obs, reward, terminated, truncated, next_info = env.step(action)

                    # 3. Lưu (phi_t, a_t, r_t, phi_{t+1}, d_t) vào Replay Buffer;
                    #    khi |D| >= min_buffer_size và env_steps % learn_freq == 0, observe() sẽ tự gọi agent.learn()
                    #    để lấy mini-batch, tính mục tiêu Bellman mạng đơn và cập nhật trọng số bằng MSELoss + Adam
                    loss = agent.observe(
                        obs,
                        action,
                        reward,
                        next_obs,
                        terminated,
                        truncated,
                        info=info,
                        next_info=next_info,
                    )
                    if loss is not None:
                        ep_losses.append(loss)

                    # Chuyển sang bước thời gian kế tiếp
                    obs, info = next_obs, next_info
                    total_reward += reward

                    # Dừng tập nếu va chạm, rời đường, về đích (terminated) hoặc hết thời gian (truncated)
                    if terminated or truncated:
                        break

                # Ghi log các chỉ số theo dõi của tập vừa hoàn thành (đặc biệt là mean_q để giám sát độ ổn định mạng đơn)
                mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
                logs.append(
                    {
                        "episode": episode + 1,
                        "reward": float(total_reward),
                        "success": bool(info["is_success"]),
                        "traffic": traffic,
                        "epsilon": float(agent.epsilon),
                        "mean_loss": mean_loss,
                        "mean_q": float(agent.last_q_mean),
                        "seed": seed,
                    }
                )

                # [MỞ RỘNG - VALIDATION & LƯU BEST CHECKPOINT]:
                # Vì DQN 2013 không có Target Network nên dễ dao động ở cuối quá trình học;
                # cần kiểm định định kỳ để giữ lại bộ trọng số tốt nhất thay vì lấy trọng số tập cuối.
                should_eval = ((episode + 1) % args.eval_freq == 0) or (episode + 1 == args.episodes)
                if should_eval:
                    # Chấm validation đều trên cả 3 mức giao thông (0, 6, 12) để tránh mô hình bị lệch về 1 mức traffic
                    val_results = [evaluate(agent, traffic=t, seeds=val_seeds, config=val_config) for t in (0, 6, 12)]
                    val_success = float(np.mean([r["success_rate"] for r in val_results]))
                    val_reward = float(np.mean([r["mean_reward"] for r in val_results]))
                    val_by_traffic = [round(r["success_rate"], 2) for r in val_results]
                    # Điểm tổng hợp ưu tiên tỷ lệ về đích (trọng số x100), dùng điểm thưởng để phân thắng bại khi hòa
                    val_score = val_success * 100.0 + val_reward

                    # Nếu đạt kỷ lục mới thì lưu ngay trọng số mạng đơn và metadata vào file .pth
                    is_best = val_score > best_score
                    if is_best:
                        best_score = val_score
                        best_episode = episode + 1
                        best_val_success = val_success
                        agent.save(
                            args.output,
                            metadata={
                                "episodes": args.episodes,
                                "best_episode": best_episode,
                                "val_success": val_success,
                                "val_reward": val_reward,
                                "val_by_traffic": {
                                    "0": val_results[0]["success_rate"],
                                    "6": val_results[1]["success_rate"],
                                    "12": val_results[2]["success_rate"],
                                },
                                "seed": args.seed,
                                "training_config": "Curriculum: 3 lanes, traffic [0,3,6,12], 1 obstacle, route 260m",
                            },
                        )

                    # In log dạng JSON định kỳ mỗi eval_freq tập để theo dõi quá trình hội tụ theo thời gian thực
                    recent_success = float(np.mean([row["success"] for row in logs[-10:]]))
                    recent_reward = float(np.mean([row["reward"] for row in logs[-10:]]))
                    recent_loss = float(np.mean([row["mean_loss"] for row in logs[-10:]]))
                    print(
                        json.dumps(
                            {
                                "episode": episode + 1,
                                "steps": agent.training_steps,
                                "recent_success": round(recent_success, 3),
                                "recent_reward": round(recent_reward, 2),
                                "recent_loss": round(recent_loss, 4),
                                "mean_q": round(agent.last_q_mean, 3),
                                "val_success": round(val_success, 3),
                                "val_0_6_12": val_by_traffic,
                                "val_reward": round(val_reward, 2),
                                "best_saved": is_best,
                                "epsilon": round(agent.epsilon, 3),
                                "elapsed_s": round(time.perf_counter() - start_time, 1),
                            }
                        ),
                        flush=True,
                    )
                elif episode == 0:
                    # In log ngay sau tập đầu tiên để xác nhận vòng lặp huấn luyện đã khởi chạy bình thường
                    print(
                        json.dumps(
                            {
                                "episode": 1,
                                "steps": agent.training_steps,
                                "recent_success": float(info["is_success"]),
                                "recent_reward": round(total_reward, 2),
                                "epsilon": round(agent.epsilon, 3),
                                "elapsed_s": round(time.perf_counter() - start_time, 1),
                            }
                        ),
                        flush=True,
                    )

            print(
                f"Hoàn tất huấn luyện. Best checkpoint ở episode {best_episode} "
                f"(val_success={best_val_success:.3f}) đã lưu tại: {args.output}",
                flush=True,
            )

        finally:
            # Luôn đóng môi trường huấn luyện kể cả khi người dùng nhấn Ctrl+C
            env.close()

        # Nạp lại đúng Best Checkpoint đã lưu (thay vì giữ trọng số tập cuối) để đánh giá công bằng ở Phần 4
        agent = DQNAgent.load(args.output, device=args.device, use_safety_shield=use_safety_shield)

    # =========================================================================
    # PHẦN 4: ĐÁNH GIÁ ĐỐI CHỨNG (BEFORE VS AFTER) VÀ XUẤT BÁO CÁO JSON
    # =========================================================================
    # Khởi tạo tác nhân chưa huấn luyện (untrained) với CÙNG cấu hình safety_shield để so sánh công bằng
    agent.epsilon = 0.0
    untrained = DQNAgent(
        seed=999,
        device=args.device,
        epsilon=0.0,
        use_safety_shield=use_safety_shield,
    )
    # Tập seed kiểm thử độc lập (1_000_000+), hoàn toàn không trùng với seed train hay val_seeds
    eval_seeds = list(range(1_000_000, 1_000_000 + args.eval_episodes))

    report = {
        "algorithm": "dqn_2013_pytorch",
        "model": str(args.output),
        "best_episode": best_episode,
        "use_safety_shield": use_safety_shield,
        "training_steps": agent.training_steps,
        "buffer_size": len(agent.buffer),
        "training_history": logs,
        "evaluation": [],
    }

    print("\n--- ĐÁNH GIÁ MÔ HÌNH TRÊN CÁC MỨC GIAO THÔNG ---", flush=True)
    # Chấm điểm song song trước (before) và sau huấn luyện (after) trên cả 3 mức mật độ giao thông (0, 6, 12)
    for traffic in (0, 6, 12):
        before = evaluate(untrained, traffic=traffic, seeds=eval_seeds)
        after = evaluate(agent, traffic=traffic, seeds=eval_seeds)
        report["evaluation"].append({"traffic": traffic, "before": before, "after": after})
        print(
            json.dumps(
                {
                    "traffic": traffic,
                    "before_success": before["success_rate"],
                    "after_success": after["success_rate"],
                    "after_collision": after["collision_rate"],
                    "after_mean_speed": round(after["mean_speed_kmh"], 1),
                }
            ),
            flush=True,
        )

    # Lưu toàn bộ lịch sử huấn luyện và kết quả đánh giá ra file results/dqn_report.json phục vụ vẽ biểu đồ/báo cáo
    report["elapsed_s"] = time.perf_counter() - start_time
    report_path = Path(__file__).resolve().parent.parent / "results" / "dqn_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBáo cáo chi tiết đã lưu tại: {report_path}", flush=True)


if __name__ == "__main__":
    main()