"""Huấn luyện Double Q-learning (xấp xỉ tuyến tính) cho xe tự lái né vật cản.

Chạy (từ thư mục gốc repo, trong .venv-highway):
    python -m highway_project.train_double_q                    # train + đánh giá
    python -m highway_project.train_double_q --episodes 400     # train lâu hơn
    python -m highway_project.train_double_q --evaluate-only    # chỉ đánh giá model đã lưu

Vòng lặp bên dưới bám theo mã giả Sutton & Barto (2018) trang 136, đánh số [MG x]
giống trong algorithms/double_q_agent.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..algorithms.double_q_agent import DEFAULT_MODEL, DoubleQLearningAgent
from ..environment.environment import make_env

REPORT_PATH = Path(__file__).resolve().parent.parent / "results" / "double_q_report.json"
EVAL_SEEDS_START = 1_000_000  # cùng bộ seed đánh giá với DQN/SARSA để so sánh công bằng


# ====================================================================== KỊCH BẢN TRAIN
def training_config(rng: np.random.Generator, progress: float) -> dict:
    """Cấu hình môi trường cho một episode, khó dần theo tiến độ train (curriculum).

    Mọi khoá ở đây là khoá trong LaneObstacleEnv.default_config() (environment/environment.py)
    và được nạp bằng env.unwrapped.configure(config) trước env.reset().
      - giai đoạn 1 (0-30%)  : đường vắng, chỉ có xe hỏng → học kỹ năng né vật cản
      - giai đoạn 2 (30-60%) : thêm 0-10 xe → học chọn làn an toàn
      - giai đoạn 3 (60-100%): 0-20 xe, 2-5 làn, nhiều vật cản ngẫu nhiên → tổng quát hoá
    """
    if progress < 0.3:
        lanes, traffic, n_obs = int(rng.integers(2, 4)), 0, int(rng.integers(1, 3))
    elif progress < 0.6:
        lanes, traffic, n_obs = int(rng.integers(2, 5)), int(rng.choice([0, 5, 10])), 2
    else:
        lanes, traffic, n_obs = int(rng.integers(2, 6)), int(rng.choice([0, 6, 12, 20])), int(rng.integers(2, 4))

    route = 450.0 if n_obs <= 2 else 700.0
    return {
        "lanes_count": lanes,
        "vehicles_count": traffic,
        "initial_lane_id": int(rng.integers(0, lanes)),
        "initial_speed": float(rng.choice([15.0, 20.0, 25.0])),
        "obstacle_count": n_obs,
        "obstacle_distance": float(rng.uniform(80.0, 130.0)),
        "obstacle_spacing": 200.0,
        "random_obstacles": bool(rng.random() < 0.6),
        "route_length": route,
        # Giới hạn thời gian ứng với tốc độ trung bình ~54 km/h: bò chậm sẽ bị hết giờ (−10).
        # (Bản thử với route/10 cho agent học kiểu "chạy chậm cho an toàn", chỉ ~45 km/h.)
        "duration": route / 15.0,
        # Định hình phần thưởng nhẹ khi train (khi đánh giá dùng phần thưởng mặc định):
        "speed_weight": 0.3,           # gấp đôi mặc định 0.15 → khuyến khích giữ tốc độ cao
        "danger_penalty": -0.5,        # phạt mạnh hơn khi bám quá sát / TTC < 2 s
        "lane_change_penalty": -0.05,  # hạn chế đổi làn liên tục vô ích
    }


# ====================================================================== ĐÁNH GIÁ
def run_episode(env, agent: DoubleQLearningAgent, seed: int) -> dict:
    """Chạy 1 episode với chính sách tham lam (ε = 0), không học."""
    obs, info = env.reset(seed=seed)
    agent.reset(seed=seed)
    total, speeds, lane_changes = 0.0, [], 0
    while True:
        a = agent.act(obs, info)
        obs, r, terminated, truncated, info = env.step(a)
        total += r
        speeds.append(info["speed_kmh"])
        lane_changes += int(a in (0, 2))
        if terminated or truncated:
            break
    return {
        "seed": seed,
        "success": bool(info["is_success"]),
        "crashed": bool(info["crashed"]),
        "distance_m": float(info["distance_m"]),
        "reward": float(total),
        "mean_speed_kmh": float(np.mean(speeds)),
        "lane_change_requests": lane_changes,
        "end_reason": str(info["end_reason"]),
    }


def evaluate(agent: DoubleQLearningAgent, *, traffic: int, seeds: list[int], config: dict | None = None) -> dict:
    env = make_env(config={"vehicles_count": traffic, **(config or {})})
    old_eps, agent.epsilon = agent.epsilon, 0.0
    try:
        rows = [run_episode(env, agent, s) for s in seeds]
    finally:
        env.close()
        agent.epsilon = old_eps
    return {
        "traffic": traffic,
        "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "collision_rate": float(np.mean([r["crashed"] for r in rows])),
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "mean_speed_kmh": float(np.mean([r["mean_speed_kmh"] for r in rows])),
        "mean_lane_changes": float(np.mean([r["lane_change_requests"] for r in rows])),
        "details": rows,
    }


def validation_score(agent: DoubleQLearningAgent) -> tuple[float, float, float]:
    """Điểm kiểm tra nhanh trên 6 kịch bản cố định (seed riêng, không trùng seed đánh giá).

    Dùng để giữ lại bộ trọng số tốt nhất trong quá trình train: thành công +100,
    va chạm −150, cộng thêm chút điểm tốc độ để không học kiểu "bò chậm cho an toàn".
    Quãng đường và thời gian giữ ĐÚNG mặc định của môi trường (1000 m / 90 s) như lúc đánh giá.
    Bản trước dùng 600 m / 60 s, dễ hơn nên chọn nhầm checkpoint chạy chậm.
    """
    cases = [(3, 0), (2, 6), (3, 12), (4, 12), (3, 20), (5, 20)]
    succ, crash, spd = [], [], []
    for i, (lanes, traffic) in enumerate(cases):
        r = evaluate(agent, traffic=traffic, seeds=[700_000 + i],
                     config={"lanes_count": lanes, "obstacle_count": 2, "random_obstacles": True})
        succ.append(r["success_rate"]); crash.append(r["collision_rate"]); spd.append(r["mean_speed_kmh"])
    s, c, v = float(np.mean(succ)), float(np.mean(crash)), float(np.mean(spd))
    return s * 100.0 - c * 150.0 + v * 0.3, s, c


# ====================================================================== TRAIN
def train(agent: DoubleQLearningAgent, episodes: int, seed: int, alpha: float) -> list[dict]:
    rng = np.random.default_rng(seed)
    env = make_env(seed=seed)
    logs: list[dict] = []
    best = (-np.inf, agent.w1.copy(), agent.w2.copy())
    start = time.perf_counter()
    try:
        # [MG 3] Loop for each episode:
        for ep in range(episodes):
            progress = ep / max(1, episodes - 1)
            env.unwrapped.configure(training_config(rng, progress))
            # ε giảm dần từ 1.0 → 0.05: đầu khám phá nhiều, cuối khai thác.
            agent.epsilon = max(0.05, 1.0 - progress / 0.7)
            # α giảm tuyến tính về 20% để trọng số hội tụ ổn định cuối quá trình.
            agent.learning_rate = alpha * (1.0 - 0.8 * progress)

            # [MG 4] Initialize S: reset môi trường, lấy info rồi tính đặc trưng x(S).
            ep_seed = int(rng.integers(0, 1_000_000))
            obs, info = env.reset(seed=ep_seed)
            agent.reset(seed=ep_seed)
            x = agent.extract_features(info)
            total, deltas = 0.0, []

            # [MG 5] Loop for each step of episode:
            while True:
                # [MG 6] Choose A from S using the policy ε-greedy in Q1 + Q2
                a = agent.choose_action(x, agent.available(info))

                # [MG 7] Take action A, observe R, S'
                #   R  = phần thưởng do LaneObstacleEnv._rewards() tính (tốc độ, nguy hiểm,
                #        đổi làn, va chạm −20, ra khỏi đường −10, về đích +10, hết giờ −10)
                #   S' = lấy từ next_info["sensors"] → đặc trưng x(S')
                #   terminated = va chạm / ra khỏi đường / về đích (trạng thái kết thúc thật)
                #   truncated  = hết thời gian `duration` (bị cắt ngang, KHÔNG phải terminal)
                obs, r, terminated, truncated, info = env.step(a)
                total += r
                x_next = agent.extract_features(info)

                # [MG 8]/[MG 9] tung đồng xu 0.5 rồi cập nhật Q1 hoặc Q2 (nằm trong agent.learn).
                # Nếu S' là terminal thì Q(S', ·) = 0 nên không bootstrap. Nếu chỉ hết giờ
                # thì vẫn bootstrap bằng Q(S', ·), vì xe thật vẫn có thể chạy tiếp.
                deltas.append(abs(agent.learn(x, a, r, x_next, agent.available(info), terminated=terminated)))

                # [MG 10] S ← S'
                x = x_next

                # [MG 11] until S is terminal (hoặc bị cắt do hết giờ)
                if terminated or truncated:
                    break

            logs.append({
                "episode": ep + 1, "reward": round(total, 3), "success": bool(info["is_success"]),
                "end_reason": info["end_reason"], "epsilon": round(agent.epsilon, 3),
                "alpha": round(agent.learning_rate, 5), "mean_abs_td": round(float(np.mean(deltas)), 4),
            })

            if (ep + 1) % 20 == 0 or ep == episodes - 1:
                recent = logs[-20:]
                msg = {
                    "episode": ep + 1, "steps": agent.training_steps,
                    "recent_success": round(float(np.mean([l["success"] for l in recent])), 2),
                    "recent_reward": round(float(np.mean([l["reward"] for l in recent])), 2),
                    "epsilon": round(agent.epsilon, 3), "elapsed_s": round(time.perf_counter() - start, 1),
                }
                if progress >= 0.4:
                    score, s, c = validation_score(agent)
                    msg.update(val_score=round(score, 1), val_success=round(s, 2), val_collision=round(c, 2))
                    if score >= best[0]:
                        best = (score, agent.w1.copy(), agent.w2.copy())
                print(json.dumps(msg), flush=True)
    finally:
        env.close()

    if np.isfinite(best[0]):
        agent.w1, agent.w2 = best[1], best[2]  # giữ bộ trọng số có điểm kiểm tra tốt nhất
        agent.metadata["best_val_score"] = round(float(best[0]), 2)
    return logs


def main():
    p = argparse.ArgumentParser(description="Huấn luyện Double Q-learning (xấp xỉ tuyến tính).")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--alpha", type=float, default=0.01, help="bước học α")
    p.add_argument("--gamma", type=float, default=0.95, help="hệ số chiết khấu γ")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--evaluate-only", action="store_true")
    args = p.parse_args()
    if args.episodes < 1 or args.eval_episodes < 1:
        p.error("Số episode phải lớn hơn 0")

    start = time.perf_counter()
    logs: list[dict] = []
    if args.evaluate_only:
        agent = DoubleQLearningAgent.load(args.output)
    else:
        agent = DoubleQLearningAgent(seed=args.seed, learning_rate=args.alpha, gamma=args.gamma)
        print(f"Train Double Q-learning: {args.episodes} episodes, α={args.alpha}, γ={args.gamma}", flush=True)
        logs = train(agent, args.episodes, args.seed, args.alpha)
        agent.save(args.output, metadata={"episodes": args.episodes, "seed": args.seed,
                                          "best_val_score": agent.metadata.get("best_val_score")})
        print(f"Đã lưu model: {args.output}", flush=True)
        print("\nTrọng số đã học, trung bình (W1+W2)/2:\n" + agent.explain(), flush=True)

    untrained = DoubleQLearningAgent(seed=999)
    seeds = list(range(EVAL_SEEDS_START, EVAL_SEEDS_START + args.eval_episodes))
    report = {
        "algorithm": "double_q_learning_linear",
        "source": "Sutton & Barto (2018), Reinforcement Learning: An Introduction, p.136",
        "model": str(args.output),
        "training_steps": agent.training_steps,
        "alpha": args.alpha,
        "gamma": agent.gamma,
        "training_history": logs,
        "evaluation": [],
    }
    print("\n--- ĐÁNH GIÁ (môi trường mặc định: 3 làn, 1000 m, phần thưởng gốc) ---", flush=True)
    for traffic in (0, 6, 12):
        before = evaluate(untrained, traffic=traffic, seeds=seeds)
        after = evaluate(agent, traffic=traffic, seeds=seeds)
        report["evaluation"].append({"traffic": traffic, "before": before, "after": after})
        print(json.dumps({
            "traffic": traffic, "before_success": before["success_rate"],
            "after_success": after["success_rate"], "after_collision": after["collision_rate"],
            "after_speed_kmh": round(after["mean_speed_kmh"], 1),
            "after_lane_changes": round(after["mean_lane_changes"], 1),
        }), flush=True)

    report["elapsed_s"] = time.perf_counter() - start
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBáo cáo: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
