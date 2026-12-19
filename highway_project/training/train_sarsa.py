"""Huấn luyện Episodic Semi-gradient SARSA (PyTorch) — Ngô Tuấn Anh (2351170570)."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

from ..algorithms.sarsa_agent import DEFAULT_MODEL, SarsaAgent
from ..environment.environment import make_env


def evaluate(agent: SarsaAgent, *, traffic: int, seeds: list[int], config: dict | None = None) -> dict:
    env = make_env(config={"vehicles_count": traffic, **(config or {})})
    episodes = []
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            agent.reset(seed=seed)
            total_reward, speeds, lane_changes = 0.0, [], 0
            while True:
                action = agent.act(obs, info)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                speeds.append(info["speed"] * 3.6)
                lane_changes += int(action in (0, 2))
                if terminated or truncated:
                    break
            episodes.append({
                "seed": seed,
                "success": bool(info["is_success"]),
                "crashed": bool(info["crashed"]),
                "distance_m": float(info["distance_m"]),
                "reward": float(total_reward),
                "mean_speed_kmh": float(np.mean(speeds)) if speeds else 0.0,
                "lane_change_requests": int(lane_changes),
                "end_reason": str(info["end_reason"]),
            })
    finally:
        env.close()
        agent.epsilon = old_epsilon

    return {
        "traffic": traffic,
        "episodes": len(episodes),
        "success_rate": float(sum(row["success"] for row in episodes) / len(episodes)),
        "collision_rate": float(sum(row["crashed"] for row in episodes) / len(episodes)),
        "mean_reward": float(np.mean([row["reward"] for row in episodes])),
        "mean_speed_kmh": float(np.mean([row["mean_speed_kmh"] for row in episodes])),
        "mean_lane_changes": float(np.mean([row["lane_change_requests"] for row in episodes])),
        "details": episodes,
    }


def _quick_validation_score(agent: SarsaAgent) -> tuple[float, float, float, float]:
    scenarios = [
        {"lanes_count": 3, "vehicles_count": 0, "initial_speed": 25.0, "random_obstacles": True, "obstacle_count": 2, "route_length": 520.0, "duration": 45.0},
        {"lanes_count": 3, "vehicles_count": 8, "initial_speed": 25.0, "random_obstacles": True, "obstacle_count": 2, "route_length": 520.0, "duration": 45.0},
        {"lanes_count": 2, "vehicles_count": 8, "initial_speed": 25.0, "random_obstacles": True, "obstacle_count": 2, "route_length": 520.0, "duration": 45.0},
        {"lanes_count": 4, "vehicles_count": 16, "initial_speed": 25.0, "random_obstacles": True, "obstacle_count": 2, "route_length": 520.0, "duration": 45.0},
    ]
    old_eps = agent.epsilon
    agent.epsilon = 0.0
    succs, crashes, speeds, lcs = [], [], [], []
    try:
        for idx, cfg in enumerate(scenarios):
            env = make_env(config=cfg)
            try:
                for offset in range(2):
                    seed = 900_000 + idx * 10 + offset
                    obs, info = env.reset(seed=seed)
                    agent.reset(seed=seed)
                    ep_spds, lc = [], 0
                    while True:
                        a = agent.act(obs, info)
                        obs, _, term, trunc, info = env.step(a)
                        ep_spds.append(info["speed_kmh"])
                        lc += int(a in (0, 2))
                        if term or trunc:
                            break
                    succs.append(float(info["is_success"]))
                    crashes.append(float(info["crashed"]))
                    speeds.append(float(np.mean(ep_spds)))
                    lcs.append(float(lc))
            finally:
                env.close()
    finally:
        agent.epsilon = old_eps

    success_rate = float(np.mean(succs))
    collision_rate = float(np.mean(crashes))
    mean_speed = float(np.mean(speeds))
    mean_lc = float(np.mean(lcs))
    score = success_rate * 100.0 - collision_rate * 140.0 + mean_speed * 0.55 - max(0.0, mean_lc - 3.0) * 1.5
    return score, success_rate, mean_speed, mean_lc


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện Episodic Semi-gradient SARSA (PyTorch - Ngô Tuấn Anh).")
    parser.add_argument("--episodes", type=int, default=260, help="Số episode huấn luyện (mặc định 260)")
    parser.add_argument("--seed", type=int, default=2026, help="Hạt giống ngẫu nhiên")
    parser.add_argument("--alpha", type=float, default=0.002, help="Bước học α ban đầu cho SGD")
    parser.add_argument("--gamma", type=float, default=0.94, help="Hệ số chiết khấu γ")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Số episode đánh giá mỗi mức traffic")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL, help="Nơi lưu trọng số mạng Semi-gradient SARSA (.pth)")
    parser.add_argument("--evaluate-only", action="store_true", help="Chỉ đánh giá mô hình đã lưu")
    args = parser.parse_args()

    if args.episodes < 1 or args.eval_episodes < 1:
        parser.error("Số episode phải lớn hơn 0")

    start_time = time.perf_counter()
    logs = []

    if args.evaluate_only:
        agent = SarsaAgent.load(args.output)
        print(f"Nạp mô hình Semi-gradient SARSA từ {args.output} để đánh giá...", flush=True)
    else:
        # [Mã giả 1, 2, 3]: Khởi tạo mạng q̂(S, A, w), tham số α, γ và trọng số w
        agent = SarsaAgent(seed=args.seed, learning_rate=args.alpha, gamma=args.gamma)
        rng = np.random.default_rng(args.seed)
        env = make_env()

        print(
            f"Bắt đầu huấn luyện Episodic Semi-gradient SARSA ({args.episodes} episodes, α={args.alpha}, γ={args.gamma})...",
            flush=True,
        )

        best_score = -1e9
        best_state_dict = copy.deepcopy(agent.q_net.state_dict())

        try:
            # [Mã giả 4]: Loop for each episode:
            for episode in range(args.episodes):
                progress = episode / max(1, args.episodes - 1)

                if progress < 0.25:
                    lanes_count = int(rng.choice([2, 3, 3]))
                    traffic = 0
                    init_speed = float(rng.choice([20.0, 25.0, 30.0]))
                    use_random_obs = (episode % 2 == 1) and (progress >= 0.10)
                else:
                    lanes_count = int(rng.choice([2, 3, 3, 4]))
                    traffic = int(rng.choice([0, 6, 12, 18])) if progress >= 0.50 else int(rng.choice([0, 6, 12]))
                    init_speed = float(rng.choice([15.0, 20.0, 25.0, 30.0]))
                    use_random_obs = (episode % 2 == 1)

                initial_lane = int(rng.integers(0, lanes_count))
                flow_choice = int(rng.choice([0, 1, 2]))
                t_min, t_max = [(10.0, 18.0), (14.0, 26.5), (21.0, 32.0)][flow_choice]

                config = {
                    "lanes_count": lanes_count,
                    "vehicles_count": traffic,
                    "initial_lane_id": initial_lane,
                    "initial_speed": init_speed,
                    "max_speed": 30.0,
                    "traffic_speed_min": t_min,
                    "traffic_speed_max": t_max,
                    "obstacle_count": 2 if use_random_obs else 1,
                    "obstacle_distance": float(rng.uniform(70, 115)),
                    "route_length": 420.0 if use_random_obs else 280.0,
                    "duration": 36.0 if use_random_obs else 26.0,
                    "random_obstacles": use_random_obs,
                    "speed_weight": 0.40,
                    "low_speed_penalty": -0.50,
                    "danger_penalty": -1.2,
                    "collision_penalty": -20.0,
                    "lane_change_penalty": -0.12,
                }
                env.unwrapped.configure(config)

                seed = int(rng.integers(0, 1_000_000))
                # [Mã giả 2]: Algorithm parameters: step size α > 0, small ε > 0
                agent.epsilon = max(0.02, 0.75 * (1.0 - progress) ** 2.0)
                agent.set_learning_rate(max(args.alpha * 0.15, args.alpha * (1.0 - 0.85 * progress)))

                # [Mã giả 5]: S, A ← initial state and action of episode (e.g., ε-greedy)
                obs, info = env.reset(seed=seed)
                agent.reset(seed=seed)
                state = agent.extract_state(info)
                action = agent.choose_action(state, agent.available(info))

                total_reward = 0.0
                td_errors = []

                # [Mã giả 6]: Loop for each step of episode:
                while True:
                    # [Mã giả 7]: Take action A, observe R, S'
                    next_obs, reward, terminated, truncated, next_info = env.step(action)
                    total_reward += reward

                    # [Mã giả 8]: If S' is terminal:
                    if terminated and not truncated:
                        # [Mã giả 9]: w ← w + α [R - q̂(S, A, w)] ∇q̂(S, A, w)
                        td_err = agent.learn(state, action, reward, terminated=True)
                        td_errors.append(abs(td_err))
                        obs, info = next_obs, next_info
                        # [Mã giả 10]: Go to next episode
                        break

                    # [Mã giả 11]: Choose A' as a function of q̂(S', ·, w) (e.g., ε-greedy)
                    next_state = agent.extract_state(next_info)
                    next_action = agent.choose_action(next_state, agent.available(next_info))

                    # [Mã giả 12]: w ← w + α [R + γ q̂(S', A', w) - q̂(S, A, w)] ∇q̂(S, A, w)
                    td_err = agent.learn(
                        state,
                        action,
                        reward,
                        next_state,
                        next_action,
                        terminated=False,
                    )
                    td_errors.append(abs(td_err))

                    # [Mã giả 13]: S ← S'; A ← A'
                    state, action = next_state, next_action
                    obs, info = next_obs, next_info

                    if truncated:
                        break

                logs.append({
                    "episode": episode + 1,
                    "reward": float(total_reward),
                    "success": bool(info["is_success"]),
                    "traffic": traffic,
                    "lanes": lanes_count,
                    "epsilon": float(agent.epsilon),
                    "alpha": float(agent.learning_rate),
                    "mean_abs_td": float(np.mean(td_errors)) if td_errors else 0.0,
                    "seed": seed,
                })

                if (episode + 1) % 15 == 0 or episode == 0 or episode == args.episodes - 1:
                    recent_success = float(np.mean([row["success"] for row in logs[-20:]]))
                    recent_reward = float(np.mean([row["reward"] for row in logs[-20:]]))
                    val_info = {}
                    if progress >= 0.30 or episode == args.episodes - 1:
                        score, val_succ, val_spd, val_lc = _quick_validation_score(agent)
                        val_info = {
                            "val_score": round(score, 2),
                            "val_success": round(val_succ, 3),
                            "val_speed": round(val_spd, 1),
                            "val_lc": round(val_lc, 1),
                        }
                        if score >= best_score:
                            best_score = score
                            best_state_dict = copy.deepcopy(agent.q_net.state_dict())
                    print(
                        json.dumps({
                            "episode": episode + 1,
                            "steps": agent.training_steps,
                            "recent_success": round(recent_success, 3),
                            "recent_reward": round(recent_reward, 2),
                            "epsilon": round(agent.epsilon, 3),
                            "alpha": round(agent.learning_rate, 5),
                            "elapsed_s": round(time.perf_counter() - start_time, 1),
                            **val_info,
                        }),
                        flush=True,
                    )

            agent.q_net.load_state_dict(best_state_dict)
            agent.save(
                args.output,
                metadata={
                    "episodes": args.episodes,
                    "seed": args.seed,
                    "best_val_score": round(float(best_score), 3),
                    "training_config": "Episodic Semi-gradient SARSA (PyTorch MLP [64,64], SGD, 2..4 lanes, 0..18 traffic, 54..108 km/h)",
                },
            )
            print(f"Đã lưu mô hình Semi-gradient SARSA tại: {args.output}", flush=True)
        finally:
            env.close()

    agent.epsilon = 0.0
    untrained = SarsaAgent(seed=999, epsilon=0.0)
    eval_seeds = list(range(1_000_000, 1_000_000 + args.eval_episodes))

    report = {
        "algorithm": "semi_gradient_sarsa_pytorch",
        "author": "Ngo Tuan Anh (2351170570)",
        "model": str(args.output),
        "training_steps": agent.training_steps,
        "state_dim": agent.state_dim,
        "hidden_dims": agent.hidden_dims,
        "alpha": args.alpha,
        "gamma": agent.gamma,
        "training_history": logs,
        "evaluation": [],
    }

    print("\n--- ĐÁNH GIÁ SEMI-GRADIENT SARSA TRÊN CÁC MỨC GIAO THÔNG ---", flush=True)
    for traffic in (0, 6, 12):
        before = evaluate(untrained, traffic=traffic, seeds=eval_seeds)
        after = evaluate(agent, traffic=traffic, seeds=eval_seeds)
        report["evaluation"].append({"traffic": traffic, "before": before, "after": after})
        print(
            json.dumps({
                "traffic": traffic,
                "before_success": before["success_rate"],
                "after_success": after["success_rate"],
                "after_collision": after["collision_rate"],
                "after_mean_speed": round(after["mean_speed_kmh"], 1),
                "after_lane_changes": round(after["mean_lane_changes"], 1),
            }),
            flush=True,
        )

    report["elapsed_s"] = time.perf_counter() - start_time
    report_path = Path(__file__).resolve().parent.parent / "results" / "sarsa_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBáo cáo chi tiết đã lưu tại: {report_path}", flush=True)


if __name__ == "__main__":
    main()
