"""Huấn luyện Proximal Policy Optimization (PPO-Clip) với PyTorch.

Thành viên phụ trách: Nguyễn Hồng Thái (MSV: 2351170619)
Nhóm: N1_65KTPM - Đại học Thủy Lợi
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..algorithms.ppo_agent import DEFAULT_MODEL as DEFAULT_PPO_MODEL, PPOAgent
from ..environment.environment import make_env


def evaluate(agent: PPOAgent, *, traffic: int, seeds: list[int], config: dict | None = None) -> dict:
    """Đánh giá hiệu năng của PPO agent trên tập seeds xác định (hoàn toàn deterministic)."""
    env = make_env(config={"vehicles_count": traffic, **(config or {})})
    episodes = []

    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            agent.reset(seed=seed)
            total_reward, speeds, lane_changes = 0.0, [], 0
            while True:
                # Khi đánh giá, dùng deterministic=True (chọn hành động xác suất cao nhất)
                action = agent.act(obs, info, deterministic=True)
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
    parser = argparse.ArgumentParser(description="Huấn luyện PPO-Clip (PyTorch) - Nguyễn Hồng Thái.")
    parser.add_argument("--episodes", type=int, default=120, help="Số episode huấn luyện")
    parser.add_argument("--rollout-steps", type=int, default=512, help="Số bước thu thập trước mỗi lần update PPO")
    parser.add_argument("--seed", type=int, default=2026, help="Hạt giống ngẫu nhiên")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Số episode đánh giá mỗi mức traffic")
    parser.add_argument("--output", type=Path, default=DEFAULT_PPO_MODEL, help="Nơi lưu mô hình .pth")
    parser.add_argument("--evaluate-only", action="store_true", help="Chỉ đánh giá mô hình đã có")
    parser.add_argument("--device", type=str, default="cpu", help="Thiết bị tính toán ('cpu' hoặc 'cuda')")
    parser.add_argument("--lr-actor", type=float, default=3e-4, help="Learning rate của Actor")
    parser.add_argument("--lr-critic", type=float, default=1e-3, help="Learning rate của Critic")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="Hệ số clip epsilon của PPO")
    args = parser.parse_args()

    if args.episodes < 1 or args.eval_episodes < 1:
        parser.error("Số episode phải lớn hơn 0")

    start_time = time.perf_counter()
    logs = []

    if args.evaluate_only:
        agent = PPOAgent.load(args.output, device=args.device)
        print(f"Nạp mô hình PPO từ {args.output} để đánh giá...", flush=True)
    else:
        agent = PPOAgent(
            lr_actor=args.lr_actor,
            lr_critic=args.lr_critic,
            clip_epsilon=args.clip_eps,
            seed=args.seed,
            device=args.device,
        )
        rng = np.random.default_rng(args.seed)
        env = make_env()

        print(f"Bắt đầu huấn luyện PPO-Clip ({args.episodes} episodes) trên thiết bị {agent.device}...", flush=True)
        step_count = 0

        try:
            for episode in range(args.episodes):
                progress = episode / max(1, args.episodes - 1)
                traffic = 0 if progress < 0.25 else int(rng.choice([3, 6, 12]))
                initial_lane = int(episode % 3)
                config = {
                    "vehicles_count": traffic,
                    "obstacle_count": 1,
                    "obstacle_distance": float(rng.uniform(65, 140)),
                    "initial_lane_id": initial_lane,
                    "route_length": 260.0,
                    "duration": 25.0,
                    "random_obstacles": False,
                }
                env.unwrapped.configure(config)

                seed = int(rng.integers(0, 1_000_000))
                obs, info = env.reset(seed=seed)
                agent.reset(seed=seed)

                total_reward = 0.0
                last_metrics = None

                while True:
                    # Lấy mẫu hành động stochastically trong khi train
                    action = agent.act(obs, info, deterministic=False)
                    next_obs, reward, terminated, truncated, next_info = env.step(action)
                    agent.observe(obs, action, reward, next_obs, terminated, truncated, info, next_info)

                    obs, info = next_obs, next_info
                    total_reward += reward
                    step_count += 1

                    # Khi gom đủ rollout_steps hoặc kết thúc episode thì update PPO
                    done = bool(terminated or truncated)
                    if len(agent.buffer) >= args.rollout_steps or (done and len(agent.buffer) >= 128):
                        update_metrics = agent.learn(
                            last_next_obs=next_obs,
                            last_info=next_info,
                            last_done=done,
                        )
                        if update_metrics:
                            last_metrics = update_metrics

                    if done:
                        break

                logs.append({
                    "episode": episode + 1,
                    "reward": float(total_reward),
                    "success": bool(info["is_success"]),
                    "traffic": traffic,
                    "seed": seed,
                    "actor_loss": last_metrics.get("actor_loss", 0.0) if last_metrics else 0.0,
                    "critic_loss": last_metrics.get("critic_loss", 0.0) if last_metrics else 0.0,
                })

                if (episode + 1) % 10 == 0 or episode == 0:
                    recent_success = float(np.mean([row["success"] for row in logs[-10:]]))
                    recent_reward = float(np.mean([row["reward"] for row in logs[-10:]]))
                    print(
                        json.dumps({
                            "episode": episode + 1,
                            "training_steps": agent.training_steps,
                            "recent_success": round(recent_success, 3),
                            "recent_reward": round(recent_reward, 2),
                            "actor_loss": round(logs[-1]["actor_loss"], 4),
                            "critic_loss": round(logs[-1]["critic_loss"], 4),
                            "elapsed_s": round(time.perf_counter() - start_time, 1),
                        }),
                        flush=True,
                    )

            # Cập nhật buffer còn sót lại (nếu có)
            if len(agent.buffer) > 0:
                agent.learn(last_next_obs=obs, last_info=info, last_done=True)

            # Lưu mô hình PPO
            agent.save(
                args.output,
                metadata={
                    "author": "Nguyễn Hồng Thái",
                    "episodes": args.episodes,
                    "seed": args.seed,
                    "training_config": "Curriculum PPO: 3 lanes, 0->12 traffic, 1 obstacle, route 260m",
                },
            )
            print(f"Đã lưu mô hình PPO tại: {args.output}", flush=True)

        finally:
            env.close()

    # Đánh giá sau huấn luyện
    untrained = PPOAgent(seed=999, device=args.device)
    eval_seeds = list(range(1_000_000, 1_000_000 + args.eval_episodes))

    report = {
        "author": "Nguyễn Hồng Thái (MSV: 2351170619)",
        "algorithm": "ppo_clip_pytorch",
        "model": str(args.output),
        "training_steps": agent.training_steps,
        "training_history": logs,
        "hyperparameters": {
            "clip_epsilon": agent.clip_epsilon,
            "gamma": agent.gamma,
            "gae_lambda": agent.gae_lambda,
            "value_coef": agent.value_coef,
            "entropy_coef": agent.entropy_coef,
            "max_grad_norm": agent.max_grad_norm,
            "ppo_epochs": agent.ppo_epochs,
            "batch_size": agent.batch_size,
        },
        "evaluation": [],
    }

    print("\n--- ĐÁNH GIÁ MÔ HÌNH PPO TRÊN CÁC MỨC GIAO THÔNG ---", flush=True)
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
            }),
            flush=True,
        )

    report["elapsed_s"] = time.perf_counter() - start_time
    report_path = Path(__file__).resolve().parent.parent / "results" / "ppo_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBáo cáo chi tiết đã lưu tại: {report_path}", flush=True)


if __name__ == "__main__":
    main()
