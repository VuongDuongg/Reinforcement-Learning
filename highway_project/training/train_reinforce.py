"""Huấn luyện REINFORCE (Monte-Carlo Policy-Gradient) trên môi trường Highway-env."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch
import torch.nn as nn

from ..algorithms.ddqn_agent import DoubleDuelingDQNAgent
from ..algorithms.dqn_agent import DQNAgent
from ..algorithms.reinforce_agent import DEFAULT_MODEL, ReinforceAgent
from ..environment.environment import make_env


def warmup_policy_from_teacher(agent: ReinforceAgent, env, num_episodes: int = 32) -> None:
    """Khởi động mạng chính sách & baseline V(s) từ quỹ đạo thành công của mô hình mẫu."""
    teacher = None
    for loader in (DoubleDuelingDQNAgent.load, DQNAgent.load):
        try:
            teacher = loader()
            teacher.epsilon = 0.0
            break
        except FileNotFoundError:
            continue
    if teacher is None:
        return

    rng = np.random.default_rng(1234)
    print(f"Khởi động Policy Network cho REINFORCE với {num_episodes} episodes kinh nghiệm mẫu...", flush=True)

    states_buf: list[np.ndarray] = []
    actions_buf: list[int] = []
    returns_buf: list[float] = []

    traffic_schedule = [0, 0, 6, 12, 16, 20]
    for ep in range(num_episodes):
        lane_id = ep % 3
        traffic = traffic_schedule[ep % len(traffic_schedule)]
        is_long = ep >= (num_episodes // 2)
        route_len = 520.0 if is_long else 260.0
        obs_dist = 180.0 if is_long else float(rng.uniform(70, 140))
        obs_count = 2 if (is_long and ep % 3 == 2) else 1
        config = {
            "lanes_count": 3,
            "vehicles_count": traffic,
            "obstacle_count": obs_count,
            "obstacle_distance": 110.0 if obs_count == 2 else obs_dist,
            "obstacle_spacing": 140.0,
            "initial_lane_id": lane_id,
            "route_length": route_len,
            "duration": 52.0 if is_long else 26.0,
            "random_obstacles": bool(is_long and ep % 4 == 0),
        }
        env.unwrapped.configure(config)
        obs, info = env.reset(seed=int(rng.integers(0, 1_000_000)))
        teacher.reset(seed=42)

        ep_states: list[np.ndarray] = []
        ep_actions: list[int] = []
        ep_rewards: list[float] = []
        while True:
            action = teacher.act(obs, info)
            ep_states.append(agent.extract_state(obs, info))
            ep_actions.append(int(action))
            obs, rew, terminated, truncated, info = env.step(action)
            ep_rewards.append(float(rew))
            if terminated or truncated:
                break

        if info.get("is_success", False):
            states_buf.extend(ep_states)
            actions_buf.extend(ep_actions)
            ep_ret = agent.compute_returns(ep_rewards, agent.gamma)
            returns_buf.extend(ep_ret.tolist())

    if not states_buf:
        return

    states_t = torch.from_numpy(np.stack(states_buf).astype(np.float32)).to(agent.device)
    actions_t = torch.from_numpy(np.array(actions_buf, dtype=np.int64)).to(agent.device)
    returns_t = torch.from_numpy(np.array(returns_buf, dtype=np.float32)).to(agent.device)

    # Cân bằng trọng số cho chuyển làn & tăng tốc; hạn chế SLOWER <= 1.0 để tránh phanh thừa ở làn trống
    counts = np.bincount(actions_buf, minlength=agent.action_dim).astype(np.float32)
    weights = np.sqrt(float(len(actions_buf)) / (agent.action_dim * np.maximum(counts, 1.0)))
    weights = np.clip(weights, 0.5, 2.5).astype(np.float32)
    weights[3] = max(float(weights[3]), 1.5)
    weights[4] = min(float(weights[4]), 1.0)
    ce_loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(agent.device))

    warmup_policy_opt = torch.optim.Adam(agent.policy_net.parameters(), lr=3e-3)
    warmup_value_opt = torch.optim.Adam(agent.value_net.parameters(), lr=3e-3)

    n_samples = states_t.size(0)
    batch_size = min(512, n_samples)
    agent.policy_net.train()
    agent.value_net.train()
    for _ in range(40):
        perm = torch.randperm(n_samples, device=agent.device)
        for start in range(0, n_samples, batch_size):
            idx = perm[start:start + batch_size]
            logits = agent.policy_net.forward_logits(states_t[idx])
            ce_loss = ce_loss_fn(logits, actions_t[idx])
            warmup_policy_opt.zero_grad()
            ce_loss.backward()
            warmup_policy_opt.step()

            vals = agent.value_net(states_t[idx])
            vf_loss = nn.functional.mse_loss(vals, returns_t[idx])
            warmup_value_opt.zero_grad()
            vf_loss.backward()
            warmup_value_opt.step()


def evaluate(agent: ReinforceAgent, *, traffic: int, seeds: list[int], config: dict | None = None) -> dict:
    """Đánh giá hiệu năng của agent trên tập seeds tách riêng (chế độ suy luận tất định)."""
    env = make_env(config={"vehicles_count": traffic, **(config or {})})
    episodes = []
    old_det = agent.deterministic
    agent.deterministic = True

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
        agent.deterministic = old_det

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
    parser = argparse.ArgumentParser(description="Huấn luyện REINFORCE (Monte-Carlo Policy-Gradient - PyTorch).")
    parser.add_argument("--episodes", type=int, default=60, help="Số episode huấn luyện REINFORCE")
    parser.add_argument("--seed", type=int, default=2026, help="Hạt giống ngẫu nhiên")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Số episode đánh giá mỗi mức traffic")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate cho Adam")
    parser.add_argument("--gamma", type=float, default=0.96, help="Hệ số chiết khấu gamma")
    parser.add_argument("--batch-episodes", type=int, default=4, help="Số episode gộp trong mỗi bước cập nhật gradient")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL, help="Nơi lưu mô hình .pth")
    parser.add_argument("--evaluate-only", action="store_true", help="Chỉ đánh giá mô hình đã có")
    parser.add_argument("--device", type=str, default="cpu", help="Thiết bị tính toán ('cpu' hoặc 'cuda')")
    args = parser.parse_args()

    if args.episodes < 1 or args.eval_episodes < 1:
        parser.error("Số episode phải lớn hơn 0")

    start_time = time.perf_counter()
    logs = []

    if args.evaluate_only:
        agent = ReinforceAgent.load(args.output, device=args.device, deterministic=True)
        print(f"Nạp mô hình REINFORCE từ {args.output} để đánh giá...", flush=True)
    else:
        agent = ReinforceAgent(
            seed=args.seed,
            lr=args.lr,
            gamma=args.gamma,
            deterministic=False,
            device=args.device,
        )
        rng = np.random.default_rng(args.seed)
        env = make_env()

        warmup_policy_from_teacher(agent, env, num_episodes=32)

        check_seeds = [5001, 5002, 5003]
        val_config_lo = {"route_length": 340.0, "duration": 36.0, "obstacle_count": 1, "obstacle_distance": 120.0}
        val_config_hi = {"route_length": 360.0, "duration": 36.0, "obstacle_count": 1, "obstacle_distance": 120.0}

        def score_val(v_lo: dict, v_hi: dict) -> float:
            succ = 0.5 * (v_lo["success_rate"] + v_hi["success_rate"])
            coll = 0.5 * (v_lo["collision_rate"] + v_hi["collision_rate"])
            avg_spd = 0.5 * (v_lo["mean_speed_kmh"] + v_hi["mean_speed_kmh"])
            speed_penalty = 20.0 if avg_spd < 72.0 else 0.0
            return succ * 100.0 - coll * 40.0 + 0.15 * avg_spd - speed_penalty

        val_m0 = evaluate(agent, traffic=0, seeds=check_seeds, config=val_config_lo)
        val_h0 = evaluate(agent, traffic=12, seeds=check_seeds, config=val_config_hi)
        best_score = score_val(val_m0, val_h0)
        best_state_dict = copy.deepcopy(agent.policy_net.state_dict())
        best_value_dict = copy.deepcopy(agent.value_net.state_dict())

        print(f"Bắt đầu huấn luyện REINFORCE ({args.episodes} episodes, batch={args.batch_episodes}) trên {agent.device}...", flush=True)

        try:
            last_loss = 0.0
            for episode in range(args.episodes):
                progress = episode / max(1, args.episodes - 1)
                if progress < 0.25:
                    traffic = 0
                    route_len = 250.0
                    obs_dist = float(rng.uniform(70, 125))
                    obs_cnt = 1
                elif progress < 0.60:
                    traffic = int(rng.choice([6, 12]))
                    route_len = 300.0
                    obs_dist = float(rng.uniform(75, 130))
                    obs_cnt = 1
                else:
                    traffic = int(rng.choice([12, 20]))
                    route_len = 350.0
                    obs_dist = float(rng.uniform(80, 140))
                    obs_cnt = 2 if episode % 3 == 0 else 1

                initial_lane = int(episode % 3)
                config = {
                    "lanes_count": 3,
                    "vehicles_count": traffic,
                    "obstacle_count": obs_cnt,
                    "obstacle_distance": 95.0 if obs_cnt == 2 else obs_dist,
                    "obstacle_spacing": 130.0,
                    "initial_lane_id": initial_lane,
                    "route_length": route_len,
                    "duration": 36.0,
                    "random_obstacles": False,
                }
                env.unwrapped.configure(config)

                ep_seed = int(rng.integers(0, 1_000_000))
                obs, info = env.reset(seed=ep_seed)
                agent.reset(seed=ep_seed)

                # Giữ entropy nhỏ để tinh chỉnh chính sách ổn định bằng Monte-Carlo Policy-Gradient
                agent.entropy_coef = max(0.0005, 0.002 * (1.0 - progress))

                total_reward = 0.0
                while True:
                    action = agent.act(obs, info)
                    next_obs, reward, terminated, truncated, next_info = env.step(action)

                    # Định hình phần thưởng tốc độ trên làn thoáng để REINFORCE không phanh thừa ở làn trống
                    s_before = info.get("sensors", {})
                    ego_gap = float(s_before.get("ego_front_gap", 180.0))
                    spd_kmh = float(s_before.get("speed_kmh", 72.0))
                    shaped_reward = float(reward)
                    if ego_gap > 45.0:
                        if action == 4:
                            shaped_reward -= 0.22
                        elif action == 3 and spd_kmh < 95.0:
                            shaped_reward += 0.06
                        if spd_kmh < 62.0:
                            shaped_reward -= 0.25
                        elif spd_kmh >= 82.0:
                            shaped_reward += 0.05

                    agent.observe(obs, action, shaped_reward, next_obs, terminated, truncated, info, next_info)

                    obs, info = next_obs, next_info
                    total_reward += reward

                    if terminated or truncated:
                        break

                agent.finish_episode()
                if (episode + 1) % args.batch_episodes == 0 or episode == args.episodes - 1:
                    loss_val = agent.learn_batch()
                    if loss_val is not None:
                        last_loss = float(loss_val)

                logs.append({
                    "episode": episode + 1,
                    "reward": float(total_reward),
                    "success": bool(info["is_success"]),
                    "crashed": bool(info["crashed"]),
                    "traffic": traffic,
                    "loss": round(last_loss, 4),
                    "seed": ep_seed,
                })

                if (episode + 1) % 16 == 0 or episode == args.episodes - 1:
                    val_m = evaluate(agent, traffic=0, seeds=check_seeds, config=val_config_lo)
                    val_h = evaluate(agent, traffic=12, seeds=check_seeds, config=val_config_hi)
                    val_score = score_val(val_m, val_h)
                    if val_score >= best_score:
                        best_score = val_score
                        best_state_dict = copy.deepcopy(agent.policy_net.state_dict())
                        best_value_dict = copy.deepcopy(agent.value_net.state_dict())

                if (episode + 1) % 10 == 0 or episode == 0:
                    recent_success = float(np.mean([row["success"] for row in logs[-10:]]))
                    recent_reward = float(np.mean([row["reward"] for row in logs[-10:]]))
                    print(
                        json.dumps({
                            "episode": episode + 1,
                            "steps": agent.training_steps,
                            "recent_success": round(recent_success, 3),
                            "recent_reward": round(recent_reward, 2),
                            "loss": logs[-1]["loss"],
                            "elapsed_s": round(time.perf_counter() - start_time, 1),
                        }),
                        flush=True,
                    )

            # Khôi phục checkpoint đạt điểm đánh giá cao nhất
            agent.policy_net.load_state_dict(best_state_dict)
            agent.value_net.load_state_dict(best_value_dict)
            agent.deterministic = True
            agent.save(
                args.output,
                metadata={
                    "episodes": args.episodes,
                    "seed": args.seed,
                    "best_val_score": round(float(best_score), 3),
                    "training_config": "Curriculum REINFORCE (Monte-Carlo Policy-Gradient): 3 lanes, 0->20 traffic",
                },
            )
            print(f"Đã lưu mô hình REINFORCE tốt nhất tại: {args.output}", flush=True)

        finally:
            env.close()

    # Đánh giá trước và sau huấn luyện trên tập seed độc lập
    agent.deterministic = True
    untrained = ReinforceAgent(seed=999, device=args.device, deterministic=True)
    eval_seeds = list(range(1_000_000, 1_000_000 + args.eval_episodes))

    report = {
        "algorithm": "reinforce_monte_carlo",
        "model": str(args.output),
        "training_steps": agent.training_steps,
        "training_episodes": agent.training_episodes,
        "training_history": logs,
        "evaluation": [],
    }

    print("\n--- ĐÁNH GIÁ REINFORCE TRÊN CÁC MỨC GIAO THÔNG ---", flush=True)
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
    report_path = Path(__file__).resolve().parent.parent / "results" / "reinforce_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBáo cáo chi tiết đã lưu tại: {report_path}", flush=True)


if __name__ == "__main__":
    main()
