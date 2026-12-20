"""Huấn luyện On-policy first-visit MC control — phần của Sơn.

Chạy (từ thư mục gốc repo, trong .venv-highway):
    python -m highway_project.train_mc                     # train + đánh giá
    python -m highway_project.train_mc --episodes 2000     # MC cần nhiều episode hơn TD
    python -m highway_project.train_mc --evaluate-only

Vòng lặp bám theo mã giả Sutton & Barto (2018) trang 101, đánh số [MC x] giống
algorithms/mc_agent.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..algorithms.mc_agent import DEFAULT_MODEL, OnPolicyMCAgent
from ..environment.environment import make_env

REPORT_PATH = Path(__file__).resolve().parent.parent / "results" / "mc_report.json"
EVAL_SEEDS_START = 1_000_000  # cùng bộ seed đánh giá với các thuật toán khác trong nhóm


def training_config(rng: np.random.Generator, progress: float) -> dict:
    """Kịch bản train khó dần: đường vắng → thêm xe → nhiều làn, nhiều vật cản.

    Đường ngắn (300-500 m) vì MC chỉ cập nhật ở CUỐI episode: episode ngắn thì học nhanh hơn
    và phương sai của G nhỏ hơn.
    """
    if progress < 0.3:
        lanes, traffic, n_obs = int(rng.integers(2, 4)), 0, 1
    elif progress < 0.6:
        lanes, traffic, n_obs = int(rng.integers(2, 5)), int(rng.choice([0, 5, 10])), 2
    else:
        lanes, traffic, n_obs = int(rng.integers(2, 6)), int(rng.choice([0, 6, 12, 20])), 2
    route = 300.0 if n_obs == 1 else 500.0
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
        "duration": route / 15.0,   # bò chậm sẽ bị hết giờ (−10)
    }


def generate_episode(env, agent: OnPolicyMCAgent, seed: int):
    """[MC 4] Generate an episode following π: S0, A0, R1, ..., S_{T−1}, A_{T−1}, R_T.

    Lấy thông tin môi trường:
      env.reset(seed)  → (obs, info);  S0 = agent.discretize(info)
      env.step(A_t)    → (obs, R_{t+1}, terminated, truncated, info);  S_{t+1} = discretize(info)
        R_{t+1}    : phần thưởng của LaneObstacleEnv._rewards() (tốc độ, nguy hiểm, đổi làn,
                     va chạm −20, ra khỏi đường −10, về đích +10, hết giờ −10)
        terminated : va chạm / ra khỏi đường / về đích → episode kết thúc tại T
        truncated  : hết thời gian `duration` → cũng dừng episode. MC cần episode hữu hạn, nên
                     coi như kết thúc tại T; phạt hết giờ −10 đã nằm sẵn trong R_T.
    """
    obs, info = env.reset(seed=seed)
    agent.reset(seed=seed)
    states, actions, rewards = [], [], []
    while True:
        s = agent.discretize(info)
        a = agent.choose_action(s, agent.available(info))   # A_t ~ π(·|S_t)
        obs, r, terminated, truncated, info = env.step(a)
        states.append(s)
        actions.append(a)
        rewards.append(float(r))                            # R_{t+1}
        if terminated or truncated:
            return states, actions, rewards, info


def evaluate(agent: OnPolicyMCAgent, *, traffic: int, seeds: list[int]) -> dict:
    """Chạy chính sách tham lam theo π (luôn chọn A*), không học."""
    env = make_env(config={"vehicles_count": traffic})
    old, agent.greedy = agent.greedy, True
    rows = []
    try:
        for seed in seeds:
            states, actions, rewards, info = generate_episode(env, agent, seed)
            rows.append({
                "seed": seed, "success": bool(info["is_success"]), "crashed": bool(info["crashed"]),
                "reward": float(sum(rewards)), "steps": len(actions),
                "lane_change_requests": int(sum(a in (0, 2) for a in actions)),
                "distance_m": float(info["distance_m"]), "end_reason": str(info["end_reason"]),
            })
    finally:
        env.close()
        agent.greedy = old
    return {
        "traffic": traffic, "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "collision_rate": float(np.mean([r["crashed"] for r in rows])),
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "details": rows,
    }


def train(agent: OnPolicyMCAgent, episodes: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    env = make_env(seed=seed)
    logs, start = [], time.perf_counter()
    try:
        # [MC 3] Repeat forever (for each episode): ở đây lặp `episodes` lần.
        for ep in range(episodes):
            env.unwrapped.configure(training_config(rng, ep / max(1, episodes - 1)))
            # [MC 4] sinh trọn một episode theo π hiện tại
            states, actions, rewards, info = generate_episode(env, agent, int(rng.integers(0, 1_000_000)))
            # [MC 5]–[MC 12] cập nhật Returns, Q và π từ episode vừa sinh
            updated = agent.update_from_episode(states, actions, rewards)
            logs.append({"episode": ep + 1, "return": round(sum(rewards), 3), "steps": len(actions),
                         "first_visits": updated, "success": bool(info["is_success"]),
                         "end_reason": info["end_reason"]})
            if (ep + 1) % 50 == 0 or ep == episodes - 1:
                recent = logs[-50:]
                print(json.dumps({
                    "episode": ep + 1,
                    "recent_success": round(float(np.mean([l["success"] for l in recent])), 2),
                    "recent_return": round(float(np.mean([l["return"] for l in recent])), 2),
                    "visited_pairs": int((agent.returns_count > 0).sum()),
                    "elapsed_s": round(time.perf_counter() - start, 1),
                }), flush=True)
    finally:
        env.close()
    return logs


def main():
    p = argparse.ArgumentParser(description="Huấn luyện On-policy first-visit MC control (Sơn).")
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epsilon", type=float, default=0.1, help="ε của chính sách ε-soft")
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--evaluate-only", action="store_true")
    args = p.parse_args()
    if args.episodes < 1 or args.eval_episodes < 1:
        p.error("Số episode phải lớn hơn 0")

    start = time.perf_counter()
    logs: list[dict] = []
    if args.evaluate_only:
        agent = OnPolicyMCAgent.load(args.output)
    else:
        agent = OnPolicyMCAgent(seed=args.seed, epsilon=args.epsilon, gamma=args.gamma)
        print(f"Train On-policy MC: {args.episodes} episodes, ε={args.epsilon}, γ={args.gamma}", flush=True)
        logs = train(agent, args.episodes, args.seed)
        agent.save(args.output, metadata={"episodes": args.episodes, "seed": args.seed})
        print(f"Đã lưu model: {args.output}", flush=True)

    seeds = list(range(EVAL_SEEDS_START, EVAL_SEEDS_START + args.eval_episodes))
    report = {"algorithm": "on_policy_first_visit_mc_control", "author": "Son",
              "source": "Sutton & Barto (2018), p.101", "model": str(args.output),
              "epsilon": agent.epsilon, "gamma": agent.gamma, "training_history": logs, "evaluation": []}
    print("\n--- ĐÁNH GIÁ (môi trường mặc định: 3 làn, 1000 m) ---", flush=True)
    for traffic in (0, 6, 12):
        before = evaluate(OnPolicyMCAgent(seed=999), traffic=traffic, seeds=seeds)
        after = evaluate(agent, traffic=traffic, seeds=seeds)
        report["evaluation"].append({"traffic": traffic, "before": before, "after": after})
        print(json.dumps({"traffic": traffic, "before_success": before["success_rate"],
                          "after_success": after["success_rate"],
                          "after_collision": after["collision_rate"]}), flush=True)
    report["elapsed_s"] = time.perf_counter() - start
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBáo cáo: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
