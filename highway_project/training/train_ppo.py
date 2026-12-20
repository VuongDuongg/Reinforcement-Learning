"""Huấn luyện Proximal Policy Optimization (PPO-Clip) với PyTorch.

Thành viên phụ trách: Nguyễn Hồng Thái (MSV: 2351170619)
Nhóm: N1_65KTPM - Đại học Thủy Lợi
Chuyển tiếp về highway_project.algorithms.ppo_agent để gộp chung mã nguồn PPO vào một file duy nhất.
"""

from ..algorithms.ppo_agent import DEFAULT_MODEL as DEFAULT_PPO_MODEL, PPOAgent, evaluate, main

__all__ = ["DEFAULT_PPO_MODEL", "PPOAgent", "evaluate", "main"]

if __name__ == "__main__":
    main()
