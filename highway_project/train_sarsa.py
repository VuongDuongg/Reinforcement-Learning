"""Shim tương thích ngược: chuyển tiếp đến highway_project.training.train_sarsa."""
from .training.train_sarsa import main, evaluate

if __name__ == "__main__":
    main()
