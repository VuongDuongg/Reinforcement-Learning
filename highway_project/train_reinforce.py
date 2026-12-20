"""Shim tương thích ngược: chuyển tiếp đến highway_project.training.train_reinforce."""
from .training.train_reinforce import main, evaluate

if __name__ == "__main__":
    main()
