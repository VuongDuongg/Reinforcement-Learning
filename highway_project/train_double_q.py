"""Shim: python -m highway_project.train_double_q → highway_project.training.train_double_q."""
from .training.train_double_q import evaluate, main

if __name__ == "__main__":
    main()
