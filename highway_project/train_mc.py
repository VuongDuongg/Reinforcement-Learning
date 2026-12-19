"""Shim: python -m highway_project.train_mc → highway_project.training.train_mc."""
from .training.train_mc import evaluate, main

if __name__ == "__main__":
    main()
