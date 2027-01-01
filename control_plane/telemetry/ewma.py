"""Exponentially weighted moving average for hardware signals (CLAUDE.md Part 3 §1.1)."""

from __future__ import annotations


class Ewma:
    """x_t = alpha * x_raw + (1 - alpha) * x_{t-1}. The first sample initializes the average."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.value: float | None = None

    def update(self, x: float) -> float:
        raise NotImplementedError
