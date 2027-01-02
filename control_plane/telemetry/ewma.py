"""Exponentially weighted moving average for hardware signals (CLAUDE.md Part 3 §1.1)."""

from __future__ import annotations


class Ewma:
    """x_t = alpha * x_raw + (1 - alpha) * x_{t-1}. Without an `initial` value, the first sample initializes it."""

    def __init__(self, alpha: float, initial: float | None = None) -> None:
        self.alpha = alpha
        self.value = initial

    def update(self, x: float) -> float:
        """Add a sample and return the new average."""
        self.value = x if self.value is None else self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value
