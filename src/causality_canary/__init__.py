"""Causal Canary: automated lookahead and future-data leakage detector."""

from .canary import (
    CanaryReport,
    LeakFinding,
    check_future_perturbation,
    check_prefix_invariance,
    run_canary,
)

__all__ = [
    "CanaryReport",
    "LeakFinding",
    "check_prefix_invariance",
    "check_future_perturbation",
    "run_canary",
]
__version__ = "0.1.0"
