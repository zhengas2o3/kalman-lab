"""Error metrics for comparing estimates against ground truth."""

from __future__ import annotations

import math
from typing import Sequence


def _check_pair(a: Sequence[float], b: Sequence[float]) -> None:
    if len(a) != len(b):
        raise ValueError("sequences must have equal length")
    if not a:
        raise ValueError("sequences must be non-empty")


def rmse(estimates: Sequence[float], truth: Sequence[float]) -> float:
    """Root-mean-square error between *estimates* and *truth*."""
    _check_pair(estimates, truth)
    return math.sqrt(
        sum((float(e) - float(t)) ** 2 for e, t in zip(estimates, truth))
        / len(estimates)
    )


def mae(estimates: Sequence[float], truth: Sequence[float]) -> float:
    """Mean absolute error between *estimates* and *truth*."""
    _check_pair(estimates, truth)
    return sum(abs(float(e) - float(t)) for e, t in zip(estimates, truth)) / len(
        estimates
    )


def max_abs_error(estimates: Sequence[float], truth: Sequence[float]) -> float:
    """Largest absolute error between *estimates* and *truth*."""
    _check_pair(estimates, truth)
    return max(abs(float(e) - float(t)) for e, t in zip(estimates, truth))
