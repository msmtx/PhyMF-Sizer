"""Pure statistical helper utilities for PhyMF-Sizer core modules.

Contains dependency-free statistical routines shared between the non-proprietary
core optimizer (`pvt_mc_pruner`) and commercial post-layout adapters so the
core package can be imported in isolation without any EDA/PDK dependencies.
"""

from __future__ import annotations

import math


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute the Wilson score confidence interval (default 95%) for binomial yield k/n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
