"""Adaptive PVT Worst-Case Corner Ranking, Sequential Wilson MC Gate, and Analytical cEI.

Implements:
  1. Stage-0 bias_ok short-circuit + Worst Single-Constraint Margin corner ranking
     with EWMA smoothing (alpha_ema = 0.35; avoids sum-dilution across non-bottleneck metrics).
  2. Sequential Wilson-bound MC early rejection (batch N_0 = 10 -> 20 -> 50 -> ...):
     rejects immediately when 95% Wilson UCB < Y_target (optional Bonferroni multi-look).
  3. Exact closed-form analytical Constrained Expected Improvement (cEI) under
     independent per-metric Gaussian GP posteriors:
         cEI(x) = EI_Gauss(mu_obj(x), sigma_obj(x); f*) * prod_j Phi(mu_m,j(x) / sigma_m,j(x))
     with exact feasibility-probability fallback prod_j Phi(mu_m,j(x) / sigma_m,j(x))
     when no feasible incumbent f* exists yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.special import log_ndtr, ndtr
from phymf_sizer.core.stats_utils import wilson_interval


@dataclass
class SpecConstraint:
    """Single specification constraint: metric >= target (ge) or metric <= target (le)."""

    name: str
    target: float
    direction: str  # "ge" or "le"
    scale: float    # normalization scale for dimensionless margin

    def margin(self, val: float) -> float:
        """Signed dimensionless margin: >= 0 means satisfied, < 0 means violated."""
        if not np.isfinite(val):
            return -10.0
        if self.direction == "ge":
            return (val - self.target) / max(self.scale, 1e-12)
        return (self.target - val) / max(self.scale, 1e-12)


@dataclass
class AdaptivePVTCornerRanker:
    """Tracks empirical worst-case failure rates and margins per PVT corner (EWMA alpha_ema = 0.35)."""

    corners: list[tuple[str, float, float]]  # list of (corner_name, temp_c, vdd_v)
    alpha_ema: float = 0.35
    corner_scores: dict[tuple[str, float, float], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for c in self.corners:
            # Initialize ss/high-T or nominal first with neutral score 0.0
            self.corner_scores.setdefault(c, 0.0)

    def ordered_corners(self) -> list[tuple[str, float, float]]:
        """Return corners ordered from historically worst (most negative margin) to best."""
        return sorted(self.corners, key=lambda c: self.corner_scores.get(c, 0.0))

    def update(self, corner: tuple[str, float, float], worst_margin: float) -> None:
        prev = self.corner_scores.get(corner, 0.0)
        self.corner_scores[corner] = (1.0 - self.alpha_ema) * prev + self.alpha_ema * worst_margin

    def evaluate_with_pruning(
        self,
        eval_fn: Callable[[str, float, float], dict[str, Any]],
        constraints: list[SpecConstraint],
        prune_enabled: bool = True,
    ) -> dict[str, Any]:
        """Evaluate candidate across PVT corners in worst-first order with Stage-0 bias_ok short-circuit."""
        order = self.ordered_corners() if prune_enabled else list(self.corners)
        per_corner: dict[str, dict[str, Any]] = {}
        worst_margin_global = float("inf")
        worst_corner_key = ""
        worst_metric_vals: dict[str, float] = {}
        n_sims = 0
        pruned = False

        for c_tuple in order:
            c_name, temp_c, vdd_v = c_tuple
            c_label = f"{c_name}_{int(temp_c)}c_{vdd_v:.2f}v"
            res = eval_fn(c_name, temp_c, vdd_v)
            n_sims += 1
            per_corner[c_label] = res

            if not res.get("ok", False) or not res.get("bias_ok", False):
                m_worst = -5.0
                for spec in constraints:
                    bad_v = (spec.target - 3.0 * spec.scale) if spec.direction == "ge" else (spec.target + 3.0 * spec.scale)
                    if spec.name not in worst_metric_vals:
                        worst_metric_vals[spec.name] = bad_v
                    else:
                        worst_metric_vals[spec.name] = (
                            min(worst_metric_vals[spec.name], bad_v) if spec.direction == "ge"
                            else max(worst_metric_vals[spec.name], bad_v)
                        )
            else:
                margins = []
                for spec in constraints:
                    val = float(res.get(spec.name, float("nan")))
                    margins.append(spec.margin(val))
                    if np.isfinite(val):
                        if spec.name not in worst_metric_vals:
                            worst_metric_vals[spec.name] = val
                        else:
                            worst_metric_vals[spec.name] = (
                                min(worst_metric_vals[spec.name], val) if spec.direction == "ge"
                                else max(worst_metric_vals[spec.name], val)
                            )
                m_worst = float(min(margins)) if margins else 0.0

            self.update(c_tuple, m_worst)
            if m_worst < worst_margin_global:
                worst_margin_global = m_worst
                worst_corner_key = c_label

            # Short-circuit immediately on Stage-0 bias_ok failure or hard constraint failure
            if prune_enabled and m_worst < 0.0:
                pruned = n_sims < len(order)
                break

        return {
            "passed_all": worst_margin_global >= 0.0 and n_sims == len(order),
            "worst_margin": worst_margin_global,
            "worst_corner": worst_corner_key,
            "worst_metric_vals": worst_metric_vals,
            "n_corners_run": n_sims,
            "total_corners": len(order),
            "pruned": pruned,
            "per_corner": per_corner,
        }


def sequential_wilson_mc_gate(
    sample_pass_flags: list[bool],
    y_target: float = 0.90,
    z: float | None = None,
    min_batch: int = 10,
    n_looks: int = 1,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Sequential Wilson-bound early rejection / acceptance decision on MC pass flags.

    Supports both fixed per-look nominal confidence (n_looks=1, z=1.96) and Bonferroni
    family-wise adjusted sequential looks (n_looks > 1, alpha_per_look = alpha / n_looks).
    """
    from scipy.stats import norm

    if z is None:
        alpha_eff = alpha / max(int(n_looks), 1)
        z_used = float(norm.ppf(1.0 - alpha_eff / 2.0))
    else:
        z_used = float(z)
        alpha_eff = alpha

    n = len(sample_pass_flags)
    k = int(sum(1 for f in sample_pass_flags if f))
    lo, hi = wilson_interval(k, n, z=z_used)
    if n < min_batch:
        decision = "continue"
    elif hi < y_target:
        decision = "reject_early"
    elif lo >= y_target:
        decision = "accept_certified"
    else:
        decision = "continue"
    return {
        "k": k,
        "n": n,
        "yield_est": k / n if n > 0 else 0.0,
        "wilson_lo": lo,
        "wilson_hi": hi,
        "z_used": round(z_used, 4),
        "n_looks": int(n_looks),
        "alpha_per_look": round(alpha_eff, 6),
        "decision": decision,
    }


_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def compute_joint_feas_prob(
    constr_mu_margins: list[np.ndarray],
    constr_std_margins: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact joint feasibility probability prod_j Phi(mu_margin_j / sigma_margin_j) and its log.

    Args:
        constr_mu_margins: list of (M,) arrays of posterior mean signed constraint margins (>= 0 feasible).
        constr_std_margins: list of (M,) arrays of posterior std of signed constraint margins.
    Returns:
        (p_feas, log_p_feas), each shape (M,).
    """
    if not constr_mu_margins:
        return np.ones(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    n = len(constr_mu_margins[0])
    log_p = np.zeros(n, dtype=np.float64)
    for mu_m, std_m in zip(constr_mu_margins, constr_std_margins):
        mu_arr = np.asarray(mu_m, dtype=np.float64)
        std_arr = np.asarray(std_m, dtype=np.float64)
        std_safe = np.maximum(std_arr, 1e-12)
        z = mu_arr / std_safe
        # Exact step limit when sigma -> 0
        lp = np.where(
            std_arr > 1e-12,
            log_ndtr(z),
            np.where(mu_arr >= 0.0, 0.0, -1e6),
        )
        log_p = log_p + lp
    p_feas = np.exp(np.maximum(log_p, -745.0))
    return p_feas, log_p


def compute_analytical_cei(
    mu_obj: np.ndarray,
    std_obj: np.ndarray,
    constr_mu_margins: list[np.ndarray],
    constr_std_margins: list[np.ndarray],
    best_feasible_obj: float,
    minimize_obj: bool = True,
) -> np.ndarray:
    """Exact closed-form analytical Constrained Expected Improvement (cEI) under independent Gaussian GPs.

        cEI(x) = EI_Gauss(mu_obj(x), sigma_obj(x); f*) * prod_j Phi(mu_margin_j(x) / sigma_margin_j(x))

    When no feasible incumbent exists (`not np.isfinite(best_feasible_obj)`), falls back cleanly
    to exact joint feasibility probability `prod_j Phi(mu_margin_j(x) / sigma_margin_j(x))`.

    Args:
        mu_obj: shape (M,) posterior mean of objective metric.
        std_obj: shape (M,) posterior std of objective metric.
        constr_mu_margins: list of (M,) posterior mean signed constraint margins (>= 0 feasible).
        constr_std_margins: list of (M,) posterior std of signed constraint margins.
        best_feasible_obj: incumbent best feasible objective (inf / -inf if none exists yet).
        minimize_obj: True to minimize objective, False to maximize.
    Returns:
        (M,) array of exact analytical cEI values.
    """
    mu_o = np.asarray(mu_obj, dtype=np.float64)
    std_o = np.asarray(std_obj, dtype=np.float64)
    n = len(mu_o)
    if constr_mu_margins:
        p_feas, _ = compute_joint_feas_prob(constr_mu_margins, constr_std_margins)
    else:
        p_feas = np.ones(n, dtype=np.float64)

    if not np.isfinite(best_feasible_obj):
        return p_feas

    imp = (best_feasible_obj - mu_o) if minimize_obj else (mu_o - best_feasible_obj)
    std_safe = np.maximum(std_o, 1e-12)
    z = imp / std_safe
    pdf_z = _INV_SQRT_2PI * np.exp(-0.5 * np.minimum(z * z, 700.0))
    ei_gauss = imp * ndtr(z) + std_safe * pdf_z
    ei = np.where(std_o > 1e-12, np.maximum(ei_gauss, 0.0), np.maximum(imp, 0.0))
    return ei * p_feas
