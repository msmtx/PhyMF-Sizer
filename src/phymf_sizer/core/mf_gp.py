"""Per-Metric Nested Auto-Regressive Multi-Fidelity Residual Gaussian Process.

Models each circuit metric m independently (avoiding discontinuous scalar FoM cliffs):
    f_L(u) ~ GP(mu_L, k_L(u, u'))
    f_H(u) = rho * f_L(u) + delta(u),   delta ~ GP(mu_delta, k_delta)
(optional layout-feature ablation adds phi_lay(u) via AdditiveResidualGP / ridge / concat).

Model features and hyperparameters:
  - Exact Cholesky ARD Matern-5/2 GP fitted via L-BFGS-B MAP optimization (negative MLL
    plus quadratic log-normal prior 0.02 * sum(theta^2), active for N >= 4; default init
    for N < 4). Exact unpenalized MLL including the -N * log(y_std) Jacobian is stored
    in `self.mll` for scale-consistent cross-space comparison.
  - Strict nested design support (X_H subseteq X_L) with full conditional mean AND
    propagated variance: var_H(u) = rho^2 * var_L(u) + var_delta(u).
  - Centered, scale-invariant ridge-regularized autoregressive scaling factor rho:
    for N_2 >= 4, reg = 0.25 * sum((mu_L(u_i) - mean(mu_L))^2) = 0.25 * N_2 * var(mu_L),
    rho = clip((dot(dm, dy) + reg) / (var_m + reg), 0.5, 1.5); for N_2 < 4, rho = 1.0.
  - Variance-decomposition outputs (std_L_contrib, std_delta_contrib) for cost-aware
    multi-fidelity query scheduling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def _matern52_kernel(X1: np.ndarray, X2: np.ndarray, lengthscales: np.ndarray, variance: float) -> np.ndarray:
    """Anisotropic ARD Matern-5/2 covariance matrix."""
    ls = np.maximum(lengthscales, 1e-4)
    d1 = X1 / ls
    d2 = X2 / ls
    sqdist = np.sum(d1 ** 2, axis=1, keepdims=True) + np.sum(d2 ** 2, axis=1) - 2.0 * (d1 @ d2.T)
    sqdist = np.maximum(sqdist, 0.0)
    r = np.sqrt(sqdist)
    sqrt5_r = math.sqrt(5.0) * r
    return variance * (1.0 + sqrt5_r + (5.0 / 3.0) * sqdist) * np.exp(-sqrt5_r)


class SingleFidelityGP:
    """Exact ARD Matern-5/2 GP with standardized targets, MAP L-BFGS-B fit (N >= 4), and exact MLL score."""

    MAP_PRIOR_WEIGHT: float = 0.02
    MIN_OPT_SAMPLES: int = 4

    def __init__(self, jitter: float = 1e-6) -> None:
        self.jitter = jitter
        self.X: np.ndarray | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.lengthscales: np.ndarray | None = None
        self.variance: float = 1.0
        self.noise: float = 1e-4
        self._cho: tuple[np.ndarray, bool] | None = None
        self._alpha: np.ndarray | None = None
        self.mll: float = -1e9

    def fit(self, X: np.ndarray, y: np.ndarray, max_iter: int = 40) -> float:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64).ravel()
        n, d = X.shape
        self.X = X
        self.y_mean = float(np.mean(y))
        std = float(np.std(y))
        self.y_std = std if std > 1e-9 else 1.0
        yn = (y - self.y_mean) / self.y_std

        def neg_mll(theta: np.ndarray) -> float:
            ls = np.exp(theta[:d])
            var = float(np.exp(theta[d]))
            noise = float(np.exp(theta[d + 1])) + self.jitter
            K = _matern52_kernel(X, X, ls, var)
            K[np.diag_indices(n)] += noise
            try:
                c, low = cho_factor(K, lower=True, check_finite=False)
                alpha = cho_solve((c, low), yn, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e9
            logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
            val = 0.5 * float(yn @ alpha) + 0.5 * logdet + 0.5 * n * math.log(2.0 * math.pi)
            # Quadratic log-normal MAP prior (weight 0.02) to stabilize hyperparameters on small N
            reg = self.MAP_PRIOR_WEIGHT * (float(np.sum(theta[:d] ** 2)) + float(theta[d] ** 2))
            return val + reg

        init = np.concatenate([np.zeros(d), [0.0, math.log(1e-3)]])
        bounds = [(-3.0, 2.5)] * d + [(-3.0, 2.5), (math.log(1e-6), math.log(0.25))]

        if n >= self.MIN_OPT_SAMPLES:
            res = minimize(neg_mll, init, method="L-BFGS-B", bounds=bounds, options={"maxiter": max_iter})
            best_theta = res.x if np.isfinite(res.fun) else init
        else:
            best_theta = init

        self.lengthscales = np.exp(best_theta[:d])
        self.variance = float(np.exp(best_theta[d]))
        self.noise = float(np.exp(best_theta[d + 1])) + self.jitter

        K = _matern52_kernel(X, X, self.lengthscales, self.variance)
        K[np.diag_indices(n)] += self.noise
        try:
            self._cho = cho_factor(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            K[np.diag_indices(n)] += 1e-3
            self._cho = cho_factor(K, lower=True, check_finite=False)
        self._alpha = cho_solve(self._cho, yn, check_finite=False)
        c, _ = self._cho
        logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
        # Restore exact -n * log(y_std) Jacobian so MLL is on the original target scale
        self.mll = -(
            0.5 * float(yn @ self._alpha) + 0.5 * logdet + 0.5 * n * math.log(2.0 * math.pi)
        ) - n * math.log(self.y_std)
        return self.mll

    def predict(self, X_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) in original target units."""
        Xq = np.atleast_2d(np.asarray(X_query, dtype=np.float64))
        assert self.X is not None and self.lengthscales is not None and self._cho is not None and self._alpha is not None
        K_s = _matern52_kernel(Xq, self.X, self.lengthscales, self.variance)
        mu_n = K_s @ self._alpha
        v = cho_solve(self._cho, K_s.T, check_finite=False)
        var_n = np.maximum(self.variance - np.sum(K_s.T * v, axis=0), 1e-9)
        return self.y_mean + self.y_std * mu_n, self.y_std * np.sqrt(var_n)


class AdditiveResidualGP:
    """Optional ablation GP with additive kernel k_u(u, u') + k_phi(phi, phi') (isotropic k_phi, 2 extra params).

    Retained for layout-feature ablation studies (default NestedResidualMFGP uses plain nested AR1
    with use_layout_features=False). Fitted via MAP L-BFGS-B for N >= 4 with shrinkage prior
    0.02 * (log(var_phi) + 1.0)^2; `self.mll` stores the exact unpenalized MLL.
    """

    MAP_PRIOR_WEIGHT: float = 0.02
    VAR_PHI_PRIOR_CENTER: float = -1.0
    MIN_OPT_SAMPLES: int = 4

    def __init__(self, jitter: float = 1e-6) -> None:
        self.jitter = jitter
        self.U: np.ndarray | None = None
        self.Phi: np.ndarray | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.ls_u: np.ndarray | None = None
        self.var_u: float = 1.0
        self.ls_phi: float = 1.0
        self.var_phi: float = 0.05
        self.noise: float = 1e-4
        self._cho: tuple[np.ndarray, bool] | None = None
        self._alpha: np.ndarray | None = None
        self.mll: float = -1e9

    def _kernel(self, U1: np.ndarray, P1: np.ndarray, U2: np.ndarray, P2: np.ndarray,
                ls_u: np.ndarray, var_u: float, ls_phi: float, var_phi: float) -> np.ndarray:
        ku = _matern52_kernel(U1, U2, ls_u, var_u)
        kp = _matern52_kernel(P1, P2, np.full(P1.shape[1], ls_phi, dtype=np.float64), var_phi)
        return ku + kp

    def fit(self, U: np.ndarray, Phi: np.ndarray, y: np.ndarray, max_iter: int = 45) -> float:
        U = np.atleast_2d(np.asarray(U, dtype=np.float64))
        Phi = np.atleast_2d(np.asarray(Phi, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64).ravel()
        n, du = U.shape
        self.U = U
        self.Phi = Phi
        self.y_mean = float(np.mean(y))
        std = float(np.std(y))
        self.y_std = std if std > 1e-9 else 1.0
        yn = (y - self.y_mean) / self.y_std

        def neg_mll(theta: np.ndarray) -> float:
            ls_u = np.exp(theta[:du])
            var_u = float(np.exp(theta[du]))
            ls_phi = float(np.exp(theta[du + 1]))
            var_phi = float(np.exp(theta[du + 2]))
            noise = float(np.exp(theta[du + 3])) + self.jitter
            K = self._kernel(U, Phi, U, Phi, ls_u, var_u, ls_phi, var_phi)
            K[np.diag_indices(n)] += noise
            try:
                c, low = cho_factor(K, lower=True, check_finite=False)
                alpha = cho_solve((c, low), yn, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e9
            logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
            val = 0.5 * float(yn @ alpha) + 0.5 * logdet + 0.5 * n * math.log(2.0 * math.pi)
            # Quadratic MAP prior on u hyperparams + shrinkage prior on log(var_phi) centered at -1.0
            w = self.MAP_PRIOR_WEIGHT
            reg = (
                w * float(np.sum(theta[:du] ** 2))
                + w * float(theta[du] ** 2)
                + w * float(theta[du + 1] ** 2)
                + w * float((theta[du + 2] - self.VAR_PHI_PRIOR_CENTER) ** 2)
            )
            return val + reg

        init = np.concatenate([np.zeros(du), [0.0, 0.0, math.log(0.25), math.log(1e-3)]])
        bounds = [(-3.0, 2.5)] * du + [
            (-3.0, 2.5),                # log var_u
            (-1.5, 3.0),                # log ls_phi
            (math.log(1e-4), 1.5),      # log var_phi (can shrink to ~0 cleanly)
            (math.log(1e-6), math.log(0.25)),
        ]

        if n >= self.MIN_OPT_SAMPLES:
            res = minimize(neg_mll, init, method="L-BFGS-B", bounds=bounds, options={"maxiter": max_iter})
            best_theta = res.x if np.isfinite(res.fun) else init
        else:
            best_theta = init

        self.ls_u = np.exp(best_theta[:du])
        self.var_u = float(np.exp(best_theta[du]))
        self.ls_phi = float(np.exp(best_theta[du + 1]))
        self.var_phi = float(np.exp(best_theta[du + 2]))
        self.noise = float(np.exp(best_theta[du + 3])) + self.jitter

        K = self._kernel(U, Phi, U, Phi, self.ls_u, self.var_u, self.ls_phi, self.var_phi)
        K[np.diag_indices(n)] += self.noise
        try:
            self._cho = cho_factor(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            K[np.diag_indices(n)] += 1e-3
            self._cho = cho_factor(K, lower=True, check_finite=False)
        self._alpha = cho_solve(self._cho, yn, check_finite=False)
        c, _ = self._cho
        logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
        # Restore exact -n * log(y_std) Jacobian so cross-space MLL comparisons are valid
        self.mll = -(
            0.5 * float(yn @ self._alpha) + 0.5 * logdet + 0.5 * n * math.log(2.0 * math.pi)
        ) - n * math.log(self.y_std)
        return self.mll

    def predict(self, U_q: np.ndarray, Phi_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Uq = np.atleast_2d(np.asarray(U_q, dtype=np.float64))
        Pq = np.atleast_2d(np.asarray(Phi_q, dtype=np.float64))
        assert self.U is not None and self.Phi is not None and self.ls_u is not None
        assert self._cho is not None and self._alpha is not None
        K_s = self._kernel(Uq, Pq, self.U, self.Phi, self.ls_u, self.var_u, self.ls_phi, self.var_phi)
        mu_n = K_s @ self._alpha
        v = cho_solve(self._cho, K_s.T, check_finite=False)
        prior_var = self.var_u + self.var_phi
        var_n = np.maximum(prior_var - np.sum(K_s.T * v, axis=0), 1e-9)
        return self.y_mean + self.y_std * mu_n, self.y_std * np.sqrt(var_n)


@dataclass
class NestedResidualMFGP:
    """Auto-regressive Multi-Fidelity Residual GP:
        f_H(u) = rho * f_L(u) + delta(u)

    Default: plain nested AR1 MF-GP (`use_layout_features=False`, `layout_mode="none"`).
    Optional layout feature ablation modes (when `use_layout_features=True`):
      - "additive_kernel": Separable additive kernel k_u(u,u') + k_phi_iso(phi,phi')
        with Bayesian shrinkage on var_phi.
      - "ridge_mean": GCV-regularized Ridge linear mean basis on phi_lay + GP on u.
      - "kernel_concat": Concatenation [u, phi_norm] into ARD delta_gp kernel.
      - "none": Ignore phi_lay(u) completely (default).

    Scaling factor rho estimation:
      - Active when N_2 >= RHO_MIN_SAMPLES (4) and std(mu_L(U_H)) > 1e-6:
        reg = RHO_RIDGE_FRAC * sum((mu_L(U_H) - mean)^2)  (RHO_RIDGE_FRAC = 0.25)
        rho = clip((dot(dm, dy) + reg) / (var_m + reg), RHO_MIN=0.5, RHO_MAX=1.5)
      - Otherwise rho = 1.0.
    """

    RHO_RIDGE_FRAC: float = 0.25
    RHO_MIN: float = 0.5
    RHO_MAX: float = 1.5
    RHO_MIN_SAMPLES: int = 4

    use_layout_features: bool = False
    layout_mode: str = "none"
    lf_gp: SingleFidelityGP | None = None
    delta_gp: SingleFidelityGP | AdditiveResidualGP | None = None
    rho: float = 1.0
    has_hf: bool = False
    _phi_mean: np.ndarray | None = None
    _phi_std: np.ndarray | None = None
    _ridge_w: np.ndarray | None = None
    _ridge_b: float = 0.0
    _ridge_cov_inv: np.ndarray | None = None
    _ridge_sigma2: float = 0.0

    def _effective_layout_mode(self, phi: np.ndarray | None) -> str:
        if not self.use_layout_features or self.layout_mode == "none" or phi is None or phi.shape[1] == 0:
            return "none"
        return self.layout_mode

    def _normalize_phi(self, phi: np.ndarray) -> np.ndarray:
        assert self._phi_mean is not None and self._phi_std is not None
        return (phi - self._phi_mean) / self._phi_std

    def _fit_ridge_layout_basis(self, phi_n: np.ndarray, residuals: np.ndarray) -> np.ndarray:
        """Fit LOO-GCV regularized Ridge mean on standardized phi_lay; return fitted mean."""
        n, p = phi_n.shape
        r_mean = float(np.mean(residuals))
        rc = residuals - r_mean
        if n < 3 or float(np.std(rc)) < 1e-12:
            self._ridge_w = np.zeros(p, dtype=np.float64)
            self._ridge_b = 0.0
            self._ridge_cov_inv = None
            self._ridge_sigma2 = 0.0
            return np.zeros(n, dtype=np.float64)

        # Select ridge penalty by exact analytical Leave-One-Out CV across strong-to-mild grid
        # Stronger regularization on tiny N prevents inflating noise on uncorrelated metrics
        best_lam = 10.0
        best_loo = float("inf")
        best_w = np.zeros(p, dtype=np.float64)
        best_cov_inv = np.eye(p, dtype=np.float64) / 10.0
        XtX = phi_n.T @ phi_n
        Xty = phi_n.T @ rc
        eye_p = np.eye(p, dtype=np.float64)

        # Include a null (infinite-lambda -> zero weights) baseline in LOO comparison
        null_loo = float(np.mean((rc * n / max(n - 1, 1)) ** 2))
        best_loo = null_loo
        best_lam = 1e9

        for lam in (1.0, 3.0, 10.0, 30.0, 100.0):
            A = XtX + lam * eye_p
            try:
                A_inv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                continue
            w = A_inv @ Xty
            pred = phi_n @ w
            # Hat matrix diagonal h_ii = phi_i^T A^-1 phi_i
            h_diag = np.sum((phi_n @ A_inv) * phi_n, axis=1)
            denom = np.maximum(1.0 - h_diag, 1e-3)
            loo_err = float(np.mean(((rc - pred) / denom) ** 2))
            if loo_err < best_loo * 0.98:  # require >=2% LOO improvement over simpler model
                best_loo = loo_err
                best_lam = lam
                best_w = w
                best_cov_inv = A_inv

        if best_lam >= 1e8:
            self._ridge_w = np.zeros(p, dtype=np.float64)
            self._ridge_b = 0.0
            self._ridge_cov_inv = None
            self._ridge_sigma2 = 0.0
            return np.zeros(n, dtype=np.float64)

        self._ridge_w = best_w
        self._ridge_b = 0.0  # delta_gp carries the constant mean r_mean cleanly
        self._ridge_cov_inv = best_cov_inv
        fit_vals = phi_n @ best_w
        self._ridge_sigma2 = float(np.mean((rc - fit_vals) ** 2))
        return fit_vals

    def _augment(self, U: np.ndarray, phi: np.ndarray | None) -> np.ndarray:
        if self._effective_layout_mode(phi) == "kernel_concat":
            assert phi is not None
            return np.hstack([U, self._normalize_phi(phi)])
        return U

    def fit(
        self,
        U_lf: np.ndarray,
        y_lf: np.ndarray,
        U_hf: np.ndarray | None = None,
        y_hf: np.ndarray | None = None,
        phi_hf: np.ndarray | None = None,
    ) -> float:
        """Fit LF GP on all LF observations, then fit rho + layout basis + residual GP delta on HF observations."""
        self.lf_gp = SingleFidelityGP()
        mll_lf = self.lf_gp.fit(U_lf, y_lf)
        self._ridge_w = None
        self._ridge_b = 0.0
        self._ridge_cov_inv = None
        self._ridge_sigma2 = 0.0

        if U_hf is None or y_hf is None or len(y_hf) < 2:
            self.has_hf = False
            self.rho = 1.0
            self.delta_gp = None
            return mll_lf

        U_hf = np.atleast_2d(np.asarray(U_hf, dtype=np.float64))
        y_hf = np.asarray(y_hf, dtype=np.float64).ravel()

        mode = self._effective_layout_mode(phi_hf)
        if mode != "none" and phi_hf is not None:
            phi_hf = np.atleast_2d(np.asarray(phi_hf, dtype=np.float64))
            self._phi_mean = np.mean(phi_hf, axis=0)
            std = np.std(phi_hf, axis=0)
            self._phi_std = np.where(std > 1e-9, std, 1.0)
        else:
            self._phi_mean = np.zeros(0)
            self._phi_std = np.ones(0)

        # Predict LF at HF points (at nested X_h subseteq X_l, mu_lf matches observed LF cleanly)
        mu_lf_at_hf, _ = self.lf_gp.predict(U_hf)

        # Centered, scale-invariant ridge-regularized scaling factor rho shrunk toward 1.0
        # (intercept shift is carried cleanly by delta_gp.y_mean)
        if len(y_hf) >= self.RHO_MIN_SAMPLES and float(np.std(mu_lf_at_hf)) > 1e-6:
            dm = mu_lf_at_hf - float(np.mean(mu_lf_at_hf))
            dy = y_hf - float(np.mean(y_hf))
            var_m = float(np.dot(dm, dm))
            reg = self.RHO_RIDGE_FRAC * var_m
            self.rho = float(
                np.clip((float(np.dot(dm, dy)) + reg) / max(var_m + reg, 1e-12), self.RHO_MIN, self.RHO_MAX)
            )
        else:
            self.rho = 1.0

        residuals = y_hf - self.rho * mu_lf_at_hf

        if mode == "additive_kernel" and phi_hf is not None:
            phi_n = self._normalize_phi(phi_hf)
            add_gp = AdditiveResidualGP()
            mll_delta = add_gp.fit(U_hf, phi_n, residuals)
            self.delta_gp = add_gp
        elif mode == "ridge_mean" and phi_hf is not None:
            phi_n = self._normalize_phi(phi_hf)
            lay_mean = self._fit_ridge_layout_basis(phi_n, residuals)
            net_residuals = residuals - lay_mean
            self.delta_gp = SingleFidelityGP()
            mll_delta = self.delta_gp.fit(U_hf, net_residuals)
        else:
            self.delta_gp = SingleFidelityGP()
            X_aug = self._augment(U_hf, phi_hf)
            mll_delta = self.delta_gp.fit(X_aug, residuals)

        self.has_hf = True
        return mll_lf + mll_delta

    def predict_lf(self, U_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.lf_gp is not None
        return self.lf_gp.predict(U_query)

    def predict_hf(
        self,
        U_query: np.ndarray,
        phi_query: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (mu_H, std_H, std_L_contrib, std_delta_contrib) for cost-aware fidelity selection."""
        assert self.lf_gp is not None
        mu_l, std_l = self.lf_gp.predict(U_query)
        if not self.has_hf or self.delta_gp is None:
            zeros = np.zeros_like(std_l)
            return mu_l, std_l, std_l, zeros

        mode = self._effective_layout_mode(phi_query)
        if mode == "additive_kernel" and phi_query is not None and isinstance(self.delta_gp, AdditiveResidualGP):
            phi_n = self._normalize_phi(np.atleast_2d(np.asarray(phi_query, dtype=np.float64)))
            mu_d, std_d = self.delta_gp.predict(U_query, phi_n)
            mu_h = self.rho * mu_l + mu_d
        elif mode == "ridge_mean" and phi_query is not None and self._ridge_w is not None:
            phi_n = self._normalize_phi(np.atleast_2d(np.asarray(phi_query, dtype=np.float64)))
            mu_lay = phi_n @ self._ridge_w + self._ridge_b
            mu_d, std_d = self.delta_gp.predict(U_query)
            if self._ridge_cov_inv is not None and self._ridge_sigma2 > 0.0:
                ridge_var = self._ridge_sigma2 * np.maximum(
                    np.sum((phi_n @ self._ridge_cov_inv) * phi_n, axis=1), 0.0
                )
                std_d = np.sqrt(std_d ** 2 + ridge_var)
            mu_h = self.rho * mu_l + mu_lay + mu_d
        else:
            X_aug = self._augment(U_query, phi_query)
            mu_d, std_d = self.delta_gp.predict(X_aug)
            mu_h = self.rho * mu_l + mu_d

        lf_contrib = np.abs(self.rho) * std_l
        var_h = lf_contrib ** 2 + std_d ** 2
        return mu_h, np.sqrt(np.maximum(var_h, 1e-12)), lf_contrib, std_d
