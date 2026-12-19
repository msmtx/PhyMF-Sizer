"""PhyMF-Sizer Core Optimizer: Two-Phase Dual-Space Trust-Region Nested Multi-Fidelity Residual BO.

Supported policies and ablations:
  - mode="phymf_v2"           : Two-Phase L0 EDS -> PDS (EDS while n_l2_feasible < 2, deterministic
                                transition to PDS once n_l2_feasible >= 2) + plain nested AR1 MF-GP
                                (use_layout_features=False default) + exact analytical cEI +
                                calibrated amortized-cost online nested L2 promotion
  - mode="phymf" / "phymf_mll": MLL-adaptive EDS/PDS dual-space selection (ablation)
  - mode="pds_only"           : Fixed PDS space (same shared history & online promotion)
  - mode="eds_only"           : Fixed EDS space (same shared history & online promotion)
  - mode="zero_transfer"      : Isolated cross-space alternating portfolio (ablation)
  - mode="single_fidelity"    : SCBO (Single-Fidelity L2 GP + TR + exact analytical cEI, HF only)
  - mode="no_layout_feat"     : Explicit plain nested AR1 MF-GP with MLL dual-space selection
  - mode="blind_eta_m3"       : M3-style nested MF-BO with blind 1/eta Bernoulli fidelity coin-flip
  - mode="fixed_sync_m4_fixed": Fixed periodic nested L2 promotion strictly every k BO L1 steps
                                (bo_l1_count > 0 and bo_l1_count % k == 0; 0 duplicate L1 evals)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from phymf_sizer.core.mf_gp import NestedResidualMFGP
from phymf_sizer.core.pvt_mc_pruner import (
    SpecConstraint,
    compute_analytical_cei,
    compute_joint_feas_prob,
)


@dataclass
class Observation:
    x_pds: np.ndarray
    z_eds: np.ndarray
    u_pds: np.ndarray
    u_eds: np.ndarray
    phi_lay: np.ndarray
    fidelity: str  # "L1" or "L2"
    metrics: dict[str, float]
    feasible: bool
    objective: float
    worst_margin: float
    wall_s: float
    source_space: str = "INIT"


class PhyMFOptimizer:
    """Two-Phase / Adaptive Dual-Space Trust-Region Nested Multi-Fidelity Residual BO."""

    def __init__(
        self,
        mapper: Any,
        constraints: list[SpecConstraint],
        objective_metric: str = "power_uw",
        minimize_objective: bool = True,
        mode: str = "phymf_v2",
        cost_l1_s: float = 9.5,
        cost_l2_s: float = 112.0,
        use_layout_features: bool = False,
        layout_mode: str = "none",
        eta_m3: int = 4,
        sync_k_m4: int = 4,
        phase2_min_l2_feasible: int = 2,
        min_l1_between_l2: int = 2,
        promo_target_stride: float = 4.0,
        promo_p_max: float = 1.5,
        seed: int = 42,
    ) -> None:
        self.mapper = mapper
        self.constraints = constraints
        self.objective_metric = objective_metric
        self.minimize_objective = minimize_objective
        self.mode = mode
        self.cost_l1_s = float(cost_l1_s)
        self.cost_l2_s = float(cost_l2_s)
        if mode == "no_layout_feat" or not use_layout_features:
            self.use_layout_features = False
            self.layout_mode = "none"
        else:
            self.use_layout_features = True
            self.layout_mode = layout_mode if layout_mode != "none" else "additive_kernel"
        self.eta_m3 = int(eta_m3)
        self.sync_k_m4 = int(sync_k_m4)
        self.phase2_min_l2_feasible = int(phase2_min_l2_feasible)
        self.min_l1_between_l2 = int(min_l1_between_l2)
        self.promo_target_stride = float(promo_target_stride)
        self.promo_p_max = float(promo_p_max)
        self.rng = np.random.default_rng(seed)

        self.metric_names = [objective_metric] + [c.name for c in constraints if c.name != objective_metric]
        self._constr_by_name = {c.name: c for c in constraints}
        self._last_chosen_space: str = "INIT"
        self.obs_l1: list[Observation] = []
        self.obs_l2: list[Observation] = []

        # Trust-Region state (TuRBO / SCBO style)
        self.tr_length: float = 0.8
        self.tr_min: float = 0.05
        self.tr_max: float = 1.0
        self.succ_count: int = 0
        self.fail_count: int = 0
        self.best_hf_obj: float = float("inf") if minimize_objective else -float("inf")
        self.best_hf_obs: Observation | None = None
        self.best_lf_obs: Observation | None = None
        self.space_history: list[str] = []

        # Phase I (EDS) vs Phase II (PDS) step counters & online promotion pacing state
        self.phase1_eds_steps: int = 0
        self.phase2_pds_steps: int = 0
        self._bo_l1_count: int = 0
        self._l1_since_last_l2: int = 0
        self._last_sync_bo_l1_count: int = 0

    def _is_feasible(self, metrics: dict[str, Any]) -> tuple[bool, float]:
        if not metrics.get("ok", False) or not metrics.get("bias_ok", False):
            return False, -5.0
        margins = [c.margin(float(metrics.get(c.name, float("nan")))) for c in self.constraints]
        wm = float(min(margins)) if margins else 0.0
        return wm >= 0.0, wm

    def register(
        self,
        x_pds: np.ndarray,
        fidelity: str,
        metrics: dict[str, Any],
        wall_s: float,
        source_space: str | None = None,
    ) -> Observation:
        """Record an L1 or L2 evaluation into both PDS & EDS representations simultaneously."""
        x_snap = self.mapper.snap_pds(x_pds)
        z_eds = self.mapper.pds_to_eds(x_snap)
        u_pds = self.mapper.normalize_pds(x_snap)
        u_eds = self.mapper.normalize_eds(z_eds)
        phi = self.mapper.layout_features(x_snap)
        feas, wm = self._is_feasible(metrics)
        obj_val = float(metrics.get(self.objective_metric, float("nan")))
        if not np.isfinite(obj_val):
            obj_val = 1e6 if self.minimize_objective else -1e6

        # Estimate a sane finite objective penalty from existing valid observations (avoid 1e4 GP distortion)
        valid_objs = [
            o.objective for o in (self.obs_l1 + self.obs_l2)
            if np.isfinite(o.objective) and abs(o.objective) < 1e5
        ]
        if valid_objs:
            ref_hi = float(np.max(valid_objs)) + 2.0 * max(float(np.std(valid_objs)), 1.0)
            ref_lo = float(np.min(valid_objs)) - 2.0 * max(float(np.std(valid_objs)), 1.0)
            obj_penalty = ref_hi if self.minimize_objective else ref_lo
        else:
            obj_penalty = 500.0 if self.minimize_objective else -500.0

        clean_metrics: dict[str, float] = {}
        for m in self.metric_names:
            v = float(metrics.get(m, float("nan")))
            if not np.isfinite(v):
                if m in self._constr_by_name:
                    # Direction-aware infeasible penalty (always margin = -3.0, never feasible on 'le')
                    c = self._constr_by_name[m]
                    v = (c.target - 3.0 * c.scale) if c.direction == "ge" else (c.target + 3.0 * c.scale)
                else:
                    v = obj_penalty
            clean_metrics[m] = v

        src = source_space if source_space is not None else self._last_chosen_space
        obs = Observation(
            x_pds=x_snap,
            z_eds=z_eds,
            u_pds=u_pds,
            u_eds=u_eds,
            phi_lay=phi,
            fidelity=fidelity,
            metrics=clean_metrics,
            feasible=feas,
            objective=obj_val,
            worst_margin=wm,
            wall_s=wall_s,
            source_space=src,
        )

        if fidelity == "L1":
            self.obs_l1.append(obs)
            if src != "INIT":
                self._bo_l1_count += 1
                self._l1_since_last_l2 += 1
            if self.best_lf_obs is None or self._better(obs, self.best_lf_obs):
                self.best_lf_obs = obs
        else:
            self.obs_l2.append(obs)
            if src != "INIT":
                self._l1_since_last_l2 = 0
            improved = self.best_hf_obs is None or self._better(obs, self.best_hf_obs)
            if improved:
                self.best_hf_obs = obs
                if obs.feasible:
                    self.best_hf_obj = obs.objective
                self.succ_count += 1
                self.fail_count = 0
            else:
                self.fail_count += 1
                self.succ_count = 0

            # Adaptive Trust-Region length update
            if self.succ_count >= 3:
                self.tr_length = min(self.tr_length * 1.5, self.tr_max)
                self.succ_count = 0
            elif self.fail_count >= 4:
                self.tr_length = max(self.tr_length * 0.5, self.tr_min)
                self.fail_count = 0

        return obs

    def _better(self, a: Observation, b: Observation) -> bool:
        if a.feasible and not b.feasible:
            return True
        if not a.feasible and b.feasible:
            return False
        if not a.feasible and not b.feasible:
            return a.worst_margin > b.worst_margin
        return (a.objective < b.objective) if self.minimize_objective else (a.objective > b.objective)

    def _fit_space_models(self, space: str) -> tuple[dict[str, NestedResidualMFGP], float]:
        """Fit per-metric NestedResidualMFGP in the requested space ('EDS' or 'PDS')."""
        if self.mode == "zero_transfer":
            # Strictly isolate cross-space BO history: each space sees only INIT + its own queries
            obs_l1_use = [o for o in self.obs_l1 if o.source_space in ("INIT", space)]
            obs_l2_use = [o for o in self.obs_l2 if o.source_space in ("INIT", space)]
            if len(obs_l1_use) < 2:
                obs_l1_use = self.obs_l1
        else:
            obs_l1_use = self.obs_l1
            obs_l2_use = self.obs_l2

        U_l1 = (
            np.array([o.u_eds if space == "EDS" else o.u_pds for o in obs_l1_use], dtype=np.float64)
            if obs_l1_use else None
        )
        U_l2 = (
            np.array([o.u_eds if space == "EDS" else o.u_pds for o in obs_l2_use], dtype=np.float64)
            if obs_l2_use else None
        )
        phi_l2 = np.array([o.phi_lay for o in obs_l2_use], dtype=np.float64) if obs_l2_use else None

        models: dict[str, NestedResidualMFGP] = {}
        total_mll = 0.0
        for m in self.metric_names:
            y_l1 = np.array([o.metrics[m] for o in obs_l1_use], dtype=np.float64) if obs_l1_use else None
            y_l2 = np.array([o.metrics[m] for o in obs_l2_use], dtype=np.float64) if obs_l2_use else None
            gp = NestedResidualMFGP(
                use_layout_features=self.use_layout_features,
                layout_mode=self.layout_mode,
            )
            if self.mode == "single_fidelity" and U_l2 is not None and y_l2 is not None:
                mll = gp.fit(U_l2, y_l2, None, None, None)
            else:
                assert U_l1 is not None and y_l1 is not None
                mll = gp.fit(U_l1, y_l1, U_l2, y_l2, phi_l2)
            models[m] = gp
            total_mll += mll
        return models, total_mll

    def _current_incumbent(self) -> float:
        no_inc = float("inf") if self.minimize_objective else -float("inf")
        if self.best_hf_obs is not None and self.best_hf_obs.feasible:
            return self.best_hf_obj
        if not self.obs_l2 and self.best_lf_obs is not None and self.best_lf_obs.feasible:
            return self.best_lf_obs.objective
        return no_inc

    def _predict_hf_cei(
        self,
        models: dict[str, NestedResidualMFGP],
        U: np.ndarray,
        phi: np.ndarray,
        incumbent: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact analytical HF cEI, log_p_feas_hf, p_feas_l1, lf_var, hf_var."""
        obj_gp = models[self.objective_metric]
        mu_obj, std_obj, lf_std_obj, _ = obj_gp.predict_hf(U, phi)

        obj_scale = max(float(obj_gp.lf_gp.y_std) if obj_gp.lf_gp is not None else 1.0, 1e-6)
        total_lf_var = (lf_std_obj / obj_scale) ** 2
        total_hf_var = (std_obj / obj_scale) ** 2

        hf_mu_m: list[np.ndarray] = []
        hf_std_m: list[np.ndarray] = []
        lf_mu_m: list[np.ndarray] = []
        lf_std_m: list[np.ndarray] = []
        for c in self.constraints:
            sc_norm = max(c.scale, 1e-12)
            mu_c, std_c, lf_sc, _ = models[c.name].predict_hf(U, phi)
            mu_c1, std_c1 = models[c.name].predict_lf(U)
            if c.direction == "ge":
                hf_mu_m.append((mu_c - c.target) / sc_norm)
                lf_mu_m.append((mu_c1 - c.target) / sc_norm)
            else:
                hf_mu_m.append((c.target - mu_c) / sc_norm)
                lf_mu_m.append((c.target - mu_c1) / sc_norm)
            hf_std_m.append(std_c / sc_norm)
            lf_std_m.append(std_c1 / sc_norm)
            total_lf_var = total_lf_var + (lf_sc / sc_norm) ** 2
            total_hf_var = total_hf_var + (std_c / sc_norm) ** 2

        cei = compute_analytical_cei(
            mu_obj, std_obj, hf_mu_m, hf_std_m, incumbent, minimize_obj=self.minimize_objective
        )
        _, log_p_hf = compute_joint_feas_prob(hf_mu_m, hf_std_m) if hf_mu_m else (np.ones(len(mu_obj)), np.zeros(len(mu_obj)))
        p_feas_l1, _ = compute_joint_feas_prob(lf_mu_m, lf_std_m) if lf_mu_m else (np.ones(len(mu_obj)), np.zeros(len(mu_obj)))
        return cei, log_p_hf, p_feas_l1, total_lf_var, total_hf_var

    def suggest(
        self,
        n_cand: int = 512,
        n_mc_acq: int | None = None,  # kept for backwards compatibility; ignored (exact analytical cEI)
        allow_l2: bool = True,
        rem_l1: int | None = None,
        rem_l2: int | None = None,
    ) -> tuple[np.ndarray, str, dict[str, Any]]:
        """Propose next (x_pds, fidelity, diagnostics) via Two-Phase / Adaptive Cost-Aware MF-BO."""
        del n_mc_acq  # exact analytical cEI requires zero Monte Carlo acquisition samples

        # Select search space (EDS vs PDS)
        n_l2_feas = sum(1 for o in self.obs_l2 if o.feasible)
        if self.mode == "phymf_v2":
            if n_l2_feas < self.phase2_min_l2_feasible:
                chosen_space = "EDS"
                self.phase1_eds_steps += 1
                phase_tag = "phase1_eds"
            else:
                chosen_space = "PDS"
                self.phase2_pds_steps += 1
                phase_tag = "phase2_pds"
            models, mll_val = self._fit_space_models(chosen_space)
            space_diag: dict[str, Any] = {
                "chosen_mll": round(mll_val, 2),
                "phase": phase_tag,
                "n_l2_feasible": n_l2_feas,
                "phase1_eds_steps": self.phase1_eds_steps,
                "phase2_pds_steps": self.phase2_pds_steps,
            }
        elif self.mode in ("pds_only", "single_fidelity", "blind_eta_m3", "fixed_sync_m4", "fixed_sync_m4_fixed"):
            chosen_space = "PDS"
            self.phase2_pds_steps += 1
            models, mll_val = self._fit_space_models("PDS")
            space_diag = {"mll_pds": round(mll_val, 2)}
        elif self.mode == "eds_only":
            chosen_space = "EDS"
            self.phase1_eds_steps += 1
            models, mll_val = self._fit_space_models("EDS")
            space_diag = {"mll_eds": round(mll_val, 2)}
        elif self.mode == "zero_transfer":
            chosen_space = "EDS" if (len(self.space_history) % 2 == 0) else "PDS"
            if chosen_space == "EDS":
                self.phase1_eds_steps += 1
            else:
                self.phase2_pds_steps += 1
            models, mll_val = self._fit_space_models(chosen_space)
            space_diag = {"chosen_mll": round(mll_val, 2)}
        else:
            # MLL-adaptive dual-space selection ("phymf" / "phymf_mll" / "no_layout_feat")
            models_eds, mll_eds = self._fit_space_models("EDS")
            models_pds, mll_pds = self._fit_space_models("PDS")
            if mll_eds >= mll_pds:
                chosen_space, models = "EDS", models_eds
                self.phase1_eds_steps += 1
            else:
                chosen_space, models = "PDS", models_pds
                self.phase2_pds_steps += 1
            space_diag = {"mll_eds": round(mll_eds, 2), "mll_pds": round(mll_pds, 2)}

        self.space_history.append(chosen_space)
        self._last_chosen_space = chosen_space

        # Trust-Region center around best HF (or best LF if HF not yet observed)
        anchor = self.best_hf_obs if (self.best_hf_obs is not None) else self.best_lf_obs
        dim = len(self.mapper.eds_lo) if chosen_space == "EDS" else len(self.mapper.pds_lo)
        center = (anchor.u_eds if chosen_space == "EDS" else anchor.u_pds) if anchor is not None else np.full(dim, 0.5)
        lo = np.clip(center - 0.5 * self.tr_length, 0.0, 1.0)
        hi = np.clip(center + 0.5 * self.tr_length, 0.0, 1.0)

        # Sample candidate pool inside TR (80% local TR + 20% global exploration)
        n_local = int(0.8 * n_cand)
        U_local = lo + self.rng.random((n_local, len(center))) * (hi - lo)
        U_global = self.rng.random((n_cand - n_local, len(center)))
        U_pool = np.vstack([U_local, U_global])

        # Project candidate pool to PDK-legal PDS & compute layout proxy features phi_lay
        X_pool: list[np.ndarray] = []
        phi_pool: list[np.ndarray] = []
        for row in U_pool:
            if chosen_space == "EDS":
                x_c = self.mapper.eds_to_pds(self.mapper.denormalize_eds(row))
            else:
                x_c = self.mapper.denormalize_pds(row)
            X_pool.append(x_c)
            phi_pool.append(self.mapper.layout_features(x_c))
        phi_arr = np.array(phi_pool, dtype=np.float64)

        incumbent = self._current_incumbent()
        cei_pool, log_p_pool, p_feas_l1_pool, total_lf_var, total_hf_var = self._predict_hf_cei(
            models, U_pool, phi_arr, incumbent
        )
        if float(np.max(cei_pool)) > 1e-300:
            best_idx = int(np.argmax(cei_pool))
        else:
            best_idx = int(np.argmax(log_p_pool))
        best_x = X_pool[best_idx]
        best_cei = float(cei_pool[best_idx])
        p_feas_l1_best = float(p_feas_l1_pool[best_idx])

        # Evaluate analytical HF cEI over unpromoted L1-feasible points (X_L1^feas \ X_L2)
        unpromoted_l1 = [
            o for o in self.obs_l1
            if o.feasible and not any(np.allclose(o.x_pds, o2.x_pds, atol=1e-10) for o2 in self.obs_l2)
        ]
        best_promo_obs: Observation | None = None
        best_promo_cei: float = 0.0
        if unpromoted_l1 and self.obs_l2 and self.mode != "single_fidelity":
            U_up = np.array([o.u_eds if chosen_space == "EDS" else o.u_pds for o in unpromoted_l1], dtype=np.float64)
            phi_up = np.array([o.phi_lay for o in unpromoted_l1], dtype=np.float64)
            cei_up, log_p_up, _, _, _ = self._predict_hf_cei(models, U_up, phi_up, incumbent)
            up_idx = int(np.argmax(cei_up)) if float(np.max(cei_up)) > 1e-300 else int(np.argmax(log_p_up))
            best_promo_obs = unpromoted_l1[up_idx]
            best_promo_cei = float(cei_up[up_idx])

        # Fidelity decision
        if self.mode == "single_fidelity":
            fid = "L2"
        elif not allow_l2:
            fid = "L1"
        elif self.mode == "blind_eta_m3":
            want_l2 = self.rng.random() < (1.0 / max(self.eta_m3, 1))
            if want_l2 and best_promo_obs is not None:
                fid = "L2_nested_promo"
                best_x = best_promo_obs.x_pds
                best_cei = best_promo_cei
            else:
                fid = "L1"
        elif self.mode in ("fixed_sync_m4_fixed", "fixed_sync_m4"):
            # Strictly periodic nested L2 promotion every k BO L1 steps (never duplicates L1, never misfires on init)
            due_sync = (
                self._bo_l1_count > self._last_sync_bo_l1_count
                and self._bo_l1_count > 0
                and (self._bo_l1_count % max(self.sync_k_m4, 1) == 0)
            )
            if due_sync:
                promo_cand = best_promo_obs
                promo_val = best_promo_cei
                if promo_cand is None:
                    # Fallback if no unpromoted L1 point is feasible yet: pick best unpromoted L1 by HF cEI / margin
                    unp_any = [
                        o for o in self.obs_l1
                        if not any(np.allclose(o.x_pds, o2.x_pds, atol=1e-10) for o2 in self.obs_l2)
                    ]
                    if unp_any:
                        promo_cand = max(unp_any, key=lambda o: o.worst_margin)
                        promo_val = 0.0
                if promo_cand is not None:
                    fid = "L2_nested_promo"
                    best_x = promo_cand.x_pds
                    best_cei = promo_val
                    self._last_sync_bo_l1_count = self._bo_l1_count
                else:
                    fid = "L1"
            else:
                fid = "L1"
            space_diag.update({
                "bo_l1_count": self._bo_l1_count,
                "last_sync_bo_l1": self._last_sync_bo_l1_count,
                "n_unpromoted_l1": len(unpromoted_l1),
            })
        else:
            # Calibrated Expected Amortized-Cost Nested Promotion
            #   C_eff_L1(x) = C_L1 + P_feas_L1(x) * p_promo * C_L2
            #   p_promo     = min(l1_since_last_l2 / target_stride, promo_p_max)
            #   score_l1    = (cEI_HF(x_new) * lf_var_frac) / C_eff_L1(x_new)
            #   score_l2    =  cEI_HF(x_up) / C_L2
            lf_frac = float(total_lf_var[best_idx] / max(total_hf_var[best_idx], 1e-12))
            if rem_l1 is not None and rem_l2 is not None and rem_l2 > 0:
                target_stride = max(float(rem_l1) / float(rem_l2), 1.0)
            else:
                target_stride = max(self.promo_target_stride, 1.0)
            p_promo = min(float(self._l1_since_last_l2) / target_stride, self.promo_p_max)
            c_eff_l1 = max(self.cost_l1_s + p_feas_l1_best * p_promo * self.cost_l2_s, 1e-3)
            score_l1 = (best_cei * lf_frac) / c_eff_l1
            score_l2_promo = best_promo_cei / max(self.cost_l2_s, 1e-3)
            pacing_ok = self._l1_since_last_l2 >= self.min_l1_between_l2

            if (
                best_promo_obs is not None
                and pacing_ok
                and score_l2_promo >= score_l1
                and best_promo_cei > 1e-6
            ):
                fid = "L2_nested_promo"
                best_x = best_promo_obs.x_pds
                best_cei = best_promo_cei
            else:
                fid = "L1"

            space_diag.update({
                "lf_var_frac": round(lf_frac, 4),
                "p_feas_l1": round(p_feas_l1_best, 4),
                "p_promo_rate": round(p_promo, 4),
                "c_eff_l1_s": round(c_eff_l1, 2),
                "l1_since_last_l2": self._l1_since_last_l2,
                "score_l1": round(score_l1, 6),
                "score_l2_promo": round(score_l2_promo, 6),
                "n_unpromoted_l1": len(unpromoted_l1),
            })

        diag = {
            "space": chosen_space,
            "fidelity": fid,
            "cei": round(best_cei, 6),
            "tr_length": round(self.tr_length, 3),
            **space_diag,
        }
        return best_x, fid, diag

    def best_unpromoted_l1_by_hf_posterior(self, n_mc_acq: int | None = None) -> tuple[Observation | None, float]:
        """Return the unpromoted L1-feasible observation with highest analytical HF posterior cEI."""
        del n_mc_acq
        unpromoted = [
            o for o in self.obs_l1
            if o.feasible and not any(np.allclose(o.x_pds, o2.x_pds, atol=1e-10) for o2 in self.obs_l2)
        ]
        if not unpromoted:
            return None, 0.0
        space = self.space_history[-1] if self.space_history else ("PDS" if self.mode == "pds_only" else "EDS")
        models, _ = self._fit_space_models(space)
        U_up = np.array([o.u_eds if space == "EDS" else o.u_pds for o in unpromoted], dtype=np.float64)
        phi_up = np.array([o.phi_lay for o in unpromoted], dtype=np.float64)
        incumbent = self._current_incumbent()
        cei_up, log_p_up, _, _, _ = self._predict_hf_cei(models, U_up, phi_up, incumbent)
        idx = int(np.argmax(cei_up)) if float(np.max(cei_up)) > 1e-300 else int(np.argmax(log_p_up))
        return unpromoted[idx], float(cei_up[idx])
