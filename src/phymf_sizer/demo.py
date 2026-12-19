"""Dimensionless two-fidelity example. No circuit parameters or external services."""
import json
import numpy as np

from phymf_sizer.core.phymf_bo import PhyMFOptimizer
from phymf_sizer.core.pvt_mc_pruner import SpecConstraint


class SyntheticMapper:
    pds_lo = eds_lo = np.zeros(2)

    def snap_pds(self, x):
        return np.round(np.clip(x, 0, 1) * 64) / 64

    def pds_to_eds(self, x):
        return np.sqrt(x)

    def eds_to_pds(self, z):
        return self.snap_pds(z**2)

    def normalize_pds(self, x):
        return x.copy()

    normalize_eds = denormalize_eds = normalize_pds
    denormalize_pds = snap_pds

    def layout_features(self, x):
        return np.array([np.prod(x)])


def evaluate(x, fidelity):
    a, b = x
    shift = 0.04 if fidelity == "L2" else 0.0
    return dict(ok=True, bias_ok=True, quality=a + b - shift,
                loss=(a - 0.35)**2 + (b - 0.6)**2 + shift * a)


def run():
    mapper = SyntheticMapper()
    optimizer = PhyMFOptimizer(mapper, [SpecConstraint("quality", 0.8, "ge", 1.0)],
                               objective_metric="loss", cost_l1_s=1, cost_l2_s=5, seed=7)
    initial = mapper.snap_pds(np.array([[.2, .2], [.7, .7], [.3, .6],
                                        [.1, .3], [.4, .1], [.5, .8]]))
    for x in initial:
        optimizer.register(x, "L1", evaluate(x, "L1"), 1, "INIT")
    for x in initial[:2]:
        optimizer.register(x, "L2", evaluate(x, "L2"), 5, "INIT")

    # A controlled promotion crosses the two-feasible-point threshold.
    trace = []
    for step in range(4):
        x, fidelity, info = optimizer.suggest(n_cand=64)
        trace.append(dict(space=info["space"], fidelity=fidelity,
                          x=x.tolist(), cei=float(info["cei"])))
        optimizer.register(x, fidelity, evaluate(x, fidelity),
                           1 if fidelity == "L1" else 5, info["space"])
        if step == 0 and not any(np.array_equal(o.x_pds, initial[2]) for o in optimizer.obs_l2):
            optimizer.register(initial[2], "L2", evaluate(initial[2], "L2"), 5, "INIT")
    return trace


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
