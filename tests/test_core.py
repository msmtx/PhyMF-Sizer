import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce import curve_metrics, holm, load_inputs, paired
from phymf_sizer.demo import SyntheticMapper, run
from phymf_sizer.core.phymf_bo import PhyMFOptimizer
from phymf_sizer.core.pvt_mc_pruner import (
    AdaptivePVTCornerRanker, SpecConstraint, compute_joint_feas_prob, sequential_wilson_mc_gate,
)


class OptimizerTests(unittest.TestCase):
    def test_switch_and_reproducibility(self):
        first = run()
        self.assertEqual(first, run())
        self.assertEqual([s["space"] for s in first], ["EDS", "PDS", "PDS", "PDS"])
        self.assertGreater(first[0]["cei"], 0)
        for s in first:
            self.assertIn(s["fidelity"], ("L1", "L2"))
            self.assertTrue(np.isfinite(s["cei"]))
            np.testing.assert_array_equal(s["x"], SyntheticMapper().snap_pds(s["x"]))

    def test_mapper_roundtrip(self):
        mapper = SyntheticMapper()
        x = mapper.snap_pds(np.random.default_rng(0).random((50, 2)))
        np.testing.assert_array_equal(x, mapper.eds_to_pds(mapper.pds_to_eds(x)))

    def test_bias_required(self):
        opt = PhyMFOptimizer(SyntheticMapper(), [SpecConstraint("score", 1, "ge", 1)],
                             objective_metric="cost")
        for flag in (False, None, True):
            result = dict(score=2.0, cost=0.1, ok=True)
            if flag is not None:
                result["bias_ok"] = flag
            obs = opt.register(np.array([.8, .6]), "L1", result, 1)
            self.assertEqual(obs.feasible, flag is True)

    def test_pruning_and_ranking(self):
        corners = [(name, 0., 1.) for name in "abc"]
        ranker = AdaptivePVTCornerRanker(corners)
        def evaluate(name, *args):
            return dict(ok=True, bias_ok=name != "b", value=1)
        constraint = [SpecConstraint("value", 0, "ge", 1)]
        first = ranker.evaluate_with_pruning(evaluate, constraint)
        self.assertEqual(first["n_corners_run"], 2)
        self.assertEqual(ranker.ordered_corners()[0], corners[1])
        second = ranker.evaluate_with_pruning(evaluate, constraint)
        full = ranker.evaluate_with_pruning(evaluate, constraint, prune_enabled=False)
        self.assertEqual((second["n_corners_run"], full["n_corners_run"]), (1, 3))
        self.assertFalse(second["passed_all"] or full["passed_all"])

    def test_wilson(self):
        for flags, status in (([True]*9, "continue"), ([False]*10, "reject_early"),
                              ([True]*100, "accept_certified")):
            self.assertEqual(sequential_wilson_mc_gate(flags)["decision"], status)

    def test_joint_probability(self):
        p, logp = compute_joint_feas_prob([np.zeros(3)]*2, [np.ones(3)]*2)
        np.testing.assert_allclose(p, 0.25)
        np.testing.assert_allclose(np.exp(logp), p)


class StatisticsTests(unittest.TestCase):
    def test_paired_ties_and_symmetry(self):
        self.assertEqual(paired([1, 2], [1, 2])["p"], 1)
        self.assertEqual(paired([1]*8, [2]*8)["p"], 2/256)
        self.assertEqual(paired([1, 2, 3], [2, 2, 2])["p"], 1)
        with self.assertRaises(ValueError):
            paired([1], [1, 2])

    def test_adjustment_restores_order(self):
        np.testing.assert_allclose(holm([0.05, 0.01, 0.012]), [0.05, 0.03, 0.03])

    def test_right_continuous_curve(self):
        r = curve_metrics("B1_TT", [dict(seconds=10, best=""), dict(seconds=700, best=50)])
        self.assertEqual((r["midpoint"], r["first_s"]), (50, 700))
        self.assertAlmostEqual(r["step_auc"], (700*100 + 600*50)/1300)
        self.assertEqual(curve_metrics("B4_LDO", [dict(seconds=100, best="")])["first_s"], 1500)

    def test_missing_and_tampered_inputs(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Missing"):
                load_inputs(Path(tmp))
            for path in ("errors", "ranks", "events", "runs", "stopping"):
                (Path(tmp) / (path + ".csv")).write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                load_inputs(Path(tmp))


if __name__ == "__main__":
    unittest.main()
