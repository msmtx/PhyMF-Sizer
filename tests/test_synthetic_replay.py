"""Run every replay stage with dimensionless generated data."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reproduce import PAIRS, MAIN, experiments, heldout, screening


class SyntheticReplay(unittest.TestCase):
    def test_curves_and_families(self):
        methods = {
            "B1_TT": [MAIN, "Raw-PDS", "SF-L2", "Fixed-Sync", "EDS-Only"],
            "B1_5PVT": [MAIN, "Raw-PDS", "SF-L2", "PDS-Only"],
            "B4_LDO": [MAIN, "Raw-PDS", "PDS-Only", "Fixed-Sync", "MLL"],
            "A": [MAIN, "Raw-PDS", "PDS-Only"],
        }
        runs, events = [], []
        for block, group in methods.items():
            for j, method in enumerate(group):
                for i, pair in enumerate(PAIRS):
                    ids = dict(block=block, pair=pair, method=method)
                    value = 3 + i + j + int(block == "A")
                    if block != "A":
                        runs.append(dict(**ids, final=value, clean=1, l2=8, pds=1, eds=1,
                                         saved_nominal=0, saved_later=0))
                    for k in range(1, 9):
                        events.append(dict(**ids, event=k, seconds=k, best=value if k > 1 else ""))
        results = experiments(dict(runs=runs, events=events))
        self.assertEqual(results["counts"]["l2"], 896)
        self.assertEqual(results["paired"]["B1_TT"]["SF-L2"]["final"]["wins"], 8)
        self.assertEqual(results["regime_C_vs_A"][MAIN]["p"], 2/256)
        self.assertEqual(results["medians"]["B4_LDO"][MAIN]["first_s"], 2)
        with self.assertRaises(ValueError):
            experiments(dict(runs=runs, events=events[:-1]))

    def test_errors_and_ranks(self):
        errors = [dict(setting="Unknown", metric=m, example=i, eds=i, pds=2*i)
                  for m in ("a","b","c","d") for i in range(1,17)]
        calc = heldout(errors)["Unknown"]["a"]
        self.assertAlmostEqual(calc["change_pct"], -50)
        self.assertAlmostEqual(calc["holm4"], 4 * 2/65536)
        ranks = [dict(encoding="trial", fold=j, candidate=i, partial=25-i, full=i)
                 for j in range(8) for i in range(1,25)]
        stopping = [dict(ordered_pass=mask, recorded_calls=n)
                    for mask, n in [("01111",1), ("11001",3), ("11111",5)]]
        result = screening(dict(stopping=stopping, ranks=ranks))
        self.assertEqual((result["matches"], result["calls"]), (3, 9))
        np.testing.assert_allclose(result["ranks"]["trial"]["rho_quartiles"], -1.0)
        self.assertEqual(result["ranks"]["trial"]["top3_overlap"], 0)
