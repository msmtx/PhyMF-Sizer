"""Check the paper's archived comparisons without invoking a simulator."""
from pathlib import Path
import argparse
import math

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce import replay, require, MAIN


def verify(report):
    counts = report["counts"]
    require(counts == dict(total=112, clean=106, l2=1048, tt_pds=237, tt_eds=0,
                           saved_nominal=300, saved_later=232), "Run count drift")
    comparisons = report["paired"]
    med = report["medians"]
    checks = []

    def check(label, actual, expected, tolerance=1e-10):
        require(math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0),
                f"{label}: {actual} differs from {expected}")
        checks.append(label)

    for method, ref in [(MAIN, 41.9689), ("Raw-PDS", 41.8636), ("SF-L2", 42.6573)]:
        check(f"TT power {method}", med["B1_TT"][method]["final"], ref)
    tt = comparisons["B1_TT"]["SF-L2"]
    check("TT wins", tt["final"]["wins"], 8)
    check("TT raw", tt["final"]["p"], 0.0078125)
    check("TT clean subset", tt["final_clean"]["p"], 0.0625)
    check("TT nine-test sensitivity", tt["final"]["holm9"], 0.0703125)
    check("TT cold wins", comparisons["B1_TT"]["Raw-PDS"]["final"]["losses"], 6)
    check("Five-corner power", comparisons["B1_5PVT"]["Raw-PDS"]["final"]["p"], 0.546875)
    check("Five-corner AUC", comparisons["B1_5PVT"]["SF-L2"]["auc"]["p"], 0.0078125)
    check("Regime A AUC", med["A"][MAIN]["auc"], 101.3044539)
    check("Regime C AUC", med["B1_5PVT"][MAIN]["auc"], 94.51870995)
    check("Regime A vs C", report["regime_C_vs_A"][MAIN]["p"], 0.03125)
    check("Regime family", report["regime_C_vs_A"][MAIN]["holm3"], 0.09375)
    check("Warm start time", med["B4_LDO"][MAIN]["first_s"], 264.575)
    check("Cold start time", med["B4_LDO"]["Raw-PDS"]["first_s"], 710.38)
    check("Regulator AUC", comparisons["B4_LDO"]["Raw-PDS"]["auc"]["p"], 0.0078125)
    check("Regulator current", comparisons["B4_LDO"]["Raw-PDS"]["final"]["p"], 0.1484375)
    errors = report["heldout"]
    check("Known UGF Holm", errors["Known"]["ugf_mhz"]["holm4"], 0.030517578125)
    unknown = errors["Unknown"]
    for key, change in zip(("dc_gain_db", "pm_deg", "power_uw", "ugf_mhz"),
                           (4.5940759, 4.8522209, 4.056317, -35.4215876)):
        check(key, unknown[key]["change_pct"], change, 1e-6)
    check("Unknown UGF wins", unknown["ugf_mhz"]["wins"], 12)
    check("Unknown UGF raw", unknown["ugf_mhz"]["p"], 0.001678466796875)
    check("Unknown UGF Holm", unknown["ugf_mhz"]["holm4"], 0.0067138671875)
    audit = report["asymmetric_replay"]
    check("Preserved decisions", audit["matches"], 192)
    check("Calls in stopping replay", audit["calls"], 338)
    for name, rho, overlap in (("asymmetric", -0.31000, 0), ("finite", 0.72787, 1.5),
                               ("symmetric", 0.91609, 1.875)):
        check(name, audit["ranks"][name]["rho_quartiles"][1], rho, 1e-5)
        check(name + " overlap", audit["ranks"][name]["top3_overlap"], overlap)
    return len(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    try:
        n = verify(replay(args.data))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"PASS: run accounting and {n} numeric checks")
