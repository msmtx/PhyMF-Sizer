"""Offline statistical replay over projected records. Inputs are read only."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median
import argparse
import csv
import hashlib
import json

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon


# Limits in seconds, pre-feasibility penalty and midpoint in seconds.
LIMITS = {"B1_TT": (1300, 100, 700), "B1_5PVT": (2100, 150, 1400),
          "B4_LDO": (1500, 140, 800), "A": (2100, 150, 1400)}
REFERENCE = {"B1_TT": "SF-L2", "B1_5PVT": "Raw-PDS", "B4_LDO": "Raw-PDS"}
MAIN = "PhyMF-Sizer"
PAIRS = [f"P{i:02}" for i in range(1, 9)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(directory):
    manifest = Path(__file__).with_name("data.sha256")
    tables = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        path = directory / name
        require(path.is_file() and not path.is_symlink(), f"Missing or linked input: {name}")
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == digest, f"Checksum mismatch: {name}")
        tables[path.stem] = list(csv.DictReader(raw.decode("ascii").splitlines()))
    return tables


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    q = np.maximum.accumulate(ps[order] * np.arange(len(ps), 0, -1))
    return np.minimum(1, q)[np.argsort(order)].tolist()


def paired(a, b):
    """Two-sided signed-rank test by enumeration. Lower is better."""
    require(len(a) == len(b) and 0 < len(a) <= 16, "Invalid pair count")
    d = np.asarray(a) - np.asarray(b)
    require(np.isfinite(d).all(), "Nonfinite pair")
    nonzero = d[np.abs(d) > 1e-10]
    ranks = rankdata(abs(nonzero))
    statistic = abs(ranks @ np.sign(nonzero))
    extreme = sum(abs(ranks @ s) >= statistic for s in product((-1, 1), repeat=len(ranks)))
    return dict(wins=int(sum(nonzero < 0)), ties=len(d)-len(nonzero),
                losses=int(sum(nonzero > 0)), p=float(extreme / 2**len(ranks)))


def curve_metrics(block, events):
    horizon, penalty, checkpoint = LIMITS[block]
    t = np.array([float(x["seconds"]) for x in events])
    require(np.isfinite(t).all() and min(t) >= 0 and (np.diff(t) >= 0).all(), "Invalid times")
    values = np.array([penalty] + [float(e["best"] or penalty) for e in events])
    require(np.isfinite(values).all(), "Nonfinite trajectory")

    def curve(at):
        return values[np.searchsorted(t, at, side="right")]

    grid = curve(np.linspace(0, horizon, 501))
    edges = np.unique(np.r_[0, t[t < horizon], horizon])
    first = min([horizon] + [float(e["seconds"]) for e in events if e["best"]])
    return dict(auc=float((grid[:-1] + grid[1:]).sum()/1000),
                step_auc=float(curve(edges[:-1]) @ np.diff(edges)/horizon),
                midpoint=float(curve(checkpoint)), first_s=first, end=float(curve(horizon)))


def experiments(tables):
    groups = defaultdict(list)
    for row in tables["events"]:
        groups[row["block"], row["method"], row["pair"]].append(row)
    runs = tables["runs"]
    result = {(x["block"], x["method"], x["pair"]): x for x in runs}
    require(len(result) == len(runs) == 112 and len(groups) == 136, "Unexpected run count")
    require({k for k in groups if k[0] != "A"} == set(result), "Unpaired curves")
    blocks = defaultdict(lambda: defaultdict(dict))
    for key, events in groups.items():
        block, method, pair = key
        n = 8 if block == "A" else int(result[key]["l2"])
        require([int(e["event"]) for e in events] == list(range(1, n+1)), "Event order")
        stats = curve_metrics(block, events)
        if block != "A":
            stats.update(final=float(result[key]["final"]), clean=int(result[key]["clean"]))
        blocks[block][method][pair] = stats
    summaries, contrasts, family = {}, {}, []
    for block, methods in blocks.items():
        summaries[block] = {}
        for method, rows in methods.items():
            require(sorted(rows) == PAIRS, "Incomplete pairing")
            summaries[block][method] = {
                k: median(s[k] for s in rows.values()) for k in rows[PAIRS[0]] if k != "clean"
            }
        if block == "A":
            continue
        contrasts[block] = {}
        for method, rows in methods.items():
            if method == MAIN:
                continue
            entry = {}
            for metric in ("final", "auc", "midpoint", "step_auc", "end"):
                for clean in (False, True):
                    ids = [i for i in PAIRS if not clean or (methods[MAIN][i]["clean"] and rows[i]["clean"])]
                    test = paired([methods[MAIN][i][metric] for i in ids], [rows[i][metric] for i in ids])
                    entry[metric + ("_clean" if clean else "")] = test
                    if not clean and method == REFERENCE[block] and metric in ("final", "auc", "midpoint"):
                        family.append(test)
            contrasts[block][method] = entry
    require(len(family) == 9, "Invalid reference family")
    for test, q in zip(family, holm([t["p"] for t in family])):
        test["holm9"] = q
    regime = {}
    for method, rows in blocks["A"].items():
        regime[method] = paired([blocks["B1_5PVT"][method][i]["auc"] for i in PAIRS],
                                [rows[i]["auc"] for i in PAIRS])
    for test, q in zip(regime.values(), holm([t["p"] for t in regime.values()])):
        test["holm3"] = q
    tt = [v for v in runs if v["method"] == MAIN and v["block"] == "B1_TT"]
    counts = dict(total=len(runs), clean=sum(int(v["clean"]) for v in runs),
                  l2=sum(int(v["l2"]) for v in runs), tt_pds=sum(int(v["pds"]) for v in tt),
                  tt_eds=sum(int(v["eds"]) for v in tt),
                  saved_nominal=sum(int(v["saved_nominal"] or 0) for v in runs),
                  saved_later=sum(int(v["saved_later"] or 0) for v in runs))
    return dict(counts=counts, medians=summaries, paired=contrasts, regime_C_vs_A=regime)


def heldout(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["setting"]][row["metric"]].append(row)
    report = {}
    for setting, metrics in groups.items():
        outputs = {}
        for name, values in metrics.items():
            n = 7 if setting == "Known-valid-only" else 16
            require(len(values) == len({v["example"] for v in values}) == n, "Held-out pairing")
            a, b = np.array([[float(v["eds"]), float(v["pds"])] for v in values]).T
            require(np.all(a >= 0) and np.all(b >= 0), "Negative absolute error")
            u, v = np.sqrt(np.mean(a**2)), np.sqrt(np.mean(b**2))
            p = wilcoxon(a, b, method="exact").pvalue
            outputs[name] = dict(eds=float(u), pds=float(v), change_pct=float(100*(u/v-1)),
                                 wins=int(sum(a < b)), n=n, p=float(p))
        require(len(outputs) == 4, "Expected four endpoints")
        for item, q in zip(outputs.values(), holm([item["p"] for item in outputs.values()])):
            item["holm4"] = q
        report[setting] = outputs
    return report


def screening(tables):
    matches = calls = 0
    for row in tables["stopping"]:
        flags = row["ordered_pass"]
        require(len(flags) == 5 and set(flags) <= {"0","1"}, "Invalid mask")
        n = flags.index("0")+1 if "0" in flags else 5
        require(n == int(row["recorded_calls"]), "Prefix length differs")
        calls += n
        matches += ("0" not in flags[:n]) == ("0" not in flags)
    folds = defaultdict(lambda: defaultdict(list))
    for row in tables["ranks"]:
        folds[row["encoding"]][row["fold"]].append(row)
    out = {}
    for name, groups in folds.items():
        rhos, overlap = [], []
        require(len(groups) == 8, "Expected eight folds")
        for group in groups.values():
            require([int(g["candidate"]) for g in group] == list(range(1,25)), "Rank order")
            ranks = np.array([[float(g["partial"]), float(g["full"])] for g in group]).T
            rhos.append(spearmanr(*ranks).statistic)
            x, y = np.argsort(-ranks, axis=1, kind="stable")[:, :3]
            overlap.append(len(set(x) & set(y)))
        out[name] = dict(rho_quartiles=np.percentile(rhos, [25,50,75]).tolist(),
                         top3_overlap=float(np.mean(overlap)))
    return dict(matches=matches, calls=calls, ranks=out)


def replay(directory):
    tables = load_inputs(directory)
    result = experiments(tables)
    result["heldout"] = heldout(tables["errors"])
    result["asymmetric_replay"] = screening(tables)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with the five projected CSVs")
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.data), sort_keys=True, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
