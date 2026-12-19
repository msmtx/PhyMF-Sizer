# Statistical replay

The commands in the README run offline after installation. The analysis uses
NumPy 2.4.6 and SciPy 1.17.1. Run the scripts from a source checkout. Installing
the wheel alone provides the optimizer and demo.

## Input contract

The input directory contains five ASCII CSVs with a header. Byte digests are
listed in [data.sha256](../scripts/data.sha256) with CRLF normalized to LF.
Pair IDs preserve pairing within an experiment. They do not recover the original
random seeds. The event-level files contain derived outcomes. Redistribution
requires separate authorization.

| File | Rows | Interpretation |
| --- | ---: | --- |
| `runs.csv` | 112 | Block, method, pair, clean flag, high-fidelity count, EDS/PDS steps, selected objective, and two saved-call counts |
| `events.csv` | 1,240 | Block, method, pair, event number, elapsed evaluation seconds and incumbent objective. Empty before feasibility. Includes 24 supplementary Regime A curves in addition to 112 main curves |
| `errors.csv` | 156 | Setting, metric, example, absolute EDS and PDS errors. Known and Unknown have 16 examples per metric. Known-valid-only reuses seven examples |
| `ranks.csv` | 576 | Encoding, fold, candidate position and two average ranks. Higher ranks correspond to larger predicted probabilities |
| `stopping.csv` | 192 | Five ordered binary pass flags, nominal first, and recorded prefix length. Read flags as text to preserve leading zeros |

## Estimands

All objective comparisons use lower-is-better ordering. The selected final
objective and time-limited incumbent are distinct. The main comparisons include
all eight pairs. The `_clean` fields keep pairs with both runs marked clean.
Each method's medians include all eight archived records, without further
filtering by endpoint feasibility. These medians may differ from a table
restricted to feasible endpoints.

| Block | Objective | Horizon (s) | Initial penalty | Checkpoint (s) |
| --- | --- | ---: | ---: | ---: |
| B1_TT | Power (µW) | 1300 | 100 | 700 |
| B1_5PVT and A | Power (µW) | 2100 | 150 | 1400 |
| B4_LDO | Quiescent current (µA) | 1500 | 140 | 800 |

The incumbent is right-continuous. `auc` uses the normalized trapezoid sum on
501 uniformly spaced grid points. `step_auc` integrates the recorded steps
exactly. `first_s` is capped at the block horizon, including runs without any
feasible observation. Event times refer to historical evaluations.

Signed-rank tests enumerate both signs for each nonzero paired difference.
Absolute differences up to 1e-10 count as ties, and equal magnitudes receive
average ranks. The nine-test Holm sensitivity analysis covers final objective,
grid AUC and checkpoint per block. Comparators are SF-L2 for B1_TT and Raw-PDS
for the other two main blocks. The three Regime C versus A comparisons form a
separate family. Other run comparisons are unadjusted unless explicitly labeled.

Held-out changes are 100 × (RMSE_EDS / RMSE_PDS − 1). The paired two-sided
Wilcoxon tests compare absolute errors. Holm correction is applied across the
four metrics separately within each setting. The valid-only subset is a
sensitivity analysis.

## Interpreting screening results

Saved calls in the main five-corner runs come from two counters. The nominal
counter already counts skipped calls. Their sum is 300 + 232 = 532 out of
8 × 24 × 5 = 960 possible calls. The separate asymmetric replay checks
whether stopping at the first failed flag preserves the exhaustive decision
and matches each recorded prefix length. It uses 338 calls on 192 candidates.
The ordered flags cannot re-estimate the original adaptive ordering policy.

Spearman correlations use the supplied within-fold ranks and report quartiles
across eight folds. The mean top-three overlap counts shared candidates per
fold, with stable candidate order for ties. No surrogate is retrained during
this replay.
