# PhyMF-Sizer

Python implementation of the optimizer and statistical analyses for
**PhyMF-Sizer: Physics-Guided Dual-Space Multi-Fidelity Analog IC Sizing With Deterministic Post-Layout Parasitic Feedback in 65-nm CMOS**.

The optimizer learns one nested residual Gaussian process per metric. It proposes
candidates in electrical coordinates (EDS) until two high-fidelity evaluations
are feasible, then uses physical coordinates (PDS). The two coordinate systems
share observations. A cost-aware acquisition policy chooses between proposing a
new low-fidelity point and promoting an existing one.

## Quick start

Use Python 3.12 in a clean virtual environment. From the repository root run

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux or macOS users can instead run source .venv/bin/activate
python -m pip install .
python -m phymf_sizer.demo
python -m unittest discover -s tests -v
```

The demo returns four proposals in the order EDS, PDS, PDS, PDS. A controlled
high-fidelity observation after the first proposal demonstrates the switch.
The mapper uses a dimensionless grid, a square-root transform and two analytic
functions. These outputs illustrate the optimizer only. The test suite generates
its own inputs, including artificial run histories and held-out predictions.

## What can be reproduced?

| Task | Inputs | Entry point |
| --- | --- | --- |
| Two-fidelity optimization and corner screening | Included synthetic example and tests | `python -m phymf_sizer.demo` and the test suite |
| Paired comparisons, learning curves, rank concordance, stopping and error analysis | Five separate, authorized CSV files | `scripts/reproduce.py` |
| Run accounting and numerical regression checks | The same five files | `scripts/verify.py` |

The paper data are **not bundled**. Users with an authorized copy of the
[projected inputs](docs/reproduction.md) can run the following commands from
the source checkout. Replace `INPUT_DIRECTORY` with their directory.

```sh
python scripts/verify.py --data INPUT_DIRECTORY
python scripts/reproduce.py --data INPUT_DIRECTORY > results.json
```

The scripts verify the input digests before analysis. They do not download data.
The original foundry models, process-specific mappers, device lookup tables,
circuit netlists, layout generators, extraction engines and raw simulation
outputs are outside this distribution. Replaying recorded statistics cannot
regenerate the physical designs or independently validate simulation fidelity.

## Source map

- [Optimizer](src/phymf_sizer/core/phymf_bo.py) handles trust regions, acquisition and fidelity selection.
- [Surrogates](src/phymf_sizer/core/mf_gp.py) fit the low-fidelity model and high-fidelity residual.
- [Screening](src/phymf_sizer/core/pvt_mc_pruner.py) implements corner ranking, feasibility checks and a sequential Wilson rule.
- [Synthetic example](src/phymf_sizer/demo.py) provides the mapper interface and evaluation callback.
- [Analysis conventions](docs/reproduction.md) specify endpoints, censoring, pairing and multiplicity.

## License and citation

The [MIT license](LICENSE) covers the software. It confers no rights to
external datasets, design kits or commercial tools. See [CITATION.cff](CITATION.cff)
for software citation metadata.
