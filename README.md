# TCL Safe Adaptive Control

This repository contains simulation code for safe adaptive control of thermostatically controlled loads (TCLs) subject to distribution-grid operating constraints. The project grew out of research experiments on learning-based demand-side control and has been reorganized into a Python package with scripts, configs, plotting utilities, and reproducible example assets.

The central problem is practical: an aggregator wants to coordinate many air-conditioner-like loads as a flexible grid resource, but it does not know the exact aggregate thermal dynamics in advance. The controller must learn those dynamics online while keeping customer temperatures, nodal voltages, and line powers within operating limits throughout the learning process.

## Research Overview

Thermostatically controlled loads can shift electrical consumption because they store energy thermally, but large coordinated changes in TCL power can create distribution-network violations. This project studies a safe adaptive controller that:

- represents a TCL population through a cluster-based aggregate model;
- enforces comfort, voltage, and line-flow constraints as chance constraints;
- updates aggregate TCL dynamics online with regularized least-squares estimates;
- selects policies through a covariance-domain optimization that balances learning, performance, and safety;
- compares centralized safe adaptation against an uncontrolled thermostat baseline.

The case study uses a balanced 56-bus distribution feeder from [[1]](#ref-1) with realistic ambient-temperature and non-participating-load profiles from [[2]](#ref-2). TCLs are assigned across the feeder, grouped into three clusters, and simulated over 50 trials for 10,000 time steps at a 30-second resolution. Voltage limits are set to `[0.95, 1.05]` p.u., and line-flow limits are derived from nominal feeder loading.

These figures summarize selected simulation outputs from the research project. Manuscript source files are intentionally not included in this public repository while the associated paper is not public.

## Key Results

### Network Constraints Remain Satisfied

![Voltage and line-flow quantiles](docs/figures/currents_powers.png)

The safe adaptive controller keeps the lower voltage quantile above the voltage limit and the upper apparent-power quantile below the line-flow limit across the feeder. This is the main safety result: the controller continues to operate within network limits while learning the aggregate TCL model.

### Centralized Control Prevents Low-Voltage Events

![Worst-node voltage comparison](docs/figures/worst_voltage.png)

The uncontrolled thermostat baseline can drive the worst-node voltage outside the desired chance-constraint envelope. The proposed controller reduces that low-voltage risk by coordinating aggregate TCL consumption rather than letting every device respond independently to its local thermostat state.

### Policies Improve as the Model is Learned

![Policy suboptimality over time](docs/figures/policy_suboptimality.png)

After the initial exploration phase, policy suboptimality decreases as the controller refines its estimate of the aggregate TCL dynamics. The result illustrates the intended adaptive-control behavior: the method starts conservatively, then improves performance as uncertainty shrinks.

### Exogenous Conditions Drive the Scenario

![Ambient temperature and load profile](docs/figures/ambient_load.png)

The simulations use real ambient temperature and non-participating load profiles, so the controller is evaluated under realistic operating conditions rather than a static toy example.

## Repository Guide

The repository is organized around a small installable package plus executable research scripts. The package code lives under `src/tcl_safe_adapt/`, while scripts, input data, notebooks, and documentation figures stay in top-level folders so the project can be inspected without digging through experiment scratch space.

`src/tcl_safe_adapt/algorithms/` contains the safe adaptive control implementation and related constraint-construction utilities. This is the core modeling and optimization layer: it builds the aggregate TCL control problem, encodes voltage and line-flow constraints, and implements the policy-adaptation logic used by the controlled simulation.

`src/tcl_safe_adapt/grid/` contains distribution-network loading utilities. The current loader wraps the bundled IEEE-style CSV data and returns network matrices in a form used by the simulation scripts.

`src/tcl_safe_adapt/io/` contains result-bundle helpers for saving arrays and metadata together. The full simulations are long-running, so the code treats generated outputs as external artifacts rather than source files that should be committed.

`src/tcl_safe_adapt/plotting/` contains reusable summary helpers for comparing controlled and uncontrolled runs. The curated figures in `docs/figures/` were generated from these research outputs and are included so readers can understand the case-study behavior without rerunning the full experiment.

`src/tcl_safe_adapt/datasets/ieee123_csv/` contains the small feeder data files needed by the network loader. The distribution-network data comes from the 56-bus case used in [[1]](#ref-1). These files are intentionally bundled with the package because they are lightweight and necessary for the example workflows.

`scripts/` contains command-line entry points. `inspect_ieee123.py` is a quick sanity check for the feeder loader, `run_controlled.py` runs the safe adaptive controller, and `run_uncontrolled.py` runs the thermostat-only baseline used for comparison.

`configs/` contains example configuration files for experiment settings. The current scripts still expose many research parameters directly in code, but the config folder provides a place to move repeatable settings as the project evolves.

`data/processed/` contains compact processed time-series inputs, including ambient-temperature and non-participating-load profiles derived from the OEDI/NREL end-use load profile dataset [[2]](#ref-2). Large generated simulation bundles are intentionally excluded from Git.

`notebooks/` contains analysis notebooks used to inspect and compare simulation outputs. They are retained for transparency and exploratory review, while the reusable implementation lives in the package and scripts.

Root-level project files provide the packaging and collaboration surface: `pyproject.toml` defines the installable package and dependencies, `CONTRIBUTING.md` gives lightweight contribution guidance, and `LICENSE` records the project license.

The public repository intentionally excludes private manuscript source, large generated result bundles, cache files, and exploratory scratch code. Recreate generated outputs with the scripts or store them externally.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python scripts/inspect_ieee123.py
```

If you are using an existing Conda environment that already provides the scientific stack (`numpy`, `scipy`, `cvxpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm`), install only the local package to avoid rebuilding heavy dependencies:

```bash
pip install -e . --no-deps
python scripts/inspect_ieee123.py
```

## Example Commands

Inspect the IEEE 123-bus network loader:

```bash
python scripts/inspect_ieee123.py
```

Run the controlled adaptive simulation used for the main comparison:

```bash
python scripts/run_controlled.py
```

Run the no-control baseline used for the main comparison:

```bash
python scripts/run_uncontrolled.py
```

Both simulation scripts write timestamped result bundles under `results/`. These are long-running research simulations and are intentionally configured to match the full comparison horizon rather than a tiny demo.

## References

<a id="ref-1"></a>[1] S. Bolognani and S. Zampieri, "On the existence and linear approximation of the power flow solution in power distribution networks," IEEE Transactions on Power Systems, vol. 31, no. 1, pp. 163-172, 2015.

<a id="ref-2"></a>[2] E. Wilson, A. Parker, A. Fontanini, E. Present, J. Reyna, R. Adhikari, C. Bianchi, C. CaraDonna, M. Dahlhausen, J. Kim, A. LeBar, L. Liu, M. Praprost, P. White, L. Zhang, P. DeWitt, N. Merket, A. Speake, T. Hong, H. Li, N. Mims Frick, Z. Wang, A. Blair, H. Horsey, D. Roberts, K. Trenbath, O. Adekanye, E. Bonnema, R. El Kontar, J. Gonzalez, S. Horowitz, D. Jones, R. Muehleisen, S. Platthotam, M. Reynolds, J. Robertson, K. Sayers, and Q. Li, "End-use load profiles for the U.S. building stock," Open Energy Data Initiative (OEDI), National Renewable Energy Laboratory (NREL), 2021. doi: [10.25984/1876417](https://doi.org/10.25984/1876417). Accessed: 2026-06-10. [Online]. Available: [https://data.openei.org/submissions/4520](https://data.openei.org/submissions/4520).




