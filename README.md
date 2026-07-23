# TCL Safe Adaptive Control

This repository contains simulation code for safe adaptive control of thermostatically controlled loads (TCLs) subject to distribution-grid operating constraints. The project grew out of research experiments on learning-based demand-side control and has been reorganized into a Python package with scripts, tests, configs, plotting utilities, and reproducible example assets.

The central problem is practical: an aggregator wants to coordinate many air-conditioner-like loads as a flexible grid resource, but it does not know the exact aggregate thermal dynamics in advance. The controller must learn those dynamics online while keeping customer temperatures, nodal voltages, and line powers within operating limits throughout the learning process.

## Research Overview

Thermostatically controlled loads can shift electrical consumption because they store energy thermally, but large coordinated changes in TCL power can create distribution-network violations. This project studies a safe adaptive controller that:

- represents a heterogeneous TCL population through a cluster-based aggregate model;
- enforces comfort, voltage, and line-flow constraints as chance constraints;
- updates aggregate TCL dynamics online with regularized least-squares estimates;
- selects policies through a covariance-domain optimization that balances learning, performance, and safety;
- compares centralized safe adaptation against an uncontrolled thermostat baseline.

The case study uses a balanced 56-bus distribution feeder with realistic ambient-temperature and non-participating-load profiles. TCLs are assigned across the feeder, grouped into three clusters, and simulated over 50 trials for 10,000 time steps at a 30-second resolution. Voltage limits are set to `[0.95, 1.05]` p.u., and line-flow limits are derived from nominal feeder loading.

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

The simulations use time-varying ambient temperature and non-participating load profiles, so the controller is evaluated under changing operating conditions rather than a static toy example.

## What is included

- Safe policy adaptation and constraint utilities in `src/tcl_safe_adapt/algorithms/`.
- IEEE 123-bus CSV loading utilities and bundled small network data.
- Result serialization helpers for simulation bundles.
- Plotting utilities for voltage, power, thermal, and learning summaries.
- Legacy experiment scripts under `scripts/legacy/` for traceability.
- Selected figures in `docs/figures/` for quick visual inspection.

## Engineering Highlights

- Package-oriented layout under `src/tcl_safe_adapt/` rather than notebook-only research code.
- Reusable IEEE feeder data loading utilities with lightweight regression tests.
- Result-bundle IO helpers for saving simulation metadata and arrays together.
- Separate controlled and uncontrolled simulation entry points for clearer comparisons.
- Plotting and summary utilities for voltage, line power, thermal behavior, and learning curves.
- Legacy scripts retained separately so the cleaned package remains traceable to the original experiments.

Large generated simulation outputs are intentionally not tracked. Recreate them with scripts or store them externally.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

If you are using an existing Conda environment that already provides the scientific stack (`numpy`, `scipy`, `cvxpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm`, `pytest`), install only the local package to avoid rebuilding heavy dependencies:

```bash
pip install -e . --no-deps
pytest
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

The original research scripts are retained under `scripts/legacy/` for traceability.

## Repository Layout

```text
src/tcl_safe_adapt/      Python package
scripts/                 Executable scripts and legacy experiments
configs/                 Example experiment configuration files
data/processed/          Small processed input series
docs/figures/            Selected generated figures for documentation
notebooks/               Analysis notebooks retained for review
tests/                   Lightweight regression and smoke tests
```

## Notes on Artifacts

The original working folder contained many generated plots, cached files, and roughly 30 GB of simulation results. Those files are excluded here by design so the repository remains suitable for GitHub.

Manuscript source files and private paper drafts are also excluded intentionally. Keep any non-public paper materials outside the tracked repository, or under an ignored local folder such as `paper/`, `docs/paper/`, or `manuscript/`.

