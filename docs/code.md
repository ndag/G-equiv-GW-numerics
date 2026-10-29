# Code guide

`planar_c2` is a Python package in the repository root. No installation step is
needed beyond installing `requirements-lock.txt`. Use normal package imports,
for example `from planar_c2.averaged_cost import solve_averaged_c2_gw`, or run
modules with `python -m` from the repository root.

## Numerical computation

| Module | Responsibility |
|---|---|
| `experiment` | Runs the complete experiment and writes the numerical artifacts |
| `curves` | Generates curve samples, assigns C2 actions, and records dataset labels |
| `gw` | Standard GW solver and shared numerical utilities |
| `averaged_cost` | C2-Equivariant GW solver using the Haar-averaged cost and ordinary couplings |
| `lower_bounds` | Finite formulas for the lower bounds |
| `bound_matrices` | Assembles the lower-bound comparison matrices |
| `scalar_bounds` | Additional scalar Wasserstein formulas and their mathematical checks; not called by the paper pipeline |
| `certification` | Uses lower/upper intervals to assess pairwise brackets and classification decisions |

`experiment` is the only driver for a complete numerical run. Solver settings
are collected in `curves.Config` and recorded in each run's `results.json`.
The solver returns a raw ordinary coupling; the experiment independently checks
its marginals and objective before saving it.

## Reporting and reproduction

| Module | Responsibility |
|---|---|
| `results` | Loads saved matrices and labels; validates classification, ratios, and MDS statistics |
| `table` | Exports Table 1 as CSV and LaTeX using the shared reporting functions |
| `plotting.make_samples` | Draws the sampled curves from `dataset.npz` |
| `plotting.make_figure` | Draws the three actions on the first ellipse |
| `plotting.make_results` | Draws matrix comparisons, summary statistics, MDS, and dendrograms |
| `snapshot` | Checks the hashes and completeness of the distributed numerical artifacts |
| `smoke` | Runs small solver controls |
| `reproduce` | Coordinates integrity checks, computations, figure generation, table export, and tests |

The root `reproduce.py` calls `planar_c2.reproduce.main`. The table exporter and
figure builder import their numerical reporting functions from `results`;
neither dynamically loads a plotting script. Inputs come from `data/planar-c2/`
or a specified numerical output directory. Generated outputs go under `runs/`.

## Tests and saved data

Tests live in `tests/` and import the package directly. They cover the averaged
cost, line search, solver controls, curve actions, lower bounds, interval
calculations, saved-data integrity, and reproduction commands. The root
`--check` command runs the suite.

`data/planar-c2/` contains the ten saved scientific artifacts and their manifest.
`figures/planar-c2/` contains reference images only. The numerical snapshot's
original source hashes are preserved; current source changes belong to Git
history and a separate validation record.
