# G-Equivariant Gromov-Wasserstein experiments

Code, synthetic data, saved numerical results, and figure builders for the
planar C2 experiment in the G-Equivariant Gromov-Wasserstein manuscript.

The experiment compares 60 spaces obtained by equipping 20 planar curves with
three C2 actions. It computes all 1,770 unordered pairs using the averaged-cost
formulation over ordinary couplings, together with five lower bounds. The saved
GW values are feasible upper bounds from nonconvex optimization.

## Reproduce the manuscript figures

Use Python 3.14.4, the version recorded for the saved experiment. From the
repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r experiments/planar-c2/requirements.txt
.venv/bin/python experiments/planar-c2/reproduce.py
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python.exe`.
The final command verifies the saved data and regenerates the six figures under
`figures/planar-c2/`. No external dataset or original author directory is needed.

## Check the computation

```sh
.venv/bin/python experiments/planar-c2/reproduce.py --smoke
.venv/bin/python -m pytest experiments/planar-c2
```

## Recompute every pair

Choose fresh output directories:

```sh
.venv/bin/python experiments/planar-c2/reproduce.py --recompute runs/fresh --figure-dir runs/fresh-figures
```

This regenerates the synthetic dataset, reruns the numerical methods, and builds
all figures without overwriting the distributed results. See
[the experiment README](experiments/planar-c2/README.md) for the configuration,
classification rule, stopping tolerances, and output descriptions.

## Contents and version

- `experiments/planar-c2/`: solvers, experiment driver, tests, pinned requirements,
  saved data and results, and integrity manifest.
- `figures/planar-c2/`: all three figure builders and the six saved figures.
- `PUBLICATION.json`: provenance and release version.

Release: [`v1.0.0`](https://github.com/tnghianguyen/g-equivariant-gw-experiments/tree/v1.0.0). The recovered source snapshot is manuscript commit
`3c3702bb31e99628c98a862c2d3a026fde88cef7`. The only change to a saved result is
replacing two local input-path strings in certification metadata with relative
paths; numerical values and scientific arrays are unchanged. The certification driver also records relative input filenames for future
runs. The integrity manifest reflects the metadata change. Historical archives, manuscript files,
and review notes are not part of this repository.
