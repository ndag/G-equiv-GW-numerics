# Reproducing the planar C2 experiment

This directory contains one numerical pipeline, its tests, and the numerical
snapshot used by the manuscript figures. It generates 20 planar carriers from
four curve families, with five variations per family and 24 uniformly weighted
points per carrier. Three designated C2 actions on each carrier produce 60
spaces with specified actions and 1,770 unordered comparisons. The generator uses seed
`20260828`; the complete configuration is recorded in `output/results.json`.

Ordinary GW is the reference method. C2-GW is computed by minimizing the
four-coordinate Haar-averaged squared cost over **all ordinary uniform
couplings**. Each pair uses 12 starts: a row-signature assignment, the product
coupling, and ten ordinary random permutation couplings. The starts do not
depend on the actions. Frank–Wolfe uses an ordinary assignment oracle, an exact
quadratic line search, at most 45 iterations, and the recorded stopping
tolerance `1e-10`. The reported distance is one half the square root of the averaged
objective evaluated at the raw output coupling. The output coupling is saved
directly; there is no final averaging step.

## Environment

The recorded environment uses Python 3.14.4. `requirements.txt` retains these
five pinned dependencies: NumPy 2.5.2, SciPy 1.18.0, Matplotlib 3.11.1, pytest
9.1.1, and Pillow 12.3.0. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r experiments/planar-c2/requirements.txt
```

Use Python 3.14.4 to match the recorded environment. On Windows, the environment's
Python executable is `.venv\Scripts\python.exe`.

## Rebuild the six figures from the saved results

```sh
.venv/bin/python experiments/planar-c2/reproduce.py
```

This validates the SHA256 hashes in `saved-artifacts.json` and regenerates the
six distributed PNGs in `figures/planar-c2/`. The saved numerical inputs remain
unchanged. Use `--figure-dir NEW_FIGURE_DIRECTORY` to place figures elsewhere.
All defaults are resolved relative to the scripts, so an absolute script path
also works from an unrelated working directory.

The canonical snapshot lives directly in `output/`:

- `objects.csv` records each object's identity, carrier, action, and parameters.
- `dataset.npz` saves the generated coordinates, metrics, actions, and object order.
- `distance-matrices.npz` contains `ordinary_gw` and the sole C2 upper matrix,
  `c2_gw`, obtained from the raw all-couplings averaged-cost objective.
- `lower-bound-distance-matrices.npz` contains those two matrices and the five
  lower bounds: `flb_g`, `slb_g`, `tlb_g`, `slb_g2`, and `tlb_g2`.
- `couplings.npz` saves every unordered pair index and its raw ordinary coupling,
  actions, objective, stationarity gap, and solver time. `pair-results.csv`
  records independent objective and marginal checks. Raw equivariance residuals
  are descriptive and need not vanish.
- `results.json` records solver metadata, configuration, all seven methods'
  classification predictions and accuracies, bound tightness, MDS summaries,
  diagnostics, environment, source hashes, and measured runtimes.
- `classification-predictions.csv`, `certification-results.json`, and
  `CERTIFICATION_REPORT.md` provide the classification observations and interval
  certificates.

Classification averages the three closest eligible references within each
action class, then chooses the smallest class mean. The same-curve exclusion
removes all action copies of the query carrier. The same-family exclusion
removes every reference from the query curve family. Exact score ties use the
recorded action order.

## Check the solvers without a full rerun

```sh
.venv/bin/python experiments/planar-c2/reproduce.py --smoke
.venv/bin/python -m pytest experiments/planar-c2
```

The smoke check validates the snapshot and tests a generated small curve's
ordinary-GW control, identical-action averaged-cost control, different-action
averaged-cost distance, and raw coupling marginals and objective. It does not
draw figures.

## Recompute the complete experiment

Choose a directory that does not exist:

```sh
.venv/bin/python experiments/planar-c2/reproduce.py --recompute runs/planar-c2-fresh --figure-dir runs/planar-c2-fresh-figures
```

This copies the experiment source to the new directory and runs
`averaged_cost_experiment.py` once. That driver generates the dataset, computes
ordinary GW and all-couplings averaged-cost C2-GW, computes all five exact lower
bounds, evaluates classification, and constructs interval certificates. The
figure builders then use this fresh canonical output. Existing run directories
are refused, and the distributed numerical snapshot is preserved.

To run just the numerical pipeline, without copying sources or drawing figures:

```sh
python experiments/planar-c2/averaged_cost_experiment.py --output NEW_RUN/output
```

The destination must not exist. No baseline files, historical solver run, or
timing pilot is required. Lower bounds use the unchanged sorting or assignment
oracles, without entropic regularization. To deliberately update the distributed
snapshot, first preserve the prior snapshot, replace `output/` with the new
complete canonical output, and record its hashes:

```sh
python experiments/planar-c2/reproduce.py --write-manifest
```

Both GW optimizations are nonconvex, so their computed values are feasible
upper bounds. The exact `tlb_g2` lower bound and the averaged-cost upper bound
form pairwise intervals. A classification decision is certified only when its
upper class score lies strictly below all competing lower class scores. The
certification report records the actual counts; it does not assume that every
decision or every pair is certified. Matching seeds and dependencies supports
reproducibility but does not establish global optimality. Numerical libraries,
assignment ties, and platforms can affect trajectories, runtimes, and rendering.

## Code and data availability

The synthetic data and required code are included. No external dataset,
author-specific folder, or sibling solver is needed. Scientific claims should
identify the distributed snapshot separately from a newly recomputed run. This repository contains the complete reproduction bundle for the
distributed numerical snapshot.

