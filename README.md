# G-Equivariant Gromov-Wasserstein experiments

Code and data for **The G-Equivariant Gromov-Wasserstein distance**, by
**Facundo Mémoli, Tom Needham, and Trung Nghia Nguyen**.

The experiment compares twenty planar curves, each equipped with three
specified $C_2$-actions. The resulting sixty spaces give 1,770 pairwise
comparisons. This repository includes the synthetic data, numerical results,
and scripts for producing Table 1 and Figures 4–8 of the manuscript.

**Status:** private while the manuscript is in preparation.

[Getting started](#getting-started) · [Running the experiment](#running-the-experiment) · [Paper results](#paper-results) · [Data and code](#data-and-code)

## Getting started

Use **Python 3.14.4**, the version used for the verified run. The package
versions are fixed in [requirements-lock.txt](requirements-lock.txt).

With access to this private repository, run:

```sh
git clone https://github.com/tnghianguyen/g-equivariant-gw-experiments.git
cd g-equivariant-gw-experiments
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python reproduce.py
```

The last command uses the included numerical results to regenerate the figures
and recompute Table 1. It writes:

```text
runs/paper/
├── figures/       # Five manuscript figures and one extra diagnostic panel
├── table-1.csv    # Classification accuracies and median ratios
└── table-1.tex    # The same table as a LaTeX fragment
```

For later runs, use `.venv/bin/python reproduce.py` again. To choose another
output folder, add `--output-dir PATH`.

On Windows, create the environment with `py -3.14 -m venv .venv` and use
`.venv\Scripts\python.exe` in place of `.venv/bin/python`.

## Running the experiment

To generate the data and recompute all 1,770 pairs:

```sh
.venv/bin/python reproduce.py --recompute runs/fresh --output-dir runs/fresh-paper
```

The new numerical results go in `runs/fresh/output/`; the figures and table go
in `runs/fresh-paper/`. Choose a fresh `--recompute` directory. The included
snapshot is preserved.

Numerical computation took about 80 seconds on the tested Mac arm64 system.
Installation and figure generation take additional time, and runtime varies
across machines. The experiment uses the CPU; no GPU or dataset download is
needed.

## Paper results

After the default reproduction command, the following files are in
`runs/paper/`:

| Paper result | Output file |
|---|---|
| Figure 4: sampled curves | `figures/planar-c2-samples.png` |
| Figure 5: three actions on one curve | `figures/planar-c2-actions.png` |
| Figure 6: comparison matrices | `figures/planar-c2-distance-matrices.png` |
| Figure 7: classical MDS | `figures/planar-c2-mds.png` |
| Figure 8: dendrograms | `figures/planar-c2-dendrograms.png` |
| Table 1: classification accuracies and ratios | `table-1.csv`, `table-1.tex` |

An additional summary panel is saved as `figures/planar-c2-results.png`.
The [reproduction guide](REPRODUCING.md#paper-outputs-and-builders) identifies
the builders and input files for each result.

## Data and code

Each curve has 24 uniformly weighted points. The three actions are reflections
about the two coordinate axes and central symmetry. Coordinates, distance
matrices, action permutations, and saved results are included under
`experiments/planar-c2/output/`.

```text
reproduce.py              # Main command for reproducing the paper results
experiments/planar-c2/     # Solvers, data generation, saved results, and tests
figures/planar-c2/         # Figure builders and reference figures
```

See the [data descriptions](REPRODUCING.md#distributed-numerical-snapshot) for
the contents of each saved file and the [experiment README](experiments/planar-c2/README.md)
for solver settings and individual driver commands.

The computed GW values are feasible upper bounds from nonconvex optimization.
Reproducing these results does not establish global optimality.

## Checking the code

```sh
.venv/bin/python reproduce.py --check
```

This runs the solver controls and the 49 unit and integration tests. The
[verification record](VERIFICATION.json) also documents the complete fresh
run: all 23 scientific arrays, Table 1, and six figure pixel arrays matched the
saved results in the recorded environment. Expected values and comparison
tolerances are described in [REPRODUCING.md](REPRODUCING.md).

## Version and citation

The numerical snapshot is fixed at [v1.0.1](https://github.com/tnghianguyen/g-equivariant-gw-experiments/tree/v1.0.1).
Its provenance is recorded in [PUBLICATION.json](PUBLICATION.json), and
[CITATION.cff](CITATION.cff) contains the citation metadata. Documentation on
`main` may be updated while the tagged snapshot remains unchanged.

[RELEASE.md](RELEASE.md) records the snapshot notes and the decisions remaining
before public release.
