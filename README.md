# The G-Equivariant Gromov-Wasserstein distance

Numerical code and data accompanying [the paper](https://arxiv.org/abs/2612.13644) by
**Facundo Mémoli, Tom Needham, and Trung Nghia Nguyen**.

The experiment compares twenty planar curves, each equipped with three
specified $C_2$-actions. The resulting sixty spaces give 1,770 pairwise
comparisons. This repository includes the synthetic data, numerical results,
and scripts for Table 1 and Figures 4–8 of the manuscript.

**Status:** private while the manuscript is in preparation.

[Getting started](#getting-started) · [Running the experiment](#running-the-experiment) · [Paper results](#paper-results) · [Code layout](#code-layout)

## Getting started

Use **Python 3.14.4**, the version used for the reference run. Dependencies are
fixed in [requirements-lock.txt](requirements-lock.txt).

With access to this private repository, run:

```sh
git clone https://github.com/ndag/G-equiv-GW-numerics.git
cd G-equiv-GW-numerics
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python reproduce.py
```

The last command uses the included numerical results to regenerate the figures
and recompute Table 1. It writes:

```text
runs/paper/
├── figures/       # Five manuscript figures and one additional summary panel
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

The numerical results go in `runs/fresh/output/`; the figures and table go in
`runs/fresh-paper/`. Choose a fresh `--recompute` directory. The included data
are preserved.

The reference numerical run took about 80 seconds on a Mac arm64 system.
Installation and figure generation take additional time, and runtime varies
across machines. No GPU or dataset download is needed.

## Paper results

After the default command, these files are in `runs/paper/`:

| Paper result | Output file |
|---|---|
| Figure 4: sampled curves | `figures/planar-c2-samples.png` |
| Figure 5: three actions on one curve | `figures/planar-c2-actions.png` |
| Figure 6: comparison matrices | `figures/planar-c2-distance-matrices.png` |
| Figure 7: classical MDS | `figures/planar-c2-mds.png` |
| Figure 8: dendrograms | `figures/planar-c2-dendrograms.png` |
| Table 1: classification accuracies and ratios | `table-1.csv`, `table-1.tex` |

An additional summary panel is saved as `figures/planar-c2-results.png`.
The [reproduction guide](docs/reproducing.md#paper-outputs-and-builders)
identifies the builders and inputs for each result.

## Code layout

```text
planar_c2/            # Experiment, solvers, statistics, and plotting code
  plotting/          # Figure builders
tests/                # Unit and integration tests
data/planar-c2/       # Saved numerical inputs and results
figures/planar-c2/    # Reference images
docs/                 # Reproduction details and validation records
runs/                 # New results; excluded from Git
reproduce.py          # Main command
requirements-lock.txt
```

Each curve has 24 uniformly weighted points. Its three actions are reflections
about the coordinate axes and central symmetry. See the
[data descriptions](docs/reproducing.md#distributed-numerical-snapshot) and
[code guide](docs/code.md) for file contents and module responsibilities.

The computed GW values are feasible upper bounds from nonconvex optimization.
Reproducing them does not establish global optimality.

## Checking the code

```sh
.venv/bin/python reproduce.py --check
```

This validates the saved data, runs small solver controls, and runs the test
suite. [Validation](docs/validation.md) records the completed checks.
[Reproduction details](docs/reproducing.md) give expected values and comparison
tolerances.

## Version and citation

The paper uses [v1.0.0](https://github.com/ndag/G-equiv-GW-numerics/tree/v1.0.0),
which includes the code, saved numerical data, reference figures, and reproduction
instructions in the layout above.

[CITATION.cff](CITATION.cff) contains citation metadata. The
[provenance record](docs/provenance.json) identifies the original numerical run;
its source hashes remain unchanged inside the saved results. See the
[version notes](docs/releases.md) and [validation](docs/validation.md) for details.
