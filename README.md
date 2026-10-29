# Reproducing the planar C2 experiment

Companion package for **The G-Equivariant Gromov-Wasserstein distance**, by
**Facundo Mémoli, Tom Needham, and Trung Nghia Nguyen**.

This package reproduces Table 1 and Figures 4–8 of the manuscript: twenty planar
curves, three C2 actions per curve, sixty spaces, and all 1,770 unordered pairs.
The repository is private while the manuscript is in preparation. Version
`v1.0.1` identifies the frozen reproduction snapshot; it is not a public release.

## Setup

The tested interpreter is **Python 3.14.4**. From this directory:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

On Windows, use `py -3.14 -m venv .venv` and replace `.venv/bin/python` in the
commands below with `.venv\Scripts\python.exe`. The complete tested package
versions are in `requirements-lock.txt`; the five direct dependencies remain
listed in `experiments/planar-c2/requirements.txt`. No GPU or external dataset
is required.

## Reproduce the saved paper results

```sh
.venv/bin/python reproduce.py
```

This verifies the saved data, regenerates all six distributed figures, and
recomputes Table 1 from the distance matrices. Outputs are written under
`runs/paper/`: figures in `figures/`, and `table-1.csv` and `table-1.tex`.
The saved numerical snapshot is never overwritten. Relative paths are resolved
from this repository, so the command also works from another working directory.
Use `--output-dir PATH` to choose another destination.

## Check the implementation

```sh
.venv/bin/python reproduce.py --check
```

This runs the small solver controls and the unit and integration tests. The
controls check zero distance for identical spaces/actions, a positive value for
distinct actions on the same curve, coupling marginals, and objective evaluation.
See `VERIFICATION.json` for the checks actually completed on this snapshot.

## Recompute the experiment

```sh
.venv/bin/python reproduce.py --recompute runs/fresh --output-dir runs/fresh-paper
```

Choose a fresh `--recompute` directory. This generates the synthetic data,
computes the GW values and five lower bounds, performs classification, and
recreates the figures and table from that new run. The original computation
recorded about 82 seconds for numerical work on its Mac arm64 environment;
runtime depends on the machine. Figure generation and installation add time.

## Map from the manuscript to the files

| Manuscript result | Generated file in `runs/paper/` | Main builder and saved input |
|---|---|---|
| Figure 4: sampled curves | `figures/planar-c2-samples.png` | `figures/planar-c2/make_samples.py`; `dataset.npz` |
| Figure 5: three actions | `figures/planar-c2-actions.png` | `figures/planar-c2/make_figure.py`; `dataset.npz` |
| Figure 6: comparison matrices | `figures/planar-c2-distance-matrices.png` | `figures/planar-c2/make_results.py`; `lower-bound-distance-matrices.npz` |
| Figure 7: classical MDS | `figures/planar-c2-mds.png` | `make_results.py`; same matrices |
| Figure 8: dendrograms | `figures/planar-c2-dendrograms.png` | `make_results.py`; same matrices |
| Table 1: classification and ratios | `table-1.csv`, `table-1.tex` | `experiments/planar-c2/export_paper_table.py`; same matrices and `objects.csv` |
| Extra diagnostic panel, not a manuscript figure | `figures/planar-c2-results.png` | `make_results.py`; saved results and matrices |

All saved numerical inputs in this table are under
`experiments/planar-c2/output/`. Figure numbers refer to the current manuscript;
filenames identify the results if the manuscript is renumbered.

## Contents and provenance

- `experiments/planar-c2/`: methods, data generation, drivers, tests, and the
  complete saved numerical snapshot.
- `figures/planar-c2/`: the three builders and six reference figures.
- `REPRODUCING.md`: data descriptions, expected results, and comparison rules.
- `CITATION.cff`: citation metadata for this package.
- `PUBLICATION.json`: version, access status, and source provenance.
- `VERIFICATION.json`: checks and measured comparisons from preparation.
- `CONTENTS.txt`, `SHA256SUMS`: archive index and file integrity checks.
- `RELEASE.md`: snapshot notes and the remaining public-release steps.

The numerical snapshot was recovered from manuscript commit
`3c3702bb31e99628c98a862c2d3a026fde88cef7`. The solver sources and saved numerical
arrays are unchanged. Two old input-path strings in certification metadata were
made relative, and the certification driver now records filenames. The root
entry point and Table 1 exporter are additions for this compendium. No manuscript
sources or editorial comments are included.

The GW optimizations are nonconvex: the stored GW values are feasible upper
bounds. Reproduction of this run does not establish global optimality. See
`experiments/planar-c2/README.md` for the solver settings and original driver
commands.
