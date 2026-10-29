# Reproduction details

## Distributed numerical snapshot

The complete synthetic dataset is included in `data/planar-c2/`; no download is
needed. The configuration is recorded in `results.json`: seed 20260828, five
curves per family, 24 points per curve, twelve initial couplings, at most
45 Frank–Wolfe iterations per start, gap tolerance 1e-10, and step tolerance
1e-14. Initialization does not depend on the selected action. The equivariant
solver minimizes the averaged cost over ordinary couplings and retains the raw
output coupling.

| File under `data/planar-c2/` | Contents |
|---|---|
| `objects.csv` | Order and labels of the sixty spaces, including curve identity and action |
| `dataset.npz` | Coordinates, distance matrices, action permutations, and object order |
| `distance-matrices.npz` | Standard GW and C2-Equivariant GW feasible upper bounds |
| `lower-bound-distance-matrices.npz` | The two GW matrices and all five lower bounds |
| `couplings.npz` | Pair indices, raw couplings, actions, objective values, gaps, and timings |
| `pair-results.csv` | Pairwise solver diagnostics and independent objective and marginal checks |
| `results.json` | Configuration, predictions, statistics, source hashes, environment, and timings |
| `classification-predictions.csv` | Predictions for each method and exclusion protocol |
| `certification-results.json` | Calculations using intervals between lower and upper bounds |
| `CERTIFICATION_REPORT.md` | Report of the interval and classification calculations |

`manifest.json` records the sizes and hashes of these ten files. The default
reproduction command checks them before generating outputs. Source hashes
inside `results.json` identify the original numerical run. They retain the
original filenames, even though the source files have since been reorganized.
Do not replace those hashes with hashes of the current implementation.

## Expected paper results

Standard GW and each of the three C2 lower bounds have classification accuracy
33.3% under both exclusion protocols. The two C2 x C2 lower bounds and
C2-Equivariant GW have accuracy 100%. Each query has nineteen eligible references
per label after excluding the same curve, or fifteen after excluding its family.
Exact ties use the recorded action order.

The five median lower/upper ratios, in FLB-C2, SLB-C2, TLB-C2, SLB-C2xC2,
TLB-C2xC2 order, round to 0.250, 0.293, 0.341, 0.815, and 0.885. The table exporter
recomputes these values and the classification results from the matrices, then
checks them against `results.json`. The MDS percentages range from 79.7% to
84.5% and measure positive inertia, as defined in the manuscript.

## Paper outputs and builders

Run the root command in [README.md](../README.md#getting-started) to produce
all outputs. Builders are Python modules under `planar_c2.plotting`.

| Manuscript result | File in `runs/paper/` | Builder module and inputs |
|---|---|---|
| Figure 4: sampled curves | `figures/planar-c2-samples.png` | `make_samples`; `dataset.npz`, `objects.csv` |
| Figure 5: three actions | `figures/planar-c2-actions.png` | `make_figure`; `results.json`, `objects.csv`, and the curve generator |
| Figure 6: comparison matrices | `figures/planar-c2-distance-matrices.png` | `make_results`; saved matrices and labels |
| Figure 7: classical MDS | `figures/planar-c2-mds.png` | `make_results`; saved matrices and labels |
| Figure 8: dendrograms | `figures/planar-c2-dendrograms.png` | `make_results`; saved matrices and labels |
| Table 1: classification and ratios | `table-1.csv`, `table-1.tex` | `planar_c2.table`; saved matrices and labels |
| Additional summary panel | `figures/planar-c2-results.png` | `make_results`; saved matrices and labels |

The comparison figures and table use both matrix archives, `objects.csv`, and
`results.json`. Figure 5 regenerates the first ellipse from the saved
configuration using `planar_c2.curves` and checks it against the saved records.
Figure numbers refer to the current manuscript; filenames remain useful if the
manuscript is renumbered.

To run a builder separately, use these commands from the repository root:

```sh
.venv/bin/python -m planar_c2.plotting.make_samples --input-dir data/planar-c2 --output runs/figures
.venv/bin/python -m planar_c2.plotting.make_figure --input-dir data/planar-c2 --output runs/figures
.venv/bin/python -m planar_c2.plotting.make_results --input-dir data/planar-c2 --output runs/figures
.venv/bin/python -m planar_c2.table --input-dir data/planar-c2 --output-dir runs/table
```

Add `--overwrite` to a figure command when replacing existing images. For a
fresh numerical run, substitute its output directory for `data/planar-c2`.
Builders read numerical inputs directly and do not require a copied source tree.

## Fresh computations

The complete command generates the data, computes standard and equivariant GW,
computes all five lower bounds, evaluates classification, and writes the interval
reports before generating figures and Table 1:

```sh
.venv/bin/python reproduce.py --recompute runs/fresh --output-dir runs/fresh-paper
```

To compute only the numerical results:

```sh
.venv/bin/python -m planar_c2.experiment --output runs/numerical/output
```

The output directory must not exist. New results belong under `runs/`, which is
excluded from Git. The root command resolves relative output paths against the
repository directory and also works when invoked by its absolute path from
another working directory. Run the individual module commands from the
repository root.

## Checking a reproduction

The default command validates saved file hashes and regenerates the figures and
table. `--check` additionally runs solver controls and the test suite.
`--recompute` generates the synthetic data and computes all 1,770 pairs again.
Completed checks are recorded in [validation.md](validation.md).

Saved artifact hashes must agree exactly. For a fresh run, compare the dataset
arrays, all seven scientific matrices, raw couplings, predictions, table values,
and MDS percentages. Use absolute and relative tolerances of 1e-10 in the matched
recorded environment. Timings, timestamps, and image metadata are excluded from
numerical comparisons.

Reference image pixels matched in the recorded environment. PNG bytes can differ
because of metadata; fonts and rendering can also vary across platforms.
Numerical libraries, assignment ties, or hardware can alter the trajectory of a
nonconvex solver. Record numerical discrepancies rather than treating a matching
random seed as proof of an identical optimum.

## Versions

The original [v1.0.1 package](https://github.com/tnghianguyen/g-equivariant-gw-experiments/tree/v1.0.1)
retains its original paths and files. Its
[verification record](verification-v1.0.1.json) describes that version. Current
validation is recorded separately. The data under `data/planar-c2/` are the same
numerical artifacts, with the original source hashes intact.

Retain the version cited by a submitted paper. Any later numerical revision
should have its own commit, tag, manifest, and validation record.
