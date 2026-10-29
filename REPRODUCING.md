# Reproduction details

## Distributed numerical snapshot

The complete synthetic dataset is included; no download is needed. The saved
configuration is authoritative in `experiments/planar-c2/output/results.json`:
seed 20260828, five curves per family, 24 points per curve, twelve initial
couplings, at most 45 Frank-Wolfe iterations per start, gap tolerance 1e-10,
and step tolerance 1e-14. Initialization does not depend on the selected action.
The equivariant computation uses the averaged cost over all ordinary couplings
and keeps the raw output coupling.

| File under `experiments/planar-c2/output/` | Contents |
|---|---|
| `objects.csv` | Order and labels of the sixty spaces, including curve identity and action |
| `dataset.npz` | Coordinates, distance matrices, action permutations, and object order |
| `distance-matrices.npz` | Ordinary GW and C2-Equivariant GW feasible upper bounds |
| `lower-bound-distance-matrices.npz` | The two GW matrices and all five lower bounds |
| `couplings.npz` | Pair indices, raw couplings, actions, objective values, gaps, and timings |
| `pair-results.csv` | Pairwise numerical diagnostics and independent objective/marginal checks |
| `results.json` | Full configuration, predictions, aggregate statistics, source hashes, environment, and timings |
| `classification-predictions.csv` | Saved predictions for each method and exclusion protocol |
| `certification-results.json` | Interval and classification certificate calculations |
| `CERTIFICATION_REPORT.md` | Human-readable certificate report |

`saved-artifacts.json` contains hashes for all ten files. Source hashes in the
saved `results.json` identify the solver sources used in the original numerical
run; `SHA256SUMS` identifies the files in the current reproduction package.
Do not refresh a manifest merely to suppress a failed integrity check.

## Expected paper results

Ordinary GW and each of the three C2 lower bounds have classification accuracy
33.3% under both exclusion protocols. The two C2 x C2 lower bounds and
C2-Equivariant GW have accuracy 100%. Each query has nineteen eligible references
per label after excluding the same curve, or fifteen after excluding its family.
Exact score ties use the recorded action order.

The five median lower/upper ratios, in FLB-C2, SLB-C2, TLB-C2, SLB-C2xC2,
TLB-C2xC2 order, round to 0.250, 0.293, 0.341, 0.815, and 0.885. The exporter
recomputes the table from the matrices and checks the values against the saved
summary before writing CSV and LaTeX. The MDS percentages range from 79.7% to
84.5% and measure positive inertia, as defined in the manuscript.

## What each verification establishes

The default command regenerates the displays and table from the exact saved
numerical snapshot. The `--check` command tests the implementation, including a
small newly computed experiment. Neither replaces the full `--recompute` run.
The full command regenerates the synthetic data and all 1,770 numerical pairs.
`VERIFICATION.json` distinguishes these checks and records which were completed.

For the saved snapshot, file hashes must agree exactly. The reference figure
pixels were reproduced exactly in the recorded environment; byte-identical PNG
files are not required because metadata can differ. On another platform, fonts
and rendering may also differ. Check the numerical arrays and table values
before judging an image difference.

For a fresh numerical run, compare all dataset arrays, all seven scientific
matrices, predictions, rounded table values, and MDS percentages. Use absolute
and relative tolerances of 1e-10 for floating-point comparisons in the matched
recorded environment; report any discrepancy rather than changing tolerances
silently. Timings, timestamps, absolute machine paths, and PNG metadata are not
scientific regression targets. Different libraries, assignment ties, or hardware
may change a nonconvex solver trajectory; document that change rather than
claiming that a matching seed proves an identical optimum.

## Preserve the snapshot

Recomputation uses a new directory and does not update the distributed data.
Keep any future numerical revision as a distinct commit and tag, with new hashes
and a new verification report. Retain the snapshot cited by a submitted paper.

## Paper outputs and builders

| Manuscript result | Generated file in `runs/paper/` | Main builder and saved input |
|---|---|---|
| Figure 4: sampled curves | `figures/planar-c2-samples.png` | `figures/planar-c2/make_samples.py`; `dataset.npz` |
| Figure 5: three actions | `figures/planar-c2-actions.png` | `figures/planar-c2/make_figure.py`; saved configuration in `results.json`, records in `objects.csv`, and the data generator |
| Figure 6: comparison matrices | `figures/planar-c2-distance-matrices.png` | `figures/planar-c2/make_results.py`; `lower-bound-distance-matrices.npz` |
| Figure 7: classical MDS | `figures/planar-c2-mds.png` | `make_results.py`; same matrices |
| Figure 8: dendrograms | `figures/planar-c2-dendrograms.png` | `make_results.py`; same matrices |
| Table 1: classification and ratios | `table-1.csv`, `table-1.tex` | `experiments/planar-c2/export_paper_table.py`; same matrices and `objects.csv` |
| Extra diagnostic panel, not a manuscript figure | `figures/planar-c2-results.png` | `make_results.py`; saved results and matrices |

All saved numerical inputs in this table are under
`experiments/planar-c2/output/`. The comparison figures and Table 1 use both
`distance-matrices.npz` and `lower-bound-distance-matrices.npz`, together with
`objects.csv` and `results.json` for labels, configuration, and validation.
Figure 5 regenerates its curve from the saved configuration using
`planar_curve_experiment.py`. Figure numbers refer to the current manuscript;
filenames identify the results if the manuscript is renumbered.

