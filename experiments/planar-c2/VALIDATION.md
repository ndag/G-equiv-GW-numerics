# Validation of the averaged-cost experiment

- Computed all 1,770 pairs on the original 20 curves and 60 spaces.
- Blocked every legacy invariant-start, invariant-assignment and projection helper during the full numerical run; no blocked call occurred.
- Checked each raw coupling against a literal four-index Haar-averaged cost. Maximum objective discrepancy was 5.28e-15; marginal residuals were zero.
- Dataset arrays and all five lower-bound matrices match the prior experiment exactly.
- All 49 unit and integration tests passed.
- Copied the project to a directory with spaces and ran the documented full reproduction command from an unrelated working directory. All 23 scientific arrays, summaries and six PNG pixel arrays matched. The ten distributed artifacts were unchanged.
- Import and filesystem audit guards confirmed the relocated run did not read the original manuscript or archived experiment.

The experiment remains nonconvex. The saved GW values are feasible upper bounds; the validation does not assert global optimality.

Run the documented checks from the repository root:

    .venv/bin/python experiments/planar-c2/reproduce.py --smoke
    .venv/bin/python -m pytest experiments/planar-c2
    .venv/bin/python experiments/planar-c2/reproduce.py --recompute runs/fresh --figure-dir runs/fresh-figures
