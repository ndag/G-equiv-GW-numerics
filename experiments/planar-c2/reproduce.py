#!/usr/bin/env python3
"""Validate saved numerical inputs and regenerate the six manuscript figures.

All default locations are resolved from this file, independently of the current
working directory. Use --smoke for a small solver check, or --recompute DIR for
a fresh complete computation. Saved numerical inputs are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent.parent
FIGURE_NAMES = (
    "planar-c2-actions.png", "planar-c2-samples.png",
    "planar-c2-distance-matrices.png", "planar-c2-results.png",
    "planar-c2-mds.png", "planar-c2-dendrograms.png",
)
CANONICAL_ARTIFACTS = (
    "objects.csv", "dataset.npz", "distance-matrices.npz",
    "lower-bound-distance-matrices.npz", "results.json", "couplings.npz",
    "pair-results.csv", "classification-predictions.csv", "certification-results.json",
    "CERTIFICATION_REPORT.md",
)


def require_canonical_output(output: Path) -> None:
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    solver = payload.get("solver", {})
    if (solver.get("formulation") != "averaged_cost"
            or solver.get("optimization_domain") != "all_couplings"
            or solver.get("final_averaging") is not False):
        raise ValueError("Expected the canonical averaged-cost experiment optimized over all couplings")
    expected = payload["dataset"]["number_of_action_samples"]
    pairs = expected * (expected - 1) // 2
    if payload.get("computed_pair_count") != pairs or payload.get("total_pair_count") != pairs:
        raise ValueError("The canonical snapshot is not a complete all-pairs computation")


def write_saved_manifest() -> int:
    """Refresh the checked-in hashes after deliberately replacing the snapshot."""
    require_canonical_output(HERE / "output")
    files = {}
    for name in CANONICAL_ARTIFACTS:
        path = HERE / "output" / name
        data = path.read_bytes()
        files[f"output/{name}"] = {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {"algorithm": "SHA256",
                "description": "Canonical planar C2 run: Haar-averaged cost optimized over all ordinary uniform couplings; raw output plans are retained.",
                "formulation": "averaged_cost", "optimization_domain": "all_couplings", "final_averaging": False,
                "files": files}
    (HERE / "saved-artifacts.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return len(files)


def verify_saved_artifacts() -> int:
    manifest = json.loads((HERE / "saved-artifacts.json").read_text(encoding="utf-8"))
    if (manifest.get("formulation") != "averaged_cost"
            or manifest.get("optimization_domain") != "all_couplings"
            or manifest.get("final_averaging") is not False):
        raise ValueError("Saved manifest does not describe the canonical all-couplings averaged-cost run")
    expected_files = {f"output/{name}" for name in CANONICAL_ARTIFACTS}
    if set(manifest["files"]) != expected_files:
        raise ValueError("Saved manifest does not contain exactly the canonical numerical artifacts")
    for name, expected in manifest["files"].items():
        relative = Path(name)
        if not relative.parts or relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "output":
            raise ValueError(f"Invalid relative artifact path: {name}")
        path = HERE / relative
        data = path.read_bytes()
        if len(data) != expected["size_bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Saved numerical artifact differs from the distributed snapshot: {name}")
    require_canonical_output(HERE / "output")
    return len(manifest["files"])


def run(command: list[str], environment: dict[str, str], cwd: Path) -> None:
    subprocess.run([sys.executable, "-B", *command], cwd=cwd, env=environment, check=True)


def smoke_check() -> dict[str, float | str]:
    import numpy as np
    from planar_curve_experiment import Config, make_curve_space, validate_curve
    from c2_action_shapes import solve_ordinary_gw
    from averaged_cost_solver import solve_averaged_c2_gw

    config = Config(curves_per_type=2, points_per_curve=16, seed=31,
                    max_iterations=35, random_restarts=3, bootstrap_repetitions=100)
    curve = make_curve_space(0, "ellipse", np.random.default_rng(12), 16)
    if max(validate_curve(curve).values()) > 1e-12:
        raise ValueError("The generated smoke-test curve has invalid actions.")
    solver_config = config.solver()
    action_x, action_y = curve.actions["reflect-x"], curve.actions["reflect-y"]
    ordinary, _ = solve_ordinary_gw(curve.distance, curve.distance, solver_config)
    identical, _ = solve_averaged_c2_gw(curve.distance, curve.distance, action_x, action_x, solver_config)
    different, diagnostics = solve_averaged_c2_gw(
        curve.distance, curve.distance, action_x, action_y, solver_config)
    if ordinary > 1e-8 or identical > 1e-8 or different < 1e-3:
        raise ValueError("The solver smoke-test control distances failed.")
    coupling = diagnostics["coupling"]
    if (np.min(coupling) < -1e-12 or np.max(np.abs(coupling.sum(axis=0) - 1 / 16)) > 1e-10
            or np.max(np.abs(coupling.sum(axis=1) - 1 / 16)) > 1e-10
            or diagnostics["objective_recomputation_residual"] > 1e-10):
        raise ValueError("A smoke-test raw coupling failed marginal or objective checks.")
    return {"status": "passed", "same_carrier_ordinary_gw": ordinary,
            "identical_action_c2_gw": identical, "different_action_c2_gw": different,
            "formulation": "averaged_cost", "optimization_domain": "all_couplings"}


def recompute(destination: Path, environment: dict[str, str]) -> Path:
    destination = destination.expanduser().resolve()
    if destination == HERE or destination.is_relative_to(HERE):
        raise ValueError("Choose a fresh run directory outside the distributed experiment bundle.")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing run directory: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    # Keep source and output together for the figure builders' documented API.
    for path in sorted(HERE.glob("*.py")):
        shutil.copy2(path, destination / path.name)
    for name in ("README.md", "requirements.txt", ".python-version"):
        shutil.copy2(HERE / name, destination / name)
    output = destination / "output"
    run([str(destination / "averaged_cost_experiment.py"), "--output", str(output)], environment, destination)
    require_canonical_output(output)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Validate saved inputs and run a small solver check; do not redraw figures.")
    mode.add_argument("--recompute", type=Path, metavar="NEW_DIRECTORY", help="Recompute the full experiment in a new directory before plotting.")
    mode.add_argument("--write-manifest", action="store_true", help="Record hashes after deliberately replacing the bundled canonical output; do not run or plot.")
    parser.add_argument("--figure-dir", type=Path, default=REPOSITORY / "figures" / "planar-c2",
                        help="Figure destination; defaults to the repository's manuscript figure directory.")
    arguments = parser.parse_args()
    if arguments.write_manifest:
        print(f"Recorded hashes for {write_saved_manifest()} canonical numerical artifacts.")
        return
    checked = verify_saved_artifacts()
    print(f"Validated {checked} saved numerical artifacts.", flush=True)
    with tempfile.TemporaryDirectory(prefix="planar-c2-matplotlib-") as cache:
        environment = dict(os.environ, MPLCONFIGDIR=cache, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
        if arguments.smoke:
            # Imports in this process use the same temporary plotting cache.
            os.environ.update(MPLCONFIGDIR=cache, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
            print(json.dumps(smoke_check(), indent=2))
            verify_saved_artifacts()
            return
        experiment = recompute(arguments.recompute, environment) if arguments.recompute else HERE
        figures = arguments.figure_dir.expanduser().resolve()
        if figures == HERE / "output" or figures.is_relative_to(HERE / "output"):
            parser.error("The figure destination must be outside the saved numerical snapshot.")
        for name in ("make_figure.py", "make_samples.py", "make_results.py"):
            builder = REPOSITORY / "figures" / "planar-c2" / name
            run([str(builder), "--experiment-dir", str(experiment), "--output", str(figures),
                 "--overwrite"], environment, REPOSITORY)
        missing = [name for name in FIGURE_NAMES if not (figures / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Figure generation did not produce: {', '.join(missing)}")
        verify_saved_artifacts()
        print(f"Regenerated {len(FIGURE_NAMES)} manuscript figures; saved numerical inputs remain unchanged.")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
