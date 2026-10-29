"""Reproduce the figures and Table 1, recompute the experiment, or run checks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .snapshot import DATA, ROOT, require_complete_output, verify

FIGURES = (
    "planar-c2-actions.png", "planar-c2-samples.png",
    "planar-c2-distance-matrices.png", "planar-c2-results.png",
    "planar-c2-mds.png", "planar-c2-dendrograms.png",
)


def repository_path(path: Path) -> Path:
    path = path.expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def run(arguments: list[str | Path], environment: dict[str, str]) -> None:
    subprocess.run([sys.executable, "-B", *map(str, arguments)],
                   cwd=ROOT, env=environment, check=True)


def recompute(destination: Path, environment: dict[str, str]) -> Path:
    destination = repository_path(destination)
    if destination.is_relative_to(ROOT / "data") or destination.is_relative_to(ROOT / "planar_c2"):
        raise ValueError("Use a run directory outside the distributed data and source code")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing run directory: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    output = destination / "output"
    run(["-m", "planar_c2.experiment", "--output", output], environment)
    require_complete_output(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check saved data, solver controls, and tests.")
    mode.add_argument("--recompute", type=Path, metavar="NEW_DIR", help="Recompute all pairs in a new directory.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "paper", help="Figure and table destination (default: runs/paper).")
    arguments = parser.parse_args()
    output = repository_path(arguments.output_dir)
    if output.is_relative_to(ROOT / "data"):
        parser.error("The export destination must be outside the distributed data.")
    if arguments.recompute is not None:
        fresh = repository_path(arguments.recompute) / "output"
        if output == fresh or output.is_relative_to(fresh):
            parser.error("The export destination must be outside the fresh numerical results.")

    print(f"Validated {verify()} saved numerical artifacts.", flush=True)
    with tempfile.TemporaryDirectory(prefix="planar-c2-matplotlib-") as cache:
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", MPLCONFIGDIR=cache)
        if arguments.check:
            os.environ.update(MPLCONFIGDIR=cache, MPLBACKEND="Agg")
            from .smoke import smoke_check
            print(json.dumps(smoke_check(), indent=2), flush=True)
            run(["-m", "pytest", ROOT / "tests"], environment)
        else:
            source = recompute(arguments.recompute, environment) if arguments.recompute is not None else DATA
            for builder in ("make_figure", "make_samples", "make_results"):
                run(["-m", f"planar_c2.plotting.{builder}", "--input-dir", source,
                     "--output", output / "figures", "--overwrite"], environment)
            missing = [name for name in FIGURES if not (output / "figures" / name).is_file()]
            if missing:
                raise FileNotFoundError(f"Missing generated figures: {', '.join(missing)}")
            run(["-m", "planar_c2.table", "--input-dir", source, "--output-dir", output], environment)
            print(f"Paper figures and Table 1 written to {output}")
    verify()


if __name__ == "__main__":
    main()
