#!/usr/bin/env python3
"""Reproduce the paper figures and Table 1, or check the experiment code.

Relative paths supplied on the command line are relative to this repository.
The distributed numerical snapshot is never overwritten.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "experiments" / "planar-c2"


def repository_path(path: Path) -> Path:
    path = path.expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def run(arguments: list[str | Path]) -> None:
    with tempfile.TemporaryDirectory(prefix="planar-c2-reproduction-") as cache:
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", MPLCONFIGDIR=cache)
        subprocess.run(
            [sys.executable, "-B", *map(str, arguments)],
            cwd=ROOT, env=environment, check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Run the solver smoke check and existing tests.")
    mode.add_argument("--recompute", type=Path, metavar="NEW_DIR", help="Recompute all pairs in a new directory before exporting figures and Table 1.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "paper", help="Figure and table destination; defaults to runs/paper.")
    arguments = parser.parse_args()

    if arguments.check:
        run([EXPERIMENT / "reproduce.py", "--smoke"])
        run(["-m", "pytest", EXPERIMENT])
        return

    output = repository_path(arguments.output_dir)
    source = EXPERIMENT / "output"
    command: list[str | Path] = [EXPERIMENT / "reproduce.py", "--figure-dir", output / "figures"]
    if arguments.recompute is not None:
        destination = repository_path(arguments.recompute)
        source = destination / "output"
        command.extend(["--recompute", destination])
    for protected in (EXPERIMENT / "output", source):
        protected = protected.resolve()
        if output == protected or output.is_relative_to(protected):
            parser.error("The export destination must be outside the numerical snapshot.")

    run(command)
    run([EXPERIMENT / "export_paper_table.py", "--input-dir", source, "--output-dir", output])
    print(f"Paper figures and Table 1 written to {output}")


if __name__ == "__main__":
    main()
