"""Verify the integrity and completeness of the included numerical data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "planar-c2"
ARTIFACTS = (
    "objects.csv", "dataset.npz", "distance-matrices.npz",
    "lower-bound-distance-matrices.npz", "results.json", "couplings.npz",
    "pair-results.csv", "classification-predictions.csv", "certification-results.json",
    "CERTIFICATION_REPORT.md",
)


def require_complete_output(directory: Path) -> None:
    payload = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    solver = payload.get("solver", {})
    if (solver.get("formulation") != "averaged_cost"
            or solver.get("optimization_domain") != "all_couplings"
            or solver.get("final_averaging") is not False):
        raise ValueError("Expected averaged-cost optimization over all couplings")
    count = payload["dataset"]["number_of_action_samples"]
    pairs = count * (count - 1) // 2
    if payload.get("computed_pair_count") != pairs or payload.get("total_pair_count") != pairs:
        raise ValueError("The snapshot does not contain all pairwise computations")


def verify(directory: Path = DATA) -> int:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("formulation") != "averaged_cost"
            or manifest.get("optimization_domain") != "all_couplings"
            or manifest.get("final_averaging") is not False):
        raise ValueError("The manifest must describe averaged-cost optimization over all couplings")
    if set(manifest["files"]) != set(ARTIFACTS):
        raise ValueError("The manifest must contain exactly the ten numerical artifacts")
    for name, expected in manifest["files"].items():
        data = (directory / name).read_bytes()
        if len(data) != expected["size_bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Saved numerical artifact differs from the distributed snapshot: {name}")
    require_complete_output(directory)
    return len(manifest["files"])
