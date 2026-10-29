"""Checks for damaged or incomplete distributed numerical inputs."""

import hashlib
import json
from pathlib import Path

import pytest

from planar_c2 import snapshot


def make_snapshot(directory: Path) -> None:
    for name in snapshot.ARTIFACTS:
        (directory / name).write_bytes(b"fixture\n")
    (directory / "results.json").write_text(json.dumps({
        "solver": {"formulation": "averaged_cost", "optimization_domain": "all_couplings", "final_averaging": False},
        "dataset": {"number_of_action_samples": 3}, "computed_pair_count": 3, "total_pair_count": 3,
    }))
    files = {}
    for name in snapshot.ARTIFACTS:
        data = (directory / name).read_bytes()
        files[name] = {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (directory / "manifest.json").write_text(json.dumps({
        "formulation": "averaged_cost", "optimization_domain": "all_couplings", "final_averaging": False,
        "files": files,
    }))


def test_snapshot_detects_changed_data(tmp_path: Path) -> None:
    make_snapshot(tmp_path)
    assert snapshot.verify(tmp_path) == len(snapshot.ARTIFACTS)
    (tmp_path / "dataset.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the distributed snapshot"):
        snapshot.verify(tmp_path)


def test_snapshot_rejects_wrong_formulation(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {}}))
    with pytest.raises(ValueError, match="averaged-cost"):
        snapshot.verify(tmp_path)


def test_snapshot_requires_exact_artifact_set(tmp_path: Path) -> None:
    make_snapshot(tmp_path)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"]["../other-file"] = manifest["files"].pop("dataset.npz")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="exactly the ten"):
        snapshot.verify(tmp_path)
