from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import averaged_cost_experiment as experiment
import averaged_cost_solver
import c2_action_shapes
import planar_curve_experiment
import reproduce


def test_small_pipeline_uses_only_raw_all_couplings_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("A retired invariant solver or final coupling average was called")

    for name in ("solve_c2_gw", "_c2_oracle", "invariant_vertex", "lift_reduced_coupling", "_signature_invariant_start"):
        monkeypatch.setattr(c2_action_shapes, name, forbidden)
    monkeypatch.setattr(planar_curve_experiment, "solve_c2_gw", forbidden)
    monkeypatch.setattr(averaged_cost_solver, "average_coupling", forbidden)
    destination = tmp_path / "new-output"
    config = planar_curve_experiment.Config(curves_per_type=2, points_per_curve=16,
                                           max_iterations=3, random_restarts=0, seed=83)
    results = experiment.run_experiment(destination, config)
    assert results["computed_pair_count"] == results["total_pair_count"] == 276
    assert results["solver"]["formulation"] == "averaged_cost"
    assert results["solver"]["optimization_domain"] == "all_couplings"
    assert results["solver"]["final_averaging"] is False
    assert results["solver"]["number_of_starts"] == 2
    assert set(results["classification"]) == set(experiment.METHOD_KEYS)
    assert set(results["median_lower_over_upper"]) == set(experiment.LOWER_BOUND_KEYS)
    for values in results["classification"].values():
        assert set(values) == {"same_curve_excluded_accuracy", "same_family_excluded_accuracy",
                               "same_curve_excluded_predictions", "same_family_excluded_predictions"}
        assert len(values["same_curve_excluded_predictions"]) == 24
        assert len(values["same_family_excluded_predictions"]) == 24
    with np.load(destination / "distance-matrices.npz") as distance, np.load(destination / "lower-bound-distance-matrices.npz") as lower:
        assert set(distance.files) == {"ordinary_gw", "c2_gw"}
        assert set(lower.files) == set(experiment.METHOD_KEYS)
        assert np.array_equal(distance["c2_gw"], lower["c2_gw"])
        with np.load(destination / "couplings.npz") as plans:
            pairs = plans["pair_indices"]
            assert plans["raw_couplings"].shape == (276, 16, 16)
            assert len({tuple(pair) for pair in pairs}) == 276
            assert np.max(np.abs(plans["raw_couplings"].sum(axis=1) - 1 / 16)) < 1e-12
            assert np.max(np.abs(plans["raw_couplings"].sum(axis=2) - 1 / 16)) < 1e-12
            assert np.allclose(4 * distance["c2_gw"][pairs[:, 0], pairs[:, 1]] ** 2,
                               plans["objective"], atol=1e-12, rtol=0)
    with (destination / "pair-results.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 276
    assert max(float(row["independent_objective_residual"]) for row in rows) < 1e-12
    assert max(float(row["raw_equivariance_residual"]) for row in rows) > 1e-3
    assert not (destination / "averaged-cost-gw").exists()
    assert (destination / "certification-results.json").is_file()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        experiment.run_experiment(destination, config)


def make_manifest_fixture(path: Path) -> None:
    output = path / "output"
    output.mkdir()
    for name in reproduce.CANONICAL_ARTIFACTS:
        (output / name).write_bytes(b"fixture\n")
    (output / "results.json").write_text(json.dumps({
        "solver": {"formulation": "averaged_cost", "optimization_domain": "all_couplings", "final_averaging": False},
        "dataset": {"number_of_action_samples": 3}, "computed_pair_count": 3, "total_pair_count": 3,
    }))


def test_snapshot_hashes_are_canonical_and_detect_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_manifest_fixture(tmp_path)
    monkeypatch.setattr(reproduce, "HERE", tmp_path)
    assert reproduce.write_saved_manifest() == len(reproduce.CANONICAL_ARTIFACTS)
    assert reproduce.verify_saved_artifacts() == len(reproduce.CANONICAL_ARTIFACTS)
    (tmp_path / "output" / "dataset.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the distributed snapshot"):
        reproduce.verify_saved_artifacts()


def test_snapshot_rejects_legacy_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "saved-artifacts.json").write_text(json.dumps({"files": {}}))
    monkeypatch.setattr(reproduce, "HERE", tmp_path)
    with pytest.raises(ValueError, match="canonical"):
        reproduce.verify_saved_artifacts()


def test_recompute_invokes_one_standalone_numerical_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "fresh-run"
    commands = []

    def fake_run(command: list[str], environment: dict[str, str], cwd: Path) -> None:
        commands.append(command)
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        (output / "results.json").write_text(json.dumps({
            "solver": {"formulation": "averaged_cost", "optimization_domain": "all_couplings", "final_averaging": False},
            "dataset": {"number_of_action_samples": 60}, "computed_pair_count": 1770, "total_pair_count": 1770,
        }))

    monkeypatch.setattr(reproduce, "run", fake_run)
    assert reproduce.recompute(destination, {}) == destination
    assert len(commands) == 1
    assert Path(commands[0][0]).name == "averaged_cost_experiment.py"
    assert commands[0][1:] == ["--output", str(destination / "output")]
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        reproduce.recompute(destination, {})
