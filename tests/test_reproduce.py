"""Run-directory safety and CLI integration."""

import json
from pathlib import Path

import pytest

from planar_c2 import reproduce


def test_recompute_runs_package_without_copying_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "fresh-run"
    commands = []

    def fake_run(command, environment):
        commands.append(command)
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        (output / "results.json").write_text(json.dumps({
            "solver": {"formulation": "averaged_cost", "optimization_domain": "all_couplings", "final_averaging": False},
            "dataset": {"number_of_action_samples": 60}, "computed_pair_count": 1770, "total_pair_count": 1770,
        }))

    monkeypatch.setattr(reproduce, "run", fake_run)
    assert reproduce.recompute(destination, {}) == destination / "output"
    assert commands == [["-m", "planar_c2.experiment", "--output", destination / "output"]]
    assert list(destination.iterdir()) == [destination / "output"]
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        reproduce.recompute(destination, {})


def test_recompute_cannot_write_into_saved_data():
    with pytest.raises(ValueError, match="outside the distributed data"):
        reproduce.recompute(reproduce.DATA / "new-run", {})
