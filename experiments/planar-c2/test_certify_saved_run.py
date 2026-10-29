from __future__ import annotations

import sys
import csv
import json
from pathlib import Path

import numpy as np
import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from certify_saved_run import build_certification, k_smallest_mean, write_report  # noqa: E402


def test_k_smallest_mean_is_monotone_for_entrywise_intervals() -> None:
    lower = np.asarray([0.1, 0.4, 0.2, 0.8])
    exact = np.asarray([0.3, 0.5, 0.25, 0.9])
    upper = np.asarray([0.35, 0.7, 0.4, 1.1])
    assert k_smallest_mean(lower, 3) <= k_smallest_mean(exact, 3)
    assert k_smallest_mean(exact, 3) <= k_smallest_mean(upper, 3)


def write_interval_run(path: Path, *, separated: bool = True) -> None:
    records = []
    for family in ("ellipse", "rounded-rectangle"):
        for variation in range(4):
            base = len(records) // 3
            for action in ("reflect-x", "reflect-y", "half-turn"):
                records.append({"object_id": len(records), "base_id": base,
                                "curve_type": family, "action_class": action})
    n = len(records)
    lower = np.zeros((n, n))
    upper = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            same = records[i]["action_class"] == records[j]["action_class"]
            lower[i, j] = lower[j, i] = 0.1 if same or not separated else 0.8
            upper[i, j] = upper[j, i] = 0.2 if same else 0.9
    np.savez(path / "lower-bound-distance-matrices.npz", tlb_g2=lower, c2_gw=upper)
    np.savez(path / "distance-matrices.npz", ordinary_gw=upper, c2_gw=upper)
    (path / "results.json").write_text(json.dumps({"solver": {"formulation": "averaged_cost",
          "optimization_domain": "all_couplings", "final_averaging": False}}))
    with (path / "objects.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def test_valid_intervals_certify_separated_classes(tmp_path: Path) -> None:
    write_interval_run(tmp_path)
    results = build_certification(tmp_path)
    assert results["pairwise_brackets"]["lower_bound_violation_count"] == 0
    assert results["certificate"]["formulation"] == "averaged_cost"
    for evaluation in results["classification_certificates"].values():
        for protocol in evaluation.values():
            assert protocol["query_count"] == 24
            assert protocol["interval_certified_correct_count"] == 24
            assert protocol["certified_incorrect_count"] == 0


def test_unseparated_intervals_leave_predictions_uncertified(tmp_path: Path) -> None:
    write_interval_run(tmp_path, separated=False)
    results = build_certification(tmp_path)
    for evaluation in results["classification_certificates"].values():
        for protocol in evaluation.values():
            assert protocol["upper_score_classifier_accuracy"] == 1
            assert protocol["interval_certified_prediction_count"] == 0
    write_report(results, tmp_path)
    report = (tmp_path / "CERTIFICATION_REPORT.md").read_text()
    assert "Only the decisions counted as certified" in report
    assert "Thus all classification" not in report


@pytest.mark.parametrize("kind", ("nonfinite", "asymmetric", "negative", "nonzero_diagonal", "lower_violation", "archive_disagreement"))
def test_certification_rejects_invalid_distance_intervals(tmp_path: Path, kind: str) -> None:
    write_interval_run(tmp_path)
    with np.load(tmp_path / "lower-bound-distance-matrices.npz") as archive:
        lower, upper = archive["tlb_g2"].copy(), archive["c2_gw"].copy()
    if kind == "nonfinite":
        upper[0, 1] = upper[1, 0] = np.nan
    elif kind == "asymmetric":
        upper[0, 1] += 0.1
    elif kind == "negative":
        lower[0, 1] = lower[1, 0] = -0.1
    elif kind == "nonzero_diagonal":
        upper[0, 0] = 0.1
    elif kind == "lower_violation":
        lower[0, 1] = lower[1, 0] = upper[0, 1] + 0.1
    elif kind == "archive_disagreement":
        upper[0, 1] = upper[1, 0] = upper[0, 1] + 0.1
    np.savez(tmp_path / "lower-bound-distance-matrices.npz", tlb_g2=lower, c2_gw=upper)
    if kind != "archive_disagreement":
        np.savez(tmp_path / "distance-matrices.npz", ordinary_gw=upper, c2_gw=upper)
    with pytest.raises(ValueError):
        build_certification(tmp_path)


def test_certification_refuses_another_solver_formulation(tmp_path: Path) -> None:
    write_interval_run(tmp_path)
    (tmp_path / "results.json").write_text(json.dumps({"solver": {"formulation": "invariant_coupling"}}))
    with pytest.raises(ValueError, match="canonical averaged-cost"):
        build_certification(tmp_path)
