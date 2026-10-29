#!/usr/bin/env python3
"""Compute the planar experiment using the averaged cost on all couplings.

This is the single numerical pipeline: generate the fixed dataset, compute
ordinary GW and averaged-cost C2-GW upper bounds, compute the five exact lower
bounds, and save classification and interval-certification summaries. A run
always creates a fresh directory and never needs a previous experiment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from planar_curve_experiment import (
    ACTION_KEYS, CURVE_TYPES, Config, CurveRecord, CurveSpace, accuracy,
    classical_mds, compute_distance_matrices, leave_curve_type_out_predictions,
    make_dataset, nearest_class_mean_predictions, validate_curve, write_manifest,
)
from lower_bound_experiment import compute_lower_bound_matrices
from certify_saved_run import build_certification, write_report as write_certification_report


HERE = Path(__file__).resolve().parent
LOWER_BOUND_KEYS = ("flb_g", "slb_g", "tlb_g", "slb_g2", "tlb_g2")
METHOD_KEYS = ("ordinary_gw", *LOWER_BOUND_KEYS, "c2_gw")
PAIR_FIELDS = (
    "left", "right", "left_base_id", "right_base_id", "left_curve_type",
    "right_curve_type", "left_action", "right_action", "c2_gw", "objective",
    "fw_gap", "iterations", "restart_spread", "number_of_starts",
    "solver_seconds", "monotonicity_residual", "objective_recomputation_residual",
    "independent_objective_residual", "distance_objective_residual",
    "source_marginal_residual", "target_marginal_residual", "coupling_minimum",
    "raw_equivariance_residual",
)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_digest(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def describe(values: list[float] | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    return {"count": int(array.size), "minimum": float(np.min(array)),
            "median": float(np.median(array)), "mean": float(np.mean(array)),
            "maximum": float(np.max(array))}


def dataset_metadata(bases: list[CurveSpace], records: list[CurveRecord], config: Config) -> dict[str, Any]:
    return {
        "group": "C2", "number_of_latent_curves": len(bases),
        "number_of_action_samples": len(records), "points_per_curve": config.points_per_curve,
        "action_classes": list(ACTION_KEYS), "curve_types": list(CURVE_TYPES),
        "metric": "ambient Euclidean chord distance normalized by diameter",
        "measure": "uniform over equal-arclength quadrant samples and their D2 closure",
    }


def write_dataset(destination: Path, bases: list[CurveSpace], records: list[CurveRecord]) -> None:
    write_manifest(bases, records, destination)
    np.savez_compressed(
        destination / "dataset.npz",
        points=np.stack([base.points for base in bases]),
        distances=np.stack([base.distance for base in bases]),
        actions=np.stack([[base.actions[action] for action in ACTION_KEYS] for base in bases]),
        action_order=np.asarray(ACTION_KEYS),
        object_ids=np.asarray([record.object_id for record in records]),
        base_ids=np.asarray([record.base_id for record in records]),
        curve_families=np.asarray([record.family for record in records]),
        object_actions=np.asarray([record.action for record in records]),
    )


def independent_diagnostics(
    dx: np.ndarray, dy: np.ndarray, sx: np.ndarray, sy: np.ndarray,
    distance: float, information: dict[str, Any], tolerance: float, expected_starts: int,
) -> tuple[dict[str, float], np.ndarray]:
    """Recompute the Haar-averaged objective directly at the raw output plan."""
    coupling = np.asarray(information["coupling"], dtype=float)
    if coupling.shape != (len(dx), len(dy)) or not np.all(np.isfinite(coupling)):
        raise ValueError("Solver returned a coupling with invalid shape or values")
    if not np.isfinite(distance) or distance < 0.0:
        raise ValueError("Solver returned an invalid distance")
    if int(information["number_of_starts"]) != expected_starts:
        raise ValueError("Solver used an unexpected number of ordinary starts")
    source_mass, target_mass = coupling.sum(axis=1), coupling.sum(axis=0)
    constant = float(np.sum(dx**2 * np.outer(source_mass, source_mass))
                     + np.sum(dy**2 * np.outer(target_mass, target_mass)))
    unmoved_cross = float(np.sum((dx @ coupling @ dy.T) * coupling))
    moved_cross = float(np.sum((dx[:, sx] @ coupling @ dy[:, sy].T) * coupling))
    objective = constant - unmoved_cross - moved_cross
    checks = {
        "independent_objective_residual": abs(objective - float(information["objective"])),
        "distance_objective_residual": abs(4.0 * distance**2 - float(information["objective"])),
        "source_marginal_residual": float(np.max(np.abs(source_mass - 1.0 / len(dx)))),
        "target_marginal_residual": float(np.max(np.abs(target_mass - 1.0 / len(dy)))),
        "coupling_minimum": float(np.min(coupling)),
        "raw_equivariance_residual": float(np.max(np.abs(coupling - coupling[np.ix_(sx, sy)]))),
    }
    failed = {key: value for key, value in checks.items()
              if key.endswith("residual") and key != "raw_equivariance_residual" and value > tolerance}
    if checks["coupling_minimum"] < -tolerance:
        failed["coupling_minimum"] = checks["coupling_minimum"]
    if failed:
        raise ValueError(f"Raw averaged-cost coupling failed independent checks: {failed}")
    return checks, coupling.copy()


def evaluate_classification(
    matrices: dict[str, np.ndarray], records: list[CurveRecord], destination: Path,
) -> dict[str, Any]:
    labels = [record.action for record in records]
    base_ids = [record.base_id for record in records]
    results: dict[str, Any] = {}
    rows = [{"object_id": record.object_id, "base_id": record.base_id,
             "curve_type": record.family, "action_class": record.action} for record in records]
    for method in METHOD_KEYS:
        predictions, _ = nearest_class_mean_predictions(matrices[method], labels, base_ids, ACTION_KEYS)
        held_out = leave_curve_type_out_predictions(matrices[method], records)
        predictions, held_out = list(predictions), list(held_out)
        results[method] = {
            "same_curve_excluded_accuracy": accuracy(labels, predictions),
            "same_family_excluded_accuracy": accuracy(labels, held_out),
            "same_curve_excluded_predictions": predictions,
            "same_family_excluded_predictions": held_out,
        }
        for index, row in enumerate(rows):
            row[f"{method}_same_curve_excluded_prediction"] = predictions[index]
            row[f"{method}_same_family_excluded_prediction"] = held_out[index]
    with (destination / "classification-predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return results


def lower_bound_statistics(matrices: dict[str, np.ndarray], tolerance: float) -> dict[str, Any]:
    pair_indices = np.triu_indices(len(matrices["c2_gw"]), k=1)
    upper = matrices["c2_gw"][pair_indices]
    positive = upper > tolerance
    return {
        key: {
            "median_lower_over_upper": float(np.median(matrices[key][pair_indices][positive] / upper[positive])),
            "maximum_lower_bound_violation": float(np.max(np.maximum(matrices[key][pair_indices] - upper, 0.0))),
            "violations_above_tolerance": int(np.sum(matrices[key][pair_indices] > upper + tolerance)),
        } for key in LOWER_BOUND_KEYS
    }


def run_experiment(
    destination: Path, config: Config | None = None, *, verification_tolerance: float = 2e-8,
) -> dict[str, Any]:
    if not np.isfinite(verification_tolerance) or verification_tolerance <= 0:
        raise ValueError("verification_tolerance must be finite and positive")
    config = Config() if config is None else config
    destination = destination.expanduser().resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing destination: {destination}")
    started = time.perf_counter()
    bases, records = make_dataset(config)
    validation = [validate_curve(base) for base in bases]
    destination.mkdir(parents=True, exist_ok=False)
    write_dataset(destination, bases, records)
    results: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "config": asdict(config),
        "solver_config": asdict(config.solver()), "dataset": dataset_metadata(bases, records, config),
        "solver": {"formulation": "averaged_cost", "optimization_domain": "all_couplings",
                   "final_averaging": False, "number_of_starts": 2 + config.random_restarts,
                   "initializations": "row-signature assignment, product, ordinary random permutations",
                   "initializations_depend_on_actions": False, "global_optimality_certified": False},
        "protocol": {"classification_neighbors_per_class": 3, "class_tie_order": list(ACTION_KEYS),
                     "distance_normalization": "one half times square root of Haar-averaged squared distortion",
                     "reported_coupling": "raw ordinary uniform coupling", "computed_pairs_exclude_diagonal": True},
    }
    # The lower-bound driver reads only this configuration and regenerates the
    # same curves. It does not run either nonconvex solver.
    write_json(destination / "results.json", results)
    rows: list[dict[str, Any]] = []
    raw_couplings: list[np.ndarray] = []
    pair_indices: list[tuple[int, int]] = []
    matrix_started = time.perf_counter()
    try:
        with (destination / "pair-results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
            writer.writeheader()

            def record_pair(i: int, j: int, distance: float, info: dict[str, Any]) -> None:
                left, right = records[i], records[j]
                bx, by = bases[left.base_id], bases[right.base_id]
                checks, raw = independent_diagnostics(
                    bx.distance, by.distance, bx.actions[left.action], by.actions[right.action],
                    distance, info, verification_tolerance, 2 + config.random_restarts,
                )
                row: dict[str, Any] = {
                    "left": i, "right": j, "left_base_id": left.base_id, "right_base_id": right.base_id,
                    "left_curve_type": left.family, "right_curve_type": right.family,
                    "left_action": left.action, "right_action": right.action, "c2_gw": float(distance),
                    "solver_seconds": float(info["elapsed_seconds"]), **checks,
                }
                for key in ("objective", "fw_gap", "iterations", "restart_spread", "number_of_starts",
                            "monotonicity_residual", "objective_recomputation_residual"):
                    value = info[key]
                    if not np.isfinite(value):
                        raise ValueError(f"Invalid solver diagnostic {key}")
                    row[key] = int(value) if key in ("iterations", "number_of_starts") else float(value)
                rows.append(row)
                raw_couplings.append(raw)
                pair_indices.append((i, j))
                writer.writerow(row)
                handle.flush()

            ordinary, averaged, diagnostics = compute_distance_matrices(
                bases, records, config.solver(), pair_callback=record_pair,
            )
        expected_count = len(records) * (len(records) - 1) // 2
        expected_pairs = {(i, j) for i in range(len(records)) for j in range(i + 1, len(records))}
        if len(pair_indices) != expected_count or set(pair_indices) != expected_pairs:
            raise ValueError("Solver callback did not record every unordered action pair exactly once")
        np.savez_compressed(destination / "distance-matrices.npz", ordinary_gw=ordinary, c2_gw=averaged)
        np.savez_compressed(destination / "couplings.npz", pair_indices=np.asarray(pair_indices, dtype=int),
                            raw_couplings=np.stack(raw_couplings),
                            source_actions=np.stack([bases[records[i].base_id].actions[records[i].action] for i, _ in pair_indices]),
                            target_actions=np.stack([bases[records[j].base_id].actions[records[j].action] for _, j in pair_indices]),
                            objective=np.asarray([row["objective"] for row in rows]),
                            fw_gap=np.asarray([row["fw_gap"] for row in rows]),
                            solver_seconds=np.asarray([row["solver_seconds"] for row in rows]))
        gw_seconds = time.perf_counter() - matrix_started
        lower_started = time.perf_counter()
        lower_matrices, _, _ = compute_lower_bound_matrices(destination)
        lower_seconds = time.perf_counter() - lower_started
        matrices = {"ordinary_gw": ordinary, **lower_matrices, "c2_gw": averaged}
        np.savez_compressed(destination / "lower-bound-distance-matrices.npz", **matrices)
        lower_checks = lower_bound_statistics(matrices, verification_tolerance)
        if any(check["violations_above_tolerance"] for check in lower_checks.values()):
            raise ValueError("A computed averaged-cost upper bound violates a lower bound")
        results.update({
            "computed_pair_count": len(rows), "total_pair_count": expected_count,
            "classification": evaluate_classification(matrices, records, destination),
            "median_lower_over_upper": {key: value["median_lower_over_upper"] for key, value in lower_checks.items()},
            "lower_bound_checks": lower_checks,
            "mds_positive_inertia_explained": {key: classical_mds(matrices[key])[1]
                                                for key in ("ordinary_gw", "slb_g2", "tlb_g2", "c2_gw")},
            "solver_diagnostics": diagnostics,
            "pair_diagnostics": {key: describe([row[key] for row in rows]) for key in PAIR_FIELDS
                                 if key.endswith("residual") or key in ("fw_gap", "restart_spread", "coupling_minimum")},
            "dataset_validation": {"maximum_action_isometry_residual": max(value for item in validation for value in item.values()),
                                   "verification_tolerance": verification_tolerance},
            "timing": {"ordinary_and_averaged_matrix_seconds": gw_seconds,
                       "averaged_solver_total_seconds": float(sum(row["solver_seconds"] for row in rows)),
                       "averaged_per_pair_seconds": describe([row["solver_seconds"] for row in rows]),
                       "lower_bound_matrix_seconds": lower_seconds, "total_seconds": time.perf_counter() - started},
            "source_hashes": {path.name: file_digest(path) for path in
                              (HERE / name for name in ("averaged_cost_experiment.py", "averaged_cost_solver.py",
                                                       "planar_curve_experiment.py", "c2_action_shapes.py", "lower_bounds.py"))},
            "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__},
        })
        write_json(destination / "results.json", results)
        certification = build_certification(destination)
        write_json(destination / "certification-results.json", certification)
        write_certification_report(certification, destination)
        return results
    except BaseException as error:
        write_json(destination / "execution-error.json", {"exception_type": type(error).__name__,
                   "message": str(error), "completed_pair_count": len(rows)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "output", help="New, nonexistent output directory")
    parser.add_argument("--curves-per-type", type=int, default=5)
    parser.add_argument("--points-per-curve", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--max-iterations", type=int, default=45)
    parser.add_argument("--random-restarts", type=int, default=10)
    parser.add_argument("--verification-tolerance", type=float, default=2e-8)
    args = parser.parse_args()
    config = Config(curves_per_type=args.curves_per_type, points_per_curve=args.points_per_curve,
                    seed=args.seed, max_iterations=args.max_iterations, random_restarts=args.random_restarts)
    results = run_experiment(args.output, config, verification_tolerance=args.verification_tolerance)
    print(json.dumps({"output": str(args.output.resolve()), "computed_pair_count": results["computed_pair_count"],
                      "solver": results["solver"], "classification": results["classification"]}, indent=2))


if __name__ == "__main__":
    main()
