"""Standard GW optimization and distance-matrix calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

if TYPE_CHECKING:
    from .curves import CurveRecord, CurveSpace


@dataclass(frozen=True)
class SolverConfig:
    seed: int = 20260828
    max_iterations: int = 45
    random_restarts: int = 10
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        if self.max_iterations < 1 or self.random_restarts < 0:
            raise ValueError("invalid solver settings")


def squared_gw_objective(dx: np.ndarray, dy: np.ndarray, coupling: np.ndarray) -> float:
    source_mass = coupling.sum(axis=1)
    target_mass = coupling.sum(axis=0)
    constant = float(
        np.sum(dx**2 * np.outer(source_mass, source_mass))
        + np.sum(dy**2 * np.outer(target_mass, target_mass))
    )
    cross = float(np.sum((dx @ coupling @ dy.T) * coupling))
    value = constant - 2.0 * cross
    return 0.0 if abs(value) < 1e-12 else max(0.0, value)


def gw_gradient(dx: np.ndarray, dy: np.ndarray, coupling: np.ndarray) -> np.ndarray:
    return -4.0 * dx @ coupling @ dy.T


def permutation_coupling(mapping: np.ndarray) -> np.ndarray:
    n = len(mapping)
    coupling = np.zeros((n, n), dtype=float)
    coupling[np.arange(n), mapping] = 1.0 / n
    return coupling


def _ordinary_oracle(gradient: np.ndarray) -> np.ndarray:
    rows, columns = linear_sum_assignment(gradient)
    mapping = np.empty(len(rows), dtype=int)
    mapping[rows] = columns
    return permutation_coupling(mapping)


def _exact_quadratic_step(
    dx: np.ndarray, dy: np.ndarray, coupling: np.ndarray, delta: np.ndarray
) -> float:
    gradient = gw_gradient(dx, dy, coupling)
    linear = float(np.sum(gradient * delta))
    quadratic = float(-2.0 * np.sum((dx @ delta @ dy.T) * delta))
    candidates = [0.0, 1.0]
    if quadratic > 1e-15:
        candidates.append(float(np.clip(-linear / (2.0 * quadratic), 0.0, 1.0)))
    return min(
        candidates,
        key=lambda step: squared_gw_objective(dx, dy, coupling + step * delta),
    )


def _frank_wolfe(
    dx: np.ndarray,
    dy: np.ndarray,
    initial: np.ndarray,
    oracle,
    config: SolverConfig,
) -> tuple[float, np.ndarray, float, list[float]]:
    coupling = np.asarray(initial, dtype=float).copy()
    history = [squared_gw_objective(dx, dy, coupling)]
    for _ in range(config.max_iterations):
        gradient = gw_gradient(dx, dy, coupling)
        vertex = oracle(gradient)
        gap = max(0.0, float(np.sum(gradient * (coupling - vertex))))
        if gap <= config.tolerance:
            break
        delta = vertex - coupling
        step = _exact_quadratic_step(dx, dy, coupling, delta)
        if step <= 1e-14:
            break
        coupling += step * delta
        history.append(squared_gw_objective(dx, dy, coupling))
    gradient = gw_gradient(dx, dy, coupling)
    gap = max(0.0, float(np.sum(gradient * (coupling - oracle(gradient)))))
    return history[-1], coupling, gap, history


def _finish(solutions: list[tuple[float, np.ndarray, float, list[float]]]) -> tuple[float, dict]:
    objective, coupling, gap, history = min(solutions, key=lambda item: item[0])
    distance = 0.5 * math.sqrt(max(objective, 0.0))
    return distance, {
        "objective": float(objective),
        "coupling": coupling,
        "fw_gap": float(gap),
        "iterations": len(history) - 1,
        "restart_spread": float(np.ptp([item[0] for item in solutions])),
        "monotonicity_residual": float(max([0.0, *np.diff(history)])),
    }


def ordinary_uniform_starts(
    dx: np.ndarray, dy: np.ndarray, config: SolverConfig
) -> list[np.ndarray]:
    """Create generic feasible starts without consulting either group action."""
    if dx.shape != dy.shape or dx.ndim != 2 or dx.shape[0] != dx.shape[1]:
        raise ValueError("this benchmark uses equal-cardinality square distance matrices")
    n = len(dx)
    signature_cost = cdist(np.sort(dx, axis=1), np.sort(dy, axis=1), metric="sqeuclidean")
    rows, columns = linear_sum_assignment(signature_cost)
    signature_mapping = np.empty(n, dtype=int)
    signature_mapping[rows] = columns
    rng = np.random.default_rng(
        config.seed + 104729 * n + int(1e6 * np.mean(dx)) + 1009 * int(1e6 * np.mean(dy))
    )
    starts = [
        permutation_coupling(signature_mapping),
        np.full((n, n), 1.0 / n**2),
    ]
    starts.extend(
        permutation_coupling(rng.permutation(n)) for _ in range(config.random_restarts)
    )
    return starts


def solve_ordinary_gw(
    dx: np.ndarray, dy: np.ndarray, config: SolverConfig
) -> tuple[float, dict]:
    """Optimize standard GW from the shared initialization rule."""
    starts = ordinary_uniform_starts(dx, dy, config)
    solutions = [
        _frank_wolfe(dx, dy, start, _ordinary_oracle, config) for start in starts
    ]
    distance, information = _finish(solutions)
    information["number_of_starts"] = len(starts)
    information["initialization"] = "row-signature assignment, product coupling, ordinary random permutations"
    return distance, information


def compute_distance_matrices(
    bases: list[CurveSpace],
    records: list[CurveRecord],
    config: SolverConfig,
    *,
    pair_callback=None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute independent ordinary-GW controls and averaged-cost action pairs.

    ``pair_callback(i, j, distance, information)`` receives every upper-triangle
    action pair and its raw coupling before aggregate diagnostics.
    """
    from .averaged_cost import solve_averaged_c2_gw

    n_objects = len(records)
    ordinary = np.zeros((n_objects, n_objects), dtype=float)
    group = np.zeros((n_objects, n_objects), dtype=float)
    ordinary_cache: dict[tuple[int, int], tuple[float, dict]] = {}
    max_gw_gap = 0.0
    max_group_gap = 0.0
    max_equivariance = 0.0
    max_marginal = 0.0
    max_monotonicity = 0.0
    total_pairs = n_objects * (n_objects - 1) // 2
    completed = 0
    next_report = 10
    for left in range(n_objects):
        left_record = records[left]
        left_base = bases[left_record.base_id]
        for right in range(left + 1, n_objects):
            right_record = records[right]
            right_base = bases[right_record.base_id]
            g_distance, g_info = solve_averaged_c2_gw(
                left_base.distance,
                right_base.distance,
                left_base.actions[left_record.action],
                right_base.actions[right_record.action],
                config,
            )
            group[left, right] = group[right, left] = g_distance
            if pair_callback is not None:
                pair_callback(left, right, g_distance, g_info)
            max_group_gap = max(max_group_gap, float(g_info["fw_gap"]))
            max_equivariance = max(max_equivariance, g_info["equivariance_residual"])
            max_marginal = max(
                max_marginal,
                g_info["source_marginal_residual"],
                g_info["target_marginal_residual"],
            )
            max_monotonicity = max(max_monotonicity, float(g_info["monotonicity_residual"]))
            completed += 1
            percentage = int(100 * completed / total_pairs)
            if percentage >= next_report:
                print(f"distance computation: {percentage}% ({completed}/{total_pairs})", flush=True)
                next_report += 10

    unique_keys = sorted(
        {tuple(sorted((record_i.base_id, record_j.base_id)))
         for record_i in records for record_j in records}
    )
    for key in unique_keys:
        bx, by = bases[key[0]], bases[key[1]]
        ordinary_cache[key] = solve_ordinary_gw(bx.distance, by.distance, config)
        max_gw_gap = max(max_gw_gap, float(ordinary_cache[key][1]["fw_gap"]))
        max_monotonicity = max(
            max_monotonicity, float(ordinary_cache[key][1]["monotonicity_residual"])
        )
    for left in range(n_objects):
        for right in range(left + 1, n_objects):
            key = tuple(sorted((records[left].base_id, records[right].base_id)))
            ordinary[left, right] = ordinary[right, left] = ordinary_cache[key][0]

    def triangle_diagnostic(matrix: np.ndarray) -> tuple[float, float]:
        residuals = np.stack(
            [matrix - matrix[:, middle, None] - matrix[middle, None, :]
             for middle in range(len(matrix))]
        )
        return float(np.max(residuals)), float(np.mean(residuals > 1e-8))

    ordinary_triangle_max, ordinary_triangle_fraction = triangle_diagnostic(ordinary)
    group_triangle_max, group_triangle_fraction = triangle_diagnostic(group)
    diagnostics = {
        "ordinary_unique_base_pairs": len(ordinary_cache),
        "averaged_cost_action_pairs": completed,
        "maximum_ordinary_fw_gap": max_gw_gap,
        "maximum_averaged_fw_gap": max_group_gap,
        "maximum_c2_equivariance_residual": max_equivariance,
        "equivariance_residual_is_descriptive": True,
        "maximum_marginal_residual": max_marginal,
        "maximum_objective_monotonicity_residual": max_monotonicity,
        "maximum_GW_minus_C2GW": float(np.max(ordinary - group)),
        "ordinary_triangle_residual_max": ordinary_triangle_max,
        "ordinary_triangle_violation_fraction": ordinary_triangle_fraction,
        "C2GW_triangle_residual_max": group_triangle_max,
        "C2GW_triangle_violation_fraction": group_triangle_fraction,
        "global_optimality_certified": False,
        "ordinary_seeded_with_best_invariant_solution": False,
        "ordinary_initialization_independent_of_action_solver": True,
        "action_solver": "four-coordinate Haar-averaged squared distortion",
        "optimization_domain": "all ordinary uniform couplings",
        "initialization": "row-signature assignment, product coupling, ordinary random permutations",
        "number_of_starts_per_solver": 2 + config.random_restarts,
        "final_averaging": False,
    }
    return ordinary, group, diagnostics


def nearest_class_mean_predictions(
    distance: np.ndarray,
    labels: list[str],
    base_ids: list[int],
    class_order: tuple[str, ...],
    neighbors_per_class: int = 3,
) -> tuple[list[str], np.ndarray]:
    predictions: list[str] = []
    margins = np.empty(len(labels), dtype=float)
    for i in range(len(labels)):
        scores = []
        for label in class_order:
            candidates = [
                distance[i, j]
                for j in range(len(labels))
                if base_ids[j] != base_ids[i] and labels[j] == label
            ]
            scores.append(float(np.mean(np.sort(candidates)[:neighbors_per_class])))
        order = np.argsort(scores, kind="stable")
        predictions.append(class_order[int(order[0])])
        margins[i] = scores[int(order[1])] - scores[int(order[0])]
    return predictions, margins


def accuracy(labels: list[str], predictions: list[str]) -> float:
    return float(np.mean(np.asarray(labels) == np.asarray(predictions)))


def classical_mds(distance: np.ndarray, dimensions: int = 2) -> tuple[np.ndarray, float]:
    n = len(distance)
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ (distance**2) @ centering
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    positive = np.maximum(values[:dimensions], 0.0)
    coordinates = vectors[:, :dimensions] * np.sqrt(positive)
    positive_total = float(np.sum(np.maximum(values, 0.0)))
    explained = 0.0 if positive_total == 0 else float(np.sum(positive) / positive_total)
    return coordinates, explained
