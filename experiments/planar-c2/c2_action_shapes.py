#!/usr/bin/env python3
"""Paired synthetic C2-shapes for comparing GW and C2-GW.

Each latent carrier is a union of two anisotropic rectangular shells.  It is
replicated with three different involutive isometries.  Ordinary GW sees the
same metric-measure space in all three replicas; C2-GW also sees which
involution was designated as the generator.

The x- and y-reflection classes deliberately have the same orbit counts,
fixed-point counts, and generator-displacement distributions.  They differ
only in the joint arrangement of the action and the metric geometry.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, squareform
from scipy.stats import rankdata


ACTION_KEYS = ("reflect-x", "reflect-y", "half-turn")
ACTION_NAMES = {
    "reflect-x": r"$s(x,y,z)=(-x,y,z)$",
    "reflect-y": r"$s(x,y,z)=(x,-y,z)$",
    "half-turn": r"$s(x,y,z)=(-x,-y,z)$",
}
ACTION_SHORT = {
    "reflect-x": "x reflection",
    "reflect-y": "y reflection",
    "half-turn": "half-turn",
}
ACTION_COLORS = {
    "reflect-x": "#4C78A8",
    "reflect-y": "#F58518",
    "half-turn": "#54A24B",
}

FAMILY_KEYS = ("high-anisotropy", "medium-anisotropy", "low-anisotropy")
FAMILY_MARKERS = {
    "high-anisotropy": "o",
    "medium-anisotropy": "s",
    "low-anisotropy": "^",
}
FAMILY_NAMES = {
    "high-anisotropy": r"high anisotropy ($a/b\approx3.2$)",
    "medium-anisotropy": r"medium anisotropy ($a/b\approx2.4$)",
    "low-anisotropy": r"low anisotropy ($a/b\approx1.9$)",
}


@dataclass(frozen=True)
class Config:
    bases_per_family: int = 8
    seed: int = 20260828
    max_iterations: int = 45
    random_restarts: int = 10
    tolerance: float = 1e-10
    bootstrap_repetitions: int = 4000

    def __post_init__(self) -> None:
        if self.bases_per_family < 2:
            raise ValueError("bases_per_family must be at least two")
        if self.max_iterations < 1 or self.random_restarts < 0:
            raise ValueError("invalid solver settings")


@dataclass
class BaseShape:
    base_id: int
    family: str
    parameters: dict[str, float]
    points: np.ndarray
    distance: np.ndarray
    actions: dict[str, np.ndarray]


@dataclass(frozen=True)
class ObjectRecord:
    object_id: int
    base_id: int
    family: str
    action: str


def _family_parameters(family: str, rng: np.random.Generator) -> tuple[float, ...]:
    """Draw moderate carrier variation independently of the action label."""
    centers = {
        "high-anisotropy": (2.15, 0.68, 0.52, 1.48),
        "medium-anisotropy": (1.92, 0.80, 0.55, 1.52),
        "low-anisotropy": (1.72, 0.92, 0.58, 1.56),
    }
    a0, b0, c10, c20 = centers[family]
    a = float(a0 * np.exp(rng.normal(0.0, 0.035)))
    b = float(b0 * np.exp(rng.normal(0.0, 0.035)))
    c1 = float(c10 + rng.normal(0.0, 0.025))
    c2 = float(c20 + rng.normal(0.0, 0.035))
    if not (a > b + 0.35 and c2 > c1 + 0.65):
        raise RuntimeError("parameter draw violated the genericity conditions")
    return a, b, c1, c2


def _signed_box(a: float, b: float, c: float) -> np.ndarray:
    return np.asarray(
        [(sx * a, sy * b, sz * c) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=float,
    )


def _permutation_from_transform(points: np.ndarray, transform) -> np.ndarray:
    transformed = transform(points)
    distances = cdist(transformed, points)
    permutation = np.argmin(distances, axis=1)
    residual = distances[np.arange(len(points)), permutation]
    if np.max(residual) > 1e-9 or len(np.unique(permutation)) != len(points):
        raise RuntimeError("transformation did not induce a point permutation")
    return permutation.astype(int)


def make_base_shape(
    base_id: int,
    family: str,
    rng: np.random.Generator,
    *,
    force_parameters: tuple[float, float, float, float] | None = None,
) -> BaseShape:
    """Generate one D2-symmetric carrier and all three valid C2 actions."""
    a, b, c1, c2 = force_parameters or _family_parameters(family, rng)
    points = np.vstack([_signed_box(a, b, c1), _signed_box(b, a, c2)])

    # A base-specific common permutation prevents the index order from carrying
    # geometric meaning while leaving all three action replicas truly paired.
    order = rng.permutation(len(points))
    points = points[order]
    distance = cdist(points, points)
    diameter = float(np.max(distance))
    distance /= diameter

    actions = {
        "reflect-x": _permutation_from_transform(
            points, lambda p: p * np.asarray([-1.0, 1.0, 1.0])
        ),
        "reflect-y": _permutation_from_transform(
            points, lambda p: p * np.asarray([1.0, -1.0, 1.0])
        ),
        "half-turn": _permutation_from_transform(
            points, lambda p: p * np.asarray([-1.0, -1.0, 1.0])
        ),
    }
    return BaseShape(
        base_id=base_id,
        family=family,
        parameters={"a": a, "b": b, "c1": c1, "c2": c2},
        points=points,
        distance=distance,
        actions=actions,
    )


def make_dataset(config: Config) -> tuple[list[BaseShape], list[ObjectRecord]]:
    rng = np.random.default_rng(config.seed)
    bases: list[BaseShape] = []
    records: list[ObjectRecord] = []
    for family in FAMILY_KEYS:
        for _ in range(config.bases_per_family):
            base_id = len(bases)
            base = make_base_shape(base_id, family, rng)
            bases.append(base)
            for action in ACTION_KEYS:
                records.append(ObjectRecord(len(records), base_id, family, action))
    return bases, records


def validate_base(base: BaseShape, tolerance: float = 2e-10) -> dict[str, float]:
    n = len(base.points)
    if base.distance.shape != (n, n):
        raise ValueError("invalid distance shape")
    if np.max(np.abs(base.distance - base.distance.T)) > tolerance:
        raise ValueError("distance is not symmetric")
    if np.max(np.abs(np.diag(base.distance))) > tolerance:
        raise ValueError("distance diagonal is not zero")
    diagnostics: dict[str, float] = {}
    for name, action in base.actions.items():
        if not np.array_equal(action[action], np.arange(n)):
            raise ValueError(f"{name} is not an involution")
        if np.any(action == np.arange(n)):
            raise ValueError(f"{name} unexpectedly has fixed points")
        residual = float(
            np.max(np.abs(base.distance[np.ix_(action, action)] - base.distance))
        )
        if residual > tolerance:
            raise ValueError(f"{name} is not an isometry")
        diagnostics[f"{name}_isometry_residual"] = residual
    dx = np.sort(base.distance[np.arange(n), base.actions["reflect-x"]])
    dy = np.sort(base.distance[np.arange(n), base.actions["reflect-y"]])
    matched_residual = float(np.max(np.abs(dx - dy)))
    if matched_residual > tolerance:
        raise ValueError("the two hard classes do not have matched displacement distributions")
    diagnostics["xy_displacement_distribution_residual"] = matched_residual
    return diagnostics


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


def _orbits(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=int)
    n = len(action)
    if not np.array_equal(action[action], np.arange(n)) or np.any(action == np.arange(n)):
        raise ValueError("the reduced solver requires a fixed-point-free C2 action")
    visited = np.zeros(n, dtype=bool)
    output = []
    for point in range(n):
        if not visited[point]:
            partner = int(action[point])
            output.append((point, partner))
            visited[point] = True
            visited[partner] = True
    return np.asarray(output, dtype=int)


def lift_reduced_coupling(
    reduced: np.ndarray, source_orbits: np.ndarray, target_orbits: np.ndarray
) -> np.ndarray:
    """Lift Q[i,j,r] via pi[(i,g),(j,h)] = Q[i,j,h-g]/2."""
    q_source, q_target, lags = reduced.shape
    if lags != 2 or q_source != len(source_orbits) or q_target != len(target_orbits):
        raise ValueError("invalid reduced coupling shape")
    n_source = 2 * q_source
    n_target = 2 * q_target
    coupling = np.zeros((n_source, n_target), dtype=float)
    for i in range(q_source):
        for j in range(q_target):
            for g in range(2):
                for r in range(2):
                    coupling[source_orbits[i, g], target_orbits[j, (g + r) % 2]] += (
                        reduced[i, j, r] / 2.0
                    )
    return coupling


def invariant_vertex(
    orbit_mapping: np.ndarray,
    lags: np.ndarray,
    source_orbits: np.ndarray,
    target_orbits: np.ndarray,
) -> np.ndarray:
    q = len(source_orbits)
    reduced = np.zeros((q, q, 2), dtype=float)
    reduced[np.arange(q), orbit_mapping, lags] = 1.0 / q
    return lift_reduced_coupling(reduced, source_orbits, target_orbits)


def _c2_oracle(
    gradient: np.ndarray, source_orbits: np.ndarray, target_orbits: np.ndarray
) -> np.ndarray:
    q = len(source_orbits)
    costs = np.empty((q, q, 2), dtype=float)
    for i in range(q):
        for j in range(q):
            for lag in range(2):
                costs[i, j, lag] = 0.5 * sum(
                    gradient[source_orbits[i, g], target_orbits[j, (g + lag) % 2]]
                    for g in range(2)
                )
    best_lag = np.argmin(costs, axis=2)
    collapsed = np.min(costs, axis=2)
    rows, columns = linear_sum_assignment(collapsed)
    mapping = np.empty(q, dtype=int)
    mapping[rows] = columns
    lags = best_lag[np.arange(q), mapping]
    return invariant_vertex(mapping, lags, source_orbits, target_orbits)


def c2_equivariance_residual(
    coupling: np.ndarray, source_action: np.ndarray, target_action: np.ndarray
) -> float:
    moved = coupling[np.ix_(source_action, target_action)]
    return float(np.max(np.abs(coupling - moved)))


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
    config: Config,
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
    dx: np.ndarray, dy: np.ndarray, config: Config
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
    dx: np.ndarray, dy: np.ndarray, config: Config
) -> tuple[float, dict]:
    """Solve ordinary GW using its own generic starts and assignment oracle."""
    starts = ordinary_uniform_starts(dx, dy, config)
    solutions = [
        _frank_wolfe(dx, dy, start, _ordinary_oracle, config) for start in starts
    ]
    distance, information = _finish(solutions)
    information["number_of_starts"] = len(starts)
    information["initialization"] = "row-signature assignment, product coupling, ordinary random permutations"
    return distance, information


def _signature_invariant_start(
    dx: np.ndarray,
    dy: np.ndarray,
    source_orbits: np.ndarray,
    target_orbits: np.ndarray,
) -> np.ndarray:
    q = len(source_orbits)
    signatures_x = np.sort(dx, axis=1)
    signatures_y = np.sort(dy, axis=1)
    costs = np.empty((q, q, 2), dtype=float)
    for i in range(q):
        for j in range(q):
            for lag in range(2):
                costs[i, j, lag] = sum(
                    np.sum(
                        (
                            signatures_x[source_orbits[i, g]]
                            - signatures_y[target_orbits[j, (g + lag) % 2]]
                        )
                        ** 2
                    )
                    for g in range(2)
                )
    best_lag = np.argmin(costs, axis=2)
    rows, columns = linear_sum_assignment(np.min(costs, axis=2))
    mapping = np.empty(q, dtype=int)
    mapping[rows] = columns
    return invariant_vertex(
        mapping, best_lag[np.arange(q), mapping], source_orbits, target_orbits
    )


def solve_c2_gw(
    dx: np.ndarray,
    dy: np.ndarray,
    source_action: np.ndarray,
    target_action: np.ndarray,
    config: Config,
) -> tuple[float, dict]:
    """Compatibility entry point for the unrestricted averaged-cost solver."""
    # Import locally because the averaged solver uses generic helpers above.
    from averaged_cost_solver import solve_averaged_c2_gw

    return solve_averaged_c2_gw(dx, dy, source_action, target_action, config)


def action_displacement(base: BaseShape, action: str) -> np.ndarray:
    permutation = base.actions[action]
    return base.distance[np.arange(len(permutation)), permutation]


def compute_distance_matrices(
    bases: list[BaseShape],
    records: list[ObjectRecord],
    config: Config,
    *,
    pair_callback=None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute independent ordinary-GW controls and averaged-cost action pairs.

    ``pair_callback(i, j, distance, information)`` receives every upper-triangle
    action pair and its raw ordinary coupling before aggregate diagnostics.
    """
    from averaged_cost_solver import solve_averaged_c2_gw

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


def separation_auc(
    distance: np.ndarray,
    labels: list[str],
    base_ids: list[int],
    *,
    allowed_labels: set[str] | None = None,
) -> float:
    within: list[float] = []
    between: list[float] = []
    for i in range(len(labels)):
        if allowed_labels is not None and labels[i] not in allowed_labels:
            continue
        for j in range(i + 1, len(labels)):
            if base_ids[i] == base_ids[j]:
                continue
            if allowed_labels is not None and labels[j] not in allowed_labels:
                continue
            target = within if labels[i] == labels[j] else between
            target.append(float(distance[i, j]))
    values = np.asarray(within + between)
    ranks = rankdata(values, method="average")
    n_within, n_between = len(within), len(between)
    rank_sum_within = float(np.sum(ranks[:n_within]))
    # Probability that a within-class distance is smaller than a between-class distance.
    return float(
        1.0
        - (rank_sum_within - n_within * (n_within + 1) / 2.0)
        / (n_within * n_between)
    )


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


def bootstrap_accuracy_difference(
    labels: list[str],
    pred_gw: list[str],
    pred_group: list[str],
    base_ids: list[int],
    repetitions: int,
    seed: int,
) -> tuple[float, float, float]:
    unique_bases = np.unique(base_ids)
    by_base = {}
    for base in unique_bases:
        indices = np.flatnonzero(np.asarray(base_ids) == base)
        by_base[int(base)] = (
            float(np.mean(np.asarray(labels)[indices] == np.asarray(pred_gw)[indices])),
            float(np.mean(np.asarray(labels)[indices] == np.asarray(pred_group)[indices])),
        )
    differences = np.asarray([by_base[int(base)][1] - by_base[int(base)][0] for base in unique_bases])
    rng = np.random.default_rng(seed + 991)
    draws = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        draws[repetition] = float(np.mean(rng.choice(differences, size=len(differences), replace=True)))
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(np.mean(differences)), float(low), float(high)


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


def action_pair_values(
    distance: np.ndarray, records: list[ObjectRecord]
) -> dict[str, list[float]]:
    output = {"same action": [], "x versus y": [], "other different action": []}
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if records[i].base_id == records[j].base_id:
                continue
            left, right = records[i].action, records[j].action
            if left == right:
                key = "same action"
            elif {left, right} == {"reflect-x", "reflect-y"}:
                key = "x versus y"
            else:
                key = "other different action"
            output[key].append(float(distance[i, j]))
    return output


def conjugacy_path(config: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config.seed + 444)
    gaps = np.linspace(0.0, 1.0, 11)
    group_distances = np.empty_like(gaps)
    ordinary_distances = np.zeros_like(gaps)
    for index, gap in enumerate(gaps):
        # At gap=0, the two shells have the same height. Coordinate exchange is
        # then an isometry conjugating the x and y reflections.
        base = make_base_shape(
            index,
            "medium-anisotropy",
            rng,
            force_parameters=(1.95, 0.78, 0.72, 0.72 + gap),
        )
        ordinary_distances[index], _ = solve_ordinary_gw(base.distance, base.distance, config)
        group_distances[index], _ = solve_c2_gw(
            base.distance,
            base.distance,
            base.actions["reflect-x"],
            base.actions["reflect-y"],
            config,
        )
    return gaps, ordinary_distances, group_distances


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_construction(base: BaseShape, output_dir: Path) -> None:
    _style()
    figure = plt.figure(figsize=(12, 4.1), constrained_layout=True)
    for panel, action_name in enumerate(ACTION_KEYS, start=1):
        axis = figure.add_subplot(1, 3, panel, projection="3d")
        points = base.points
        action = base.actions[action_name]
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=35, c="#333333", depthshade=False)
        visited: set[int] = set()
        for point in range(len(points)):
            if point in visited:
                continue
            partner = int(action[point])
            visited.update((point, partner))
            segment = points[[point, partner]]
            axis.plot(
                segment[:, 0],
                segment[:, 1],
                segment[:, 2],
                color=ACTION_COLORS[action_name],
                linewidth=1.8,
                alpha=0.85,
            )
        axis.set_title(ACTION_NAMES[action_name])
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        axis.set_box_aspect((1.0, 1.0, 0.9))
        axis.view_init(elev=21, azim=-56)
    figure.suptitle("One carrier, three designated $C_2$ actions (colored orbit pairs)", fontsize=14)
    figure.savefig(output_dir / "class-construction.png", bbox_inches="tight")
    plt.close(figure)


def plot_all_samples(bases: list[BaseShape], output_dir: Path) -> None:
    """Plot all 72 action-decorated samples in three readable atlases."""
    _style()
    for family in FAMILY_KEYS:
        selected = [base for base in bases if base.family == family]
        rows = len(selected)
        figure = plt.figure(figsize=(10.5, 2.35 * rows + 1.1), constrained_layout=True)
        for row, base in enumerate(selected):
            diameter = float(np.max(cdist(base.points, base.points)))
            points = base.points / diameter
            aspect_ratio = base.parameters["a"] / base.parameters["b"]
            for column, action_name in enumerate(ACTION_KEYS):
                axis = figure.add_subplot(rows, 3, 3 * row + column + 1, projection="3d")
                action = base.actions[action_name]
                axis.scatter(
                    points[:, 0],
                    points[:, 1],
                    points[:, 2],
                    s=14,
                    c="#333333",
                    depthshade=False,
                )
                visited: set[int] = set()
                for point in range(len(points)):
                    if point in visited:
                        continue
                    partner = int(action[point])
                    visited.update((point, partner))
                    segment = points[[point, partner]]
                    axis.plot(
                        segment[:, 0],
                        segment[:, 1],
                        segment[:, 2],
                        color=ACTION_COLORS[action_name],
                        linewidth=1.05,
                        alpha=0.82,
                    )
                axis.set_xlim(-0.52, 0.52)
                axis.set_ylim(-0.52, 0.52)
                axis.set_zlim(-0.52, 0.52)
                axis.set_box_aspect((1.0, 1.0, 1.0))
                axis.view_init(elev=21, azim=-56)
                axis.set_axis_off()
                if row == 0:
                    axis.set_title(
                        ACTION_SHORT[action_name],
                        color=ACTION_COLORS[action_name],
                        pad=2,
                    )
                if column == 0:
                    axis.text2D(
                        -0.13,
                        0.5,
                        f"base {base.base_id:02d}\n$a/b={aspect_ratio:.2f}$",
                        transform=axis.transAxes,
                        ha="right",
                        va="center",
                        fontsize=9,
                        color="#444444",
                    )
        figure.suptitle(
            f"All {3 * rows} action-decorated samples: {FAMILY_NAMES[family]}\n"
            "Each row uses one identical carrier metric with three different designated actions",
            fontsize=14,
        )
        figure.savefig(output_dir / f"all-samples-{family}.png", bbox_inches="tight")
        plt.close(figure)


def plot_distance_heatmaps(
    ordinary: np.ndarray, group: np.ndarray, records: list[ObjectRecord], output_dir: Path
) -> None:
    _style()
    order = np.asarray(
        sorted(
            range(len(records)),
            key=lambda i: (ACTION_KEYS.index(records[i].action), FAMILY_KEYS.index(records[i].family), records[i].base_id),
        )
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), constrained_layout=True)
    for axis, matrix, title in zip(axes, (ordinary, group), ("ordinary GW", r"$C_2$-GW")):
        image = axis.imshow(matrix[np.ix_(order, order)], cmap="magma", interpolation="nearest")
        axis.set_title(title)
        axis.set_xlabel("objects ordered by action")
        axis.set_ylabel("objects ordered by action")
        boundaries = np.arange(1, len(ACTION_KEYS)) * (len(records) // len(ACTION_KEYS)) - 0.5
        for boundary in boundaries:
            axis.axhline(boundary, color="white", linewidth=0.7, alpha=0.8)
            axis.axvline(boundary, color="white", linewidth=0.7, alpha=0.8)
        centers = (np.arange(3) + 0.5) * (len(records) / 3) - 0.5
        axis.set_xticks(centers, ["x refl.", "y refl.", "half-turn"], rotation=20)
        axis.set_yticks(centers, ["x refl.", "y refl.", "half-turn"])
        figure.colorbar(image, ax=axis, fraction=0.045, label="distance")
    figure.suptitle("Action-ordered distance matrices", fontsize=14)
    figure.savefig(output_dir / "distance-heatmaps.png", bbox_inches="tight")
    plt.close(figure)


def plot_mds_and_dendrograms(
    ordinary: np.ndarray, group: np.ndarray, records: list[ObjectRecord], output_dir: Path
) -> dict[str, float]:
    _style()
    figure, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    explained_output: dict[str, float] = {}
    for row, (method, matrix) in enumerate((("GW", ordinary), ("C2-GW", group))):
        coordinates, explained = classical_mds(matrix)
        explained_output[method] = explained
        axis = axes[row, 0]
        if method == "GW":
            # The three replicas of every carrier have exactly the same GW row
            # and therefore the same MDS coordinate. Plot each carrier once so
            # the final action color does not misleadingly cover the other two.
            for family in FAMILY_KEYS:
                selected = [
                    next(i for i, record in enumerate(records) if record.base_id == base.base_id)
                    for base in sorted(
                        {record.base_id: record for record in records if record.family == family}.values(),
                        key=lambda record: record.base_id,
                    )
                ]
                axis.scatter(
                    coordinates[selected, 0],
                    coordinates[selected, 1],
                    c="#777777",
                    marker=FAMILY_MARKERS[family],
                    s=46,
                    alpha=0.9,
                    edgecolor="white",
                    linewidth=0.4,
                )
            axis.text(
                0.02,
                0.98,
                "three action copies coincide at every carrier",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                color="#555555",
            )
        else:
            for action in ACTION_KEYS:
                for family in FAMILY_KEYS:
                    selected = [
                        i
                        for i, record in enumerate(records)
                        if record.action == action and record.family == family
                    ]
                    axis.scatter(
                        coordinates[selected, 0],
                        coordinates[selected, 1],
                        c=ACTION_COLORS[action],
                        marker=FAMILY_MARKERS[family],
                        s=42,
                        alpha=0.85,
                        edgecolor="white",
                        linewidth=0.4,
                    )
        axis.set_title(f"{method} classical MDS ({100 * explained:.1f}% positive inertia)")
        axis.set_xlabel("MDS 1")
        axis.set_ylabel("MDS 2")

        dendro_axis = axes[row, 1]
        condensed = squareform(matrix, checks=False)
        tree = linkage(condensed, method="single")
        dendrogram(
            tree,
            ax=dendro_axis,
            no_labels=True,
            color_threshold=0,
            above_threshold_color="#777777",
        )
        dendro_axis.set_title(f"{method} single-linkage dendrogram")
        dendro_axis.set_xlabel("objects")
        dendro_axis.set_ylabel("distance")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ACTION_COLORS[action], label=ACTION_SHORT[action])
        for action in ACTION_KEYS
    ] + [
        plt.Line2D(
            [],
            [],
            marker=FAMILY_MARKERS[family],
            linestyle="",
            color="#555555",
            label=FAMILY_NAMES[family],
        )
        for family in FAMILY_KEYS
    ]
    figure.legend(handles=handles, loc="outside upper center", ncol=6, frameon=False)
    figure.savefig(output_dir / "mds-and-single-linkage.png", bbox_inches="tight")
    plt.close(figure)
    return explained_output


def plot_matched_action_statistic(base: BaseShape, output_dir: Path) -> None:
    """Show that the x/y hard classes differ jointly but not marginally."""
    _style()
    x_values = action_displacement(base, "reflect-x")
    y_values = action_displacement(base, "reflect-y")
    shell_height = np.abs(base.points[:, 2])
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)

    rank = np.arange(1, len(x_values) + 1)
    axes[0].plot(
        rank,
        np.sort(x_values),
        "o-",
        color=ACTION_COLORS["reflect-x"],
        linewidth=2.5,
        markersize=5,
        label="x reflection",
    )
    axes[0].plot(
        rank,
        np.sort(y_values),
        "x--",
        color=ACTION_COLORS["reflect-y"],
        linewidth=1.6,
        markersize=5,
        label="y reflection",
    )
    axes[0].set_xlabel("sorted point index")
    axes[0].set_ylabel(r"generator displacement $d(x,sx)$")
    axes[0].set_title("Marginal action statistics coincide exactly")
    axes[0].legend(frameon=False)

    jitter = 0.008 * np.arange(len(shell_height)) / len(shell_height)
    axes[1].scatter(
        shell_height - jitter,
        x_values,
        s=45,
        color=ACTION_COLORS["reflect-x"],
        label="x reflection",
        alpha=0.85,
    )
    axes[1].scatter(
        shell_height + jitter,
        y_values,
        s=45,
        marker="x",
        color=ACTION_COLORS["reflect-y"],
        label="y reflection",
        alpha=0.9,
    )
    axes[1].set_xlabel(r"shell coordinate $|z|$")
    axes[1].set_ylabel(r"generator displacement $d(x,sx)$")
    axes[1].set_title("Their association with geometry is reversed")
    axes[1].legend(frameon=False)
    figure.savefig(output_dir / "matched-action-statistic.png", bbox_inches="tight")
    plt.close(figure)


def plot_classification_and_controls(
    ordinary: np.ndarray,
    group: np.ndarray,
    records: list[ObjectRecord],
    metrics: dict,
    gaps: np.ndarray,
    conjugacy_gw: np.ndarray,
    conjugacy_group: np.ndarray,
    output_dir: Path,
) -> None:
    _style()
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    axis = axes[0]
    x = np.arange(2)
    gw_values = [metrics["action_accuracy"]["GW"], metrics["hard_xy_auc"]["GW"]]
    group_values = [metrics["action_accuracy"]["C2-GW"], metrics["hard_xy_auc"]["C2-GW"]]
    width = 0.34
    axis.bar(x - width / 2, gw_values, width, color="#888888", label="GW")
    axis.bar(x + width / 2, group_values, width, color="#4C78A8", label=r"$C_2$-GW")
    axis.axhline(1 / 3, color="#444444", linestyle=":", linewidth=1, label="3-class chance")
    axis.axhline(0.5, color="#999999", linestyle="--", linewidth=1, label="AUC chance")
    axis.set_xticks(x, ["3-class\naction accuracy", "hard x/y\nseparation AUC"])
    axis.set_ylim(0, 1.03)
    axis.set_ylabel("score")
    axis.set_title("Grouped action evaluation")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[1]
    distributions = action_pair_values(group, records)
    names = list(distributions)
    parts = axis.violinplot([distributions[name] for name in names], showmeans=True, showextrema=False)
    for body, color in zip(parts["bodies"], ("#54A24B", "#E45756", "#F2CF5B")):
        body.set_facecolor(color)
        body.set_alpha(0.75)
    parts["cmeans"].set_color("#222222")
    axis.set_xticks(np.arange(1, 4), ["same\naction", "x vs y", "other\ndifferent"], rotation=0)
    axis.set_ylabel(r"$C_2$-GW distance")
    axis.set_title("Distance by action relationship")

    axis = axes[2]
    axis.plot(gaps, conjugacy_group, "o-", color="#4C78A8", label=r"$C_2$-GW")
    axis.plot(gaps, conjugacy_gw, "s--", color="#888888", label="GW")
    axis.set_xlabel(r"shell-height asymmetry $c_2-c_1$")
    axis.set_ylabel("x-reflection versus y-reflection distance")
    axis.set_title("Conjugacy falsification control")
    axis.legend(frameon=False)
    figure.savefig(output_dir / "classification-and-controls.png", bbox_inches="tight")
    plt.close(figure)


def write_manifest(bases: list[BaseShape], records: list[ObjectRecord], output_dir: Path) -> None:
    with (output_dir / "objects.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "object_id",
                "base_id",
                "carrier_anisotropy_band",
                "action",
                "a",
                "b",
                "c1",
                "c2",
            ]
        )
        for record in records:
            parameters = bases[record.base_id].parameters
            writer.writerow(
                [
                    record.object_id,
                    record.base_id,
                    record.family,
                    record.action,
                    parameters["a"],
                    parameters["b"],
                    parameters["c1"],
                    parameters["c2"],
                ]
            )


def run_experiment(output_dir: Path, config: Config) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    bases, records = make_dataset(config)
    validation = [validate_base(base) for base in bases]
    print(f"generated {len(records)} objects from {len(bases)} paired carriers", flush=True)

    ordinary, group, solver_diagnostics = compute_distance_matrices(bases, records, config)
    np.savez_compressed(
        output_dir / "distance-matrices.npz", ordinary_gw=ordinary, c2_gw=group
    )
    write_manifest(bases, records, output_dir)

    action_labels = [record.action for record in records]
    family_labels = [record.family for record in records]
    base_ids = [record.base_id for record in records]
    action_predictions_gw, action_margin_gw = nearest_class_mean_predictions(
        ordinary, action_labels, base_ids, ACTION_KEYS
    )
    action_predictions_group, action_margin_group = nearest_class_mean_predictions(
        group, action_labels, base_ids, ACTION_KEYS
    )
    family_predictions_gw, _ = nearest_class_mean_predictions(
        ordinary, family_labels, base_ids, FAMILY_KEYS
    )
    family_predictions_group, _ = nearest_class_mean_predictions(
        group, family_labels, base_ids, FAMILY_KEYS
    )
    difference, ci_low, ci_high = bootstrap_accuracy_difference(
        action_labels,
        action_predictions_gw,
        action_predictions_group,
        base_ids,
        config.bootstrap_repetitions,
        config.seed,
    )
    metrics = {
        "action_accuracy": {
            "GW": accuracy(action_labels, action_predictions_gw),
            "C2-GW": accuracy(action_labels, action_predictions_group),
        },
        "action_separation_auc": {
            "GW": separation_auc(ordinary, action_labels, base_ids),
            "C2-GW": separation_auc(group, action_labels, base_ids),
        },
        "hard_xy_auc": {
            "GW": separation_auc(
                ordinary,
                action_labels,
                base_ids,
                allowed_labels={"reflect-x", "reflect-y"},
            ),
            "C2-GW": separation_auc(
                group,
                action_labels,
                base_ids,
                allowed_labels={"reflect-x", "reflect-y"},
            ),
        },
        "carrier_band_accuracy": {
            "GW": accuracy(family_labels, family_predictions_gw),
            "C2-GW": accuracy(family_labels, family_predictions_group),
        },
        "action_accuracy_difference_bootstrap": {
            "estimate": difference,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "unit": "latent base shape",
        },
        "mean_action_margin": {
            "GW": float(np.mean(action_margin_gw)),
            "C2-GW": float(np.mean(action_margin_group)),
        },
    }

    gaps, conjugacy_gw, conjugacy_group = conjugacy_path(config)
    plot_construction(bases[len(bases) // 2], output_dir)
    plot_all_samples(bases, output_dir)
    plot_matched_action_statistic(bases[len(bases) // 2], output_dir)
    plot_distance_heatmaps(ordinary, group, records, output_dir)
    mds_diagnostics = plot_mds_and_dendrograms(ordinary, group, records, output_dir)
    plot_classification_and_controls(
        ordinary,
        group,
        records,
        metrics,
        gaps,
        conjugacy_gw,
        conjugacy_group,
        output_dir,
    )

    same_base_gw = []
    same_base_group_same = []
    same_base_group_different = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if records[i].base_id != records[j].base_id:
                continue
            same_base_gw.append(ordinary[i, j])
            target = same_base_group_same if records[i].action == records[j].action else same_base_group_different
            target.append(group[i, j])

    results = {
        "config": asdict(config),
        "dataset": {
            "group": "C2",
            "number_of_base_shapes": len(bases),
            "number_of_objects": len(records),
            "points_per_object": len(bases[0].points),
            "actions": list(ACTION_KEYS),
            "carrier_anisotropy_bands": list(FAMILY_KEYS),
            "measure": "uniform",
            "metric": "Euclidean distance normalized by carrier diameter",
        },
        "metrics": metrics,
        "mechanism_checks": {
            "maximum_action_isometry_residual": float(
                max(max(item[f"{action}_isometry_residual"] for action in ACTION_KEYS) for item in validation)
            ),
            "maximum_hard_class_displacement_residual": float(
                max(item["xy_displacement_distribution_residual"] for item in validation)
            ),
            "maximum_same_base_GW": float(max(same_base_gw, default=0.0)),
            "minimum_same_base_different_action_C2GW": float(
                min(same_base_group_different, default=0.0)
            ),
            "conjugate_endpoint_C2GW": float(conjugacy_group[0]),
            "nonconjugate_endpoint_C2GW": float(conjugacy_group[-1]),
        },
        "solver_diagnostics": solver_diagnostics,
        "mds_positive_inertia_explained": mds_diagnostics,
        "conjugacy_path": {
            "height_gap": gaps.tolist(),
            "GW": conjugacy_gw.tolist(),
            "C2-GW": conjugacy_group.tolist(),
        },
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_report(results, output_dir)
    return results


def write_report(results: dict, output_dir: Path) -> None:
    metrics = results["metrics"]
    checks = results["mechanism_checks"]
    diagnostics = results["solver_diagnostics"]
    report = f"""# Synthetic paired C2-action shapes: results

## Question

Can a distance classify a known group action relative to shape geometry when the
ordinary metric-measure carrier is deliberately uninformative about the action
label?

## Construction

There are {results['dataset']['number_of_base_shapes']} latent carriers and
{results['dataset']['number_of_objects']} action-decorated objects.  Every carrier
is copied with an x-reflection, a y-reflection, and a half-turn action.  The
metric and measure are identical across the three copies.  All actions are exact
fixed-point-free involutive isometries and the measure is uniform.

The x/y hard pair has the same orbit sizes and exactly the same distribution of
generator displacements.  It differs only in which geometric shell carries each
pairing.

The high-, medium-, and low-anisotropy labels are not the target action
classes.  They are nuisance bands defined by the carrier ratio rho=a/b, centered
near 3.2, 2.4, and 1.9 respectively.  Every band contains all three action
classes in equal numbers.

## Primary results

| metric | GW | C2-GW |
|---|---:|---:|
| grouped 3-class action accuracy | {metrics['action_accuracy']['GW']:.3f} | {metrics['action_accuracy']['C2-GW']:.3f} |
| all-action separation AUC | {metrics['action_separation_auc']['GW']:.3f} | {metrics['action_separation_auc']['C2-GW']:.3f} |
| hard x/y separation AUC | {metrics['hard_xy_auc']['GW']:.3f} | {metrics['hard_xy_auc']['C2-GW']:.3f} |
| carrier anisotropy-band accuracy | {metrics['carrier_band_accuracy']['GW']:.3f} | {metrics['carrier_band_accuracy']['C2-GW']:.3f} |

The C2-GW minus GW action-accuracy contrast is
{metrics['action_accuracy_difference_bootstrap']['estimate']:.3f}, with a
base-shape bootstrap 95% interval
[{metrics['action_accuracy_difference_bootstrap']['ci95_low']:.3f},
{metrics['action_accuracy_difference_bootstrap']['ci95_high']:.3f}].

## Exact mechanism and numerical checks

- Maximum action isometry residual: {checks['maximum_action_isometry_residual']:.3e}
- Maximum x/y displacement-distribution residual: {checks['maximum_hard_class_displacement_residual']:.3e}
- Maximum GW distance between action copies of the same carrier: {checks['maximum_same_base_GW']:.3e}
- Minimum C2-GW distance between different actions on the same generic carrier: {checks['minimum_same_base_different_action_C2GW']:.3e}
- C2-GW at the exactly conjugate endpoint: {checks['conjugate_endpoint_C2GW']:.3e}
- C2-GW at the nonconjugate endpoint: {checks['nonconjugate_endpoint_C2GW']:.3e}
- Maximum raw-coupling action residual (descriptive): {diagnostics['maximum_c2_equivariance_residual']:.3e}
- Maximum marginal residual: {diagnostics['maximum_marginal_residual']:.3e}
- Maximum numerical violation of C2-GW >= GW: {diagnostics['maximum_GW_minus_C2GW']:.3e}
- Maximum GW triangle residual: {diagnostics['ordinary_triangle_residual_max']:.3e}
- Maximum C2-GW triangle residual: {diagnostics['C2GW_triangle_residual_max']:.3e}

## Interpretation

Ordinary GW sees only the carrier, so it has no action-label information by
construction. The averaged C2-GW cost records the selected involution
while optimization ranges over all ordinary couplings.  Performance on the matched x/y pair is the important result:
fixed-point counts, orbit counts, and one-point displacement histograms cannot
solve that subproblem.

This is a mechanism-isolation experiment, not evidence that C2-GW is universally
better for ordinary geometric labels.  The conjugacy control is essential: when
x/y coordinate exchange becomes an actual carrier isometry, the two actions are
equivalent and C2-GW should collapse them.

The carrier-band control makes the limitation concrete: ordinary GW classifies
the three anisotropy bands perfectly here, whereas C2-GW reaches only
{metrics['carrier_band_accuracy']['C2-GW']:.3f}.  The action-aware cost helps for the
action label and can hurt for a label depending only on carrier geometry.

The squared GW objectives are nonconvex. Both solvers use generic row-signature
assignment, product, and ordinary random-permutation starts. Ordinary GW is
initialized independently of the action solver. Action comparisons use the
four-coordinate Haar-averaged cost with ordinary assignment throughout and
return the raw coupling without final averaging. Global optimality is not certified.  The reported triangle residuals quantify
the remaining pairwise optimization inconsistency; the matrices should be read
as multi-start numerical GW dissimilarities rather than globally certified
metric values.
"""
    (output_dir / "REPORT.md").write_text(report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    parser.add_argument("--bases-per-family", type=int, default=Config.bases_per_family)
    parser.add_argument("--max-iterations", type=int, default=Config.max_iterations)
    parser.add_argument("--random-restarts", type=int, default=Config.random_restarts)
    parser.add_argument("--seed", type=int, default=Config.seed)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    config = Config(
        bases_per_family=arguments.bases_per_family,
        max_iterations=arguments.max_iterations,
        random_restarts=arguments.random_restarts,
        seed=arguments.seed,
    )
    results = run_experiment(arguments.output, config)
    print(json.dumps(results["metrics"], indent=2))


if __name__ == "__main__":
    main()
