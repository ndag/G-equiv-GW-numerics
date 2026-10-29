"""C2-GW through the Haar-averaged, vector-valued Z-GW cost.

The optimizer works on ordinary uniform couplings, without imposing invariance
or averaging its iterates. Four kernel coordinates encode the (g,g') average.
Initializations, assignment vertices, iterates, and the returned coupling all
belong to the ordinary transport polytope. No group projection is performed.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


from .gw import SolverConfig, ordinary_uniform_starts


def _validate_action(action: np.ndarray, size: int) -> np.ndarray:
    action = np.asarray(action, dtype=int)
    if action.shape != (size,) or not np.array_equal(np.sort(action), np.arange(size)):
        raise ValueError("a C2 action must be a permutation of the carrier")
    if not np.array_equal(action[action], np.arange(size)):
        raise ValueError("a C2 generator must be an involution")
    return action


def average_coupling(
    coupling: np.ndarray, source_action: np.ndarray, target_action: np.ndarray
) -> np.ndarray:
    """Average a coupling under the diagonal C2 action."""
    coupling = np.asarray(coupling, dtype=float)
    source_action = _validate_action(source_action, coupling.shape[0])
    target_action = _validate_action(target_action, coupling.shape[1])
    return 0.5 * (coupling + coupling[np.ix_(source_action, target_action)])


def c2_profile_matrices(distance: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Return the four T_X^{C2} coordinates: (e,e), (e,g), (g,e), (g,g)."""
    distance = np.asarray(distance, dtype=float)
    if distance.ndim != 2 or distance.shape[0] != distance.shape[1]:
        raise ValueError("the distance matrix must be square")
    action = _validate_action(action, len(distance))
    identity = np.arange(len(distance))
    return np.stack(
        [distance[np.ix_(left, right)] for left in (identity, action)
         for right in (identity, action)]
    )


def _raw_zgw_objective(
    source_profiles: np.ndarray, target_profiles: np.ndarray, coupling: np.ndarray
) -> float:
    """Homogeneous quadratic formula, also valid for signed directions."""
    source_mass = coupling.sum(axis=1)
    target_mass = coupling.sum(axis=0)
    constant = (
        np.einsum("kij,i,j->", source_profiles**2, source_mass, source_mass)
        + np.einsum("kij,i,j->", target_profiles**2, target_mass, target_mass)
    ) / len(source_profiles)
    contractions = source_profiles @ coupling @ target_profiles.transpose(0, 2, 1)
    cross = np.einsum("kij,ij->", contractions, coupling) / len(source_profiles)
    return float(constant - 2.0 * cross)


def zgw_squared_objective(
    source_profiles: np.ndarray, target_profiles: np.ndarray, coupling: np.ndarray
) -> float:
    """Squared distortion, using the normalized Euclidean norm on coordinates."""
    value = _raw_zgw_objective(source_profiles, target_profiles, coupling)
    if value < -1e-9:
        raise ArithmeticError("negative squared distortion beyond roundoff")
    # Match the existing solver's treatment of cancellation at zero.
    return 0.0 if abs(value) < 1e-12 else max(0.0, value)


def zgw_gradient(
    source_profiles: np.ndarray, target_profiles: np.ndarray, coupling: np.ndarray
) -> np.ndarray:
    """Full gradient; individual profile-coordinate kernels need not be symmetric."""
    source_squared = source_profiles**2
    target_squared = target_profiles**2
    source_term = (
        (source_squared + source_squared.transpose(0, 2, 1)) @ coupling.sum(axis=1)
    ).mean(axis=0)
    target_term = (
        (target_squared + target_squared.transpose(0, 2, 1)) @ coupling.sum(axis=0)
    ).mean(axis=0)
    cross = (
        source_profiles @ coupling @ target_profiles.transpose(0, 2, 1)
        + source_profiles.transpose(0, 2, 1) @ coupling @ target_profiles
    ).mean(axis=0)
    return source_term[:, None] + target_term[None, :] - 2.0 * cross


def exact_quadratic_step(
    source_profiles: np.ndarray,
    target_profiles: np.ndarray,
    coupling: np.ndarray,
    delta: np.ndarray,
) -> float:
    """Minimize the Z-GW quadratic along a feasible segment."""
    linear = float(np.sum(zgw_gradient(source_profiles, target_profiles, coupling) * delta))
    quadratic = _raw_zgw_objective(source_profiles, target_profiles, delta)
    candidates = [0.0, 1.0]
    if quadratic > 1e-15:
        candidates.append(float(np.clip(-linear / (2.0 * quadratic), 0.0, 1.0)))
    return min(
        candidates,
        key=lambda step: zgw_squared_objective(
            source_profiles, target_profiles, coupling + step * delta
        ),
    )


def _ordinary_uniform_oracle(gradient: np.ndarray) -> np.ndarray:
    rows, columns = linear_sum_assignment(gradient)
    coupling = np.zeros_like(gradient)
    coupling[rows, columns] = 1.0 / len(rows)
    return coupling


def _frank_wolfe(
    source_profiles: np.ndarray,
    target_profiles: np.ndarray,
    initial: np.ndarray,
    config: SolverConfig,
) -> tuple[float, np.ndarray, float, list[float]]:
    coupling = initial.copy()
    history = [zgw_squared_objective(source_profiles, target_profiles, coupling)]
    for _ in range(config.max_iterations):
        gradient = zgw_gradient(source_profiles, target_profiles, coupling)
        vertex = _ordinary_uniform_oracle(gradient)
        gap = max(0.0, float(np.sum(gradient * (coupling - vertex))))
        if gap <= config.tolerance:
            break
        delta = vertex - coupling
        step = exact_quadratic_step(source_profiles, target_profiles, coupling, delta)
        if step <= 1e-14:
            break
        coupling += step * delta
        history.append(zgw_squared_objective(source_profiles, target_profiles, coupling))
    gradient = zgw_gradient(source_profiles, target_profiles, coupling)
    gap = max(0.0, float(np.sum(gradient * (coupling - _ordinary_uniform_oracle(gradient)))))
    return history[-1], coupling, gap, history


def solve_averaged_c2_gw(
    dx: np.ndarray,
    dy: np.ndarray,
    source_action: np.ndarray,
    target_action: np.ndarray,
    config: SolverConfig,
) -> tuple[float, dict]:
    """Solve the averaged-cost formulation using unrestricted assignment oracles.

    A multistart nonconvex solver returns a feasible upper bound, not a claim of
    global optimality. The returned coupling is the raw optimizer iterate.
    """
    started = time.perf_counter()
    source_profiles = c2_profile_matrices(dx, source_action)
    target_profiles = c2_profile_matrices(dy, target_action)
    starts = ordinary_uniform_starts(dx, dy, config)
    solutions = [_frank_wolfe(source_profiles, target_profiles, start, config) for start in starts]
    objective, coupling, gap, history = min(solutions, key=lambda item: item[0])
    recomputed = zgw_squared_objective(source_profiles, target_profiles, coupling)
    information = {
        "objective": float(objective),
        "coupling": coupling,
        "unrestricted_coupling": coupling,
        "formulation": "four-coordinate Haar-averaged squared distortion",
        "optimization_domain": "all ordinary uniform couplings",
        "final_averaging": False,
        "initialization": "row-signature assignment, product coupling, ordinary random permutations",
        "elapsed_seconds": time.perf_counter() - started,
        "fw_gap": float(gap),
        "iterations": len(history) - 1,
        "number_of_starts": len(starts),
        "restart_spread": float(np.ptp([item[0] for item in solutions])),
        "monotonicity_residual": float(max([0.0, *np.diff(history)])),
        "equivariance_residual": float(
            np.max(np.abs(coupling - coupling[np.ix_(source_action, target_action)]))
        ),
        "source_marginal_residual": float(np.max(np.abs(coupling.sum(axis=1) - 1.0 / len(dx)))),
        "target_marginal_residual": float(np.max(np.abs(coupling.sum(axis=0) - 1.0 / len(dy)))),
        "objective_recomputation_residual": float(abs(objective - recomputed)),
    }
    return 0.5 * math.sqrt(max(objective, 0.0)), information
