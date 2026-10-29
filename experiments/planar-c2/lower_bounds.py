"""Exact p=2 invariant lower bounds for finite uniform isometric actions.

The routines in this module implement the five bounds used in the manuscript:

    FLB^G, SLB^G, TLB^G, SLB^{G^2}, TLB^{G^2}.

They are specialized to the setting of the planar-curve experiment:

* finite spaces of the same cardinality;
* uniform probability measures;
* a finite group action supplied as point permutations;
* isometric actions;
* p=2.

For isometric actions, the manuscript proves

    FLB^G = FLB,  SLB^G = SLB,  TLB^G = TLB.

The two G^2 bounds are evaluated through the equivalent orbit-profile
formulation.  All optimal-transport problems below are linear programs between
equally weighted empirical measures, so an optimal permutation is obtained by
the Hungarian algorithm.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def _validate_distance(distance: np.ndarray, *, tolerance: float = 1e-10) -> np.ndarray:
    matrix = np.asarray(distance, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("distance must be a square matrix")
    if np.max(np.abs(matrix - matrix.T)) > tolerance:
        raise ValueError("distance matrix must be symmetric")
    if np.max(np.abs(np.diag(matrix))) > tolerance:
        raise ValueError("distance matrix must vanish on the diagonal")
    if np.min(matrix) < -tolerance:
        raise ValueError("distance matrix must be nonnegative")
    return matrix


def _validate_action(
    distance: np.ndarray,
    action: Sequence[np.ndarray],
    *,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, ...]:
    """Validate a finite action listed as one permutation per group element."""
    n = len(distance)
    permutations = tuple(np.asarray(permutation, dtype=int) for permutation in action)
    if not permutations:
        raise ValueError("the action must contain at least the identity")
    expected = np.arange(n)
    if not np.array_equal(permutations[0], expected):
        raise ValueError("the first action permutation must be the identity")
    for permutation in permutations:
        if permutation.shape != (n,) or not np.array_equal(np.sort(permutation), expected):
            raise ValueError("each action element must be a point permutation")
        residual = np.max(
            np.abs(distance[np.ix_(permutation, permutation)] - distance)
        )
        if residual > tolerance:
            raise ValueError(
                "orbit-profile equalities used here require an isometric action"
            )
    return permutations


def c2_action(generator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the ordered C2 action (identity, generator)."""
    generator = np.asarray(generator, dtype=int)
    if generator.ndim != 1:
        raise ValueError("generator must be a one-dimensional permutation")
    identity = np.arange(len(generator))
    if not np.array_equal(generator[generator], identity):
        raise ValueError("a C2 generator must be an involution")
    return identity, generator


def _uniform_transport_cost_squared(cost_squared: np.ndarray) -> float:
    """Exact W2^2 for two equal-size, uniformly weighted empirical measures."""
    cost = np.asarray(cost_squared, dtype=float)
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ValueError("uniform assignment requires a square cost matrix")
    rows, columns = linear_sum_assignment(cost)
    value = float(np.mean(cost[rows, columns]))
    return 0.0 if abs(value) < 1e-14 else max(0.0, value)


def flb_g_p2(distance_x: np.ndarray, distance_y: np.ndarray) -> float:
    """Compute FLB_2^G; exact here because the actions are isometric."""
    dx = _validate_distance(distance_x)
    dy = _validate_distance(distance_y)
    if dx.shape != dy.shape:
        raise ValueError("this implementation assumes equal cardinalities")
    eccentricity_x = np.sqrt(np.mean(dx**2, axis=1))
    eccentricity_y = np.sqrt(np.mean(dy**2, axis=1))
    w2_squared = float(
        np.mean((np.sort(eccentricity_x) - np.sort(eccentricity_y)) ** 2)
    )
    return 0.5 * math.sqrt(max(0.0, w2_squared))


def slb_g_p2(distance_x: np.ndarray, distance_y: np.ndarray) -> float:
    """Compute SLB_2^G; exact here because the actions are isometric."""
    dx = _validate_distance(distance_x)
    dy = _validate_distance(distance_y)
    if dx.shape != dy.shape:
        raise ValueError("this implementation assumes equal cardinalities")
    w2_squared = float(np.mean((np.sort(dx.ravel()) - np.sort(dy.ravel())) ** 2))
    return 0.5 * math.sqrt(max(0.0, w2_squared))


def _local_distance_cost_squared(
    distance_x: np.ndarray, distance_y: np.ndarray
) -> np.ndarray:
    """Squared W2 costs between all pairs of local distance distributions."""
    sorted_x = np.sort(distance_x, axis=1)
    sorted_y = np.sort(distance_y, axis=1)
    differences = sorted_x[:, None, :] - sorted_y[None, :, :]
    return np.mean(differences**2, axis=2)


def tlb_g_p2(distance_x: np.ndarray, distance_y: np.ndarray) -> float:
    """Compute TLB_2^G; exact here because the actions are isometric."""
    dx = _validate_distance(distance_x)
    dy = _validate_distance(distance_y)
    if dx.shape != dy.shape:
        raise ValueError("this implementation assumes equal cardinalities")
    outer_w2_squared = _uniform_transport_cost_squared(
        _local_distance_cost_squared(dx, dy)
    )
    return 0.5 * math.sqrt(outer_w2_squared)


def orbit_profiles(
    distance: np.ndarray, action: Sequence[np.ndarray]
) -> np.ndarray:
    """Return Omega_X^G(x,x') as an (n,n,|G|) array.

    The group coordinates carry normalized Haar measure.  Thus the squared
    L2(G) ground cost between two returned profile vectors is the mean squared
    coordinate difference.
    """
    matrix = _validate_distance(distance)
    permutations = _validate_action(matrix, action)
    return np.stack([matrix[:, permutation] for permutation in permutations], axis=-1)


def _profile_cost_squared(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Pairwise squared L2(G) distances between two lists of orbit profiles."""
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("orbit profiles must be two-dimensional with common |G|")
    return cdist(left, right, metric="sqeuclidean") / left.shape[1]


def slb_g2_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: Sequence[np.ndarray],
    action_y: Sequence[np.ndarray],
) -> float:
    """Compute SLB_2^{G^2} through global orbit-profile transport."""
    profiles_x = orbit_profiles(distance_x, action_x)
    profiles_y = orbit_profiles(distance_y, action_y)
    if profiles_x.shape != profiles_y.shape:
        raise ValueError("this implementation assumes equal cardinalities and common G")
    cost_squared = _profile_cost_squared(
        profiles_x.reshape(-1, profiles_x.shape[-1]),
        profiles_y.reshape(-1, profiles_y.shape[-1]),
    )
    return 0.5 * math.sqrt(_uniform_transport_cost_squared(cost_squared))


def _local_orbit_profile_cost_squared(
    profiles_x: np.ndarray, profiles_y: np.ndarray
) -> np.ndarray:
    """Squared W2 costs between all local orbit-profile distributions."""
    n = profiles_x.shape[0]
    output = np.empty((n, n), dtype=float)
    for x in range(n):
        for y in range(n):
            output[x, y] = _uniform_transport_cost_squared(
                _profile_cost_squared(profiles_x[x], profiles_y[y])
            )
    return output


def tlb_g2_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: Sequence[np.ndarray],
    action_y: Sequence[np.ndarray],
) -> float:
    """Compute TLB_2^{G^2} through nested orbit-profile transport."""
    profiles_x = orbit_profiles(distance_x, action_x)
    profiles_y = orbit_profiles(distance_y, action_y)
    if profiles_x.shape != profiles_y.shape:
        raise ValueError("this implementation assumes equal cardinalities and common G")
    outer_cost_squared = _local_orbit_profile_cost_squared(profiles_x, profiles_y)
    return 0.5 * math.sqrt(_uniform_transport_cost_squared(outer_cost_squared))


def all_invariant_lower_bounds_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: Sequence[np.ndarray],
    action_y: Sequence[np.ndarray],
) -> dict[str, float]:
    """Return all five manuscript lower bounds for one pair of spaces."""
    # Validate the isometric actions even though the first three formulas only
    # display the underlying distance matrices.
    _validate_action(_validate_distance(distance_x), action_x)
    _validate_action(_validate_distance(distance_y), action_y)
    return {
        "flb_g": flb_g_p2(distance_x, distance_y),
        "slb_g": slb_g_p2(distance_x, distance_y),
        "tlb_g": tlb_g_p2(distance_x, distance_y),
        "slb_g2": slb_g2_p2(distance_x, distance_y, action_x, action_y),
        "tlb_g2": tlb_g2_p2(distance_x, distance_y, action_x, action_y),
    }
