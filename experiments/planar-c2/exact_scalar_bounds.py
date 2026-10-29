r"""Exact scalar orbit-profile bounds for finite uniform :math:`C_2` spaces.

This module is deliberately independent of the experiment/plotting scripts.
It implements inexpensive, globally exact lower bounds obtained by applying
one-dimensional contractions to the two-coordinate orbit profile

.. math::

    \Omega_X(x,x')=(d_X(x,x'),d_X(x,sx')).

Normalized Haar measure on ``C2`` is used throughout.  Consequently the
profile norm is ``sqrt((a**2 + b**2) / 2)`` and all reported lower bounds
include the manuscript's factor ``1/2``.

The quotient helpers are restricted to free, isometric ``C2`` actions.  In
that setting the quotient measure is uniform.  At order two the quotient
comparison has the factor ``sqrt(2)``, so the functions named
``scaled_quotient_*`` divide the ordinary quotient lower bounds by
``sqrt(2)`` before returning them.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence

import numpy as np


FEATURE_KEYS = (
    "orbit_mean",
    "orbit_rms",
    "fourier_sign",
    "quotient_min",
)


def _validate_distance(
    distance: np.ndarray, *, tolerance: float = 1e-10
) -> np.ndarray:
    matrix = np.asarray(distance, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("distance must be a square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("distance must contain only finite values")
    if np.max(np.abs(matrix - matrix.T)) > tolerance:
        raise ValueError("distance must be symmetric")
    if np.max(np.abs(np.diag(matrix))) > tolerance:
        raise ValueError("distance must vanish on the diagonal")
    if np.min(matrix) < -tolerance:
        raise ValueError("distance must be nonnegative")
    return matrix


def _c2_generator(
    action: np.ndarray | Sequence[np.ndarray],
    size: int,
) -> np.ndarray:
    """Return and validate the generator from either common C2 encoding.

    ``action`` may be the generator permutation itself or the ordered pair
    ``(identity, generator)`` used by :mod:`lower_bounds`.
    """

    array = np.asarray(action, dtype=int)
    identity = np.arange(size)
    if array.shape == (size,):
        generator = array
    elif array.shape == (2, size):
        if not np.array_equal(array[0], identity):
            raise ValueError("a two-row C2 action must list the identity first")
        generator = array[1]
    else:
        raise ValueError(
            "action must be a generator permutation or (identity, generator)"
        )

    if not np.array_equal(np.sort(generator), identity):
        raise ValueError("the C2 generator must be a point permutation")
    if not np.array_equal(generator[generator], identity):
        raise ValueError("the C2 generator must be an involution")
    return generator


def c2_scalar_features(
    distance: np.ndarray,
    action: np.ndarray | Sequence[np.ndarray],
) -> dict[str, np.ndarray]:
    """Return four scalar contractions of every ordered orbit profile.

    If ``a=d(x,x')`` and ``b=d(x,sx')``, the returned ``(n,n)`` arrays are

    ``orbit_mean``
        ``(a+b)/2``.  This is the trivial Fourier component (and the Haar
        mean) because distance profiles are nonnegative.
    ``orbit_rms``
        ``sqrt((a**2+b**2)/2)``, the normalized Haar L2 norm.
    ``fourier_sign``
        ``abs(a-b)/2``, the norm of the sign-isotypic Fourier component.
    ``quotient_min``
        ``min(a,b)/sqrt(2)``.  The ``sqrt(2)`` makes the minimum contraction
        1-Lipschitz for normalized Haar L2 at order two.

    The action need only be a measure-preserving permutation here; it need
    not be isometric.  Uniform measure is implicit.
    """

    matrix = _validate_distance(distance)
    generator = _c2_generator(action, len(matrix))
    a = matrix
    b = matrix[:, generator]
    return {
        "orbit_mean": 0.5 * (a + b),
        "orbit_rms": np.sqrt(0.5 * (a**2 + b**2)),
        "fourier_sign": 0.5 * np.abs(a - b),
        "quotient_min": np.minimum(a, b) / math.sqrt(2.0),
    }


def exact_uniform_w2_1d(left: np.ndarray, right: np.ndarray) -> float:
    """Exact W2 distance between two uniform empirical measures on R.

    The samples may have different cardinalities.  Sorting gives their
    quantile functions; a two-pointer integration computes the exact
    piecewise-constant quantile integral.  No entropic regularization or
    numerical optimal-transport iteration is used.
    """

    x = np.sort(np.asarray(left, dtype=float).ravel())
    y = np.sort(np.asarray(right, dtype=float).ravel())
    if len(x) == 0 or len(y) == 0:
        raise ValueError("uniform empirical measures must be nonempty")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("samples must contain only finite values")

    # This common case is both exact and substantially faster for the
    # experiment's equally sized profile distributions.
    if len(x) == len(y):
        return math.sqrt(max(0.0, float(np.mean((x - y) ** 2))))

    mass_x = 1.0 / len(x)
    mass_y = 1.0 / len(y)
    remaining_x = mass_x
    remaining_y = mass_y
    i = 0
    j = 0
    squared_cost = 0.0
    tolerance = 32.0 * np.finfo(float).eps

    while i < len(x) and j < len(y):
        transported = min(remaining_x, remaining_y)
        squared_cost += transported * float((x[i] - y[j]) ** 2)
        remaining_x -= transported
        remaining_y -= transported

        if remaining_x <= tolerance:
            i += 1
            if i < len(x):
                remaining_x = mass_x
        if remaining_y <= tolerance:
            j += 1
            if j < len(y):
                remaining_y = mass_y

    if i != len(x) or j != len(y):
        raise RuntimeError("quantile integration did not transport unit mass")
    return math.sqrt(max(0.0, squared_cost))


def scalar_quantile_bound_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: np.ndarray | Sequence[np.ndarray],
    action_y: np.ndarray | Sequence[np.ndarray],
    feature: str,
) -> float:
    """Return the exact contracted CSLB at order two for one scalar feature."""

    if feature not in FEATURE_KEYS:
        raise ValueError(f"feature must be one of {FEATURE_KEYS}")
    values_x = c2_scalar_features(distance_x, action_x)[feature]
    values_y = c2_scalar_features(distance_y, action_y)[feature]
    return 0.5 * exact_uniform_w2_1d(values_x, values_y)


def fourier_mean_sign_quantile_bound_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: np.ndarray | Sequence[np.ndarray],
    action_y: np.ndarray | Sequence[np.ndarray],
) -> float:
    """Combine the exact trivial- and sign-Fourier marginal bounds.

    Let ``u=(a+b)/2`` and ``v=abs(a-b)/2``.  The map
    ``(a,b) -> (u,v)`` is 1-Lipschitz from normalized Haar L2 into Euclidean
    two-space (Parseval plus ``||r|-|s|| <= |r-s|``).  For any joint coupling,
    its squared cost is at least the sum of the two optimal marginal squared
    costs.  Therefore

    ``0.5 * sqrt(W2(u_X,u_Y)**2 + W2(v_X,v_Y)**2)``

    is a rigorous lower bound for the full orbit-profile SLB and hence for
    ``C2``-GW.
    """

    features_x = c2_scalar_features(distance_x, action_x)
    features_y = c2_scalar_features(distance_y, action_y)
    mean_w2 = exact_uniform_w2_1d(
        features_x["orbit_mean"], features_y["orbit_mean"]
    )
    sign_w2 = exact_uniform_w2_1d(
        features_x["fourier_sign"], features_y["fourier_sign"]
    )
    return 0.5 * math.hypot(mean_w2, sign_w2)


def c2_distance_change_values(
    distance: np.ndarray,
    action: np.ndarray | Sequence[np.ndarray],
) -> np.ndarray:
    r"""Return the signed single-element distance change for ``C2``.

    If ``s`` denotes the nontrivial element, the returned ``(n,n)`` array is

    .. math::

        a_{X,s}(x,x')=d_X(x,x')-d_X(x,sx').

    Uniform measure is implicit.  The signed empirical law is symmetric:
    applying ``s`` to the second variable changes the sign and preserves the
    product measure.
    """

    matrix = _validate_distance(distance)
    generator = _c2_generator(action, len(matrix))
    return matrix - matrix[:, generator]


def c2_distance_change_radii_p2(
    distance: np.ndarray,
    action: np.ndarray | Sequence[np.ndarray],
) -> np.ndarray:
    r"""Return the local L2 radii of the signed distance change.

    For uniform measure this is

    .. math::

        r_{X,s,2}(x)=\left(\frac1n\sum_{x'}
        |a_{X,s}(x,x')|^2\right)^{1/2}.
    """

    values = c2_distance_change_values(distance, action)
    return np.sqrt(np.mean(values**2, axis=1))


def distance_change_slb_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: np.ndarray | Sequence[np.ndarray],
    action_y: np.ndarray | Sequence[np.ndarray],
) -> float:
    r"""Return the exact signed distance-change bound ``B_{2,s}``.

    .. math::

        B_{2,s}=\frac14 W_2^{\mathbb R}
        ((a_{X,s})_\#\mu_X^{\otimes2},
         (a_{Y,s})_\#\mu_Y^{\otimes2}).

    It is computed exactly by sorting.  For ``C2`` this equals the existing
    sign-Fourier magnitude bound because both signed laws are symmetric.
    Moreover ``B_{2,s} <= SLB_2^{C2^2}``.
    """

    values_x = c2_distance_change_values(distance_x, action_x)
    values_y = c2_distance_change_values(distance_y, action_y)
    return 0.25 * exact_uniform_w2_1d(values_x, values_y)


def distance_change_flb_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: np.ndarray | Sequence[np.ndarray],
    action_y: np.ndarray | Sequence[np.ndarray],
) -> float:
    r"""Return the exact local-radius distance-change bound ``A_{2,s}``.

    .. math::

        A_{2,s}=\frac14 W_2^{\mathbb R}
        ((r_{X,s,2})_\#\mu_X,(r_{Y,s,2})_\#\mu_Y).

    It is a direct lower bound for ``C2``-GW.  We deliberately do not claim
    that it is bounded by the full orbit-profile ``SLB^{C2^2}``.
    """

    radii_x = c2_distance_change_radii_p2(distance_x, action_x)
    radii_y = c2_distance_change_radii_p2(distance_y, action_y)
    return 0.25 * exact_uniform_w2_1d(radii_x, radii_y)


@dataclass(frozen=True)
class C2Quotient:
    """Uniform quotient of a finite metric space by a free isometric C2 action."""

    distance: np.ndarray
    representatives: np.ndarray
    orbit_index: np.ndarray


def c2_uniform_quotient(
    distance: np.ndarray,
    action: np.ndarray | Sequence[np.ndarray],
    *,
    tolerance: float = 1e-10,
) -> C2Quotient:
    """Construct ``(X/C2, d_bar, uniform)`` for a free isometric action.

    The quotient distance is

    ``d_bar([x],[y]) = min(d(x,y), d(x,sy))``.

    Freeness is required so that pushing forward the uniform measure on ``X``
    gives the uniform measure on the returned quotient carrier.
    """

    matrix = _validate_distance(distance, tolerance=tolerance)
    generator = _c2_generator(action, len(matrix))
    identity = np.arange(len(matrix))
    if np.any(generator == identity):
        raise ValueError("the uniform quotient helper requires a free C2 action")
    isometry_residual = float(
        np.max(np.abs(matrix[np.ix_(generator, generator)] - matrix))
    )
    if isometry_residual > tolerance:
        raise ValueError("the quotient metric requires an isometric C2 action")

    representatives: list[int] = []
    orbit_index = np.full(len(matrix), -1, dtype=int)
    for point in range(len(matrix)):
        if orbit_index[point] >= 0:
            continue
        partner = int(generator[point])
        orbit = len(representatives)
        representatives.append(point)
        orbit_index[point] = orbit
        orbit_index[partner] = orbit

    reps = np.asarray(representatives, dtype=int)
    quotient = np.minimum(
        matrix[np.ix_(reps, reps)],
        matrix[np.ix_(reps, generator[reps])],
    )
    quotient = 0.5 * (quotient + quotient.T)
    quotient[np.diag_indices_from(quotient)] = 0.0
    return C2Quotient(quotient, reps, orbit_index)


def scaled_quotient_flb_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: np.ndarray | Sequence[np.ndarray],
    action_y: np.ndarray | Sequence[np.ndarray],
) -> float:
    """Return ``FLB_2(X/C2,Y/C2)/sqrt(2)`` with the manuscript factor 1/2."""

    quotient_x = c2_uniform_quotient(distance_x, action_x).distance
    quotient_y = c2_uniform_quotient(distance_y, action_y).distance
    eccentricity_x = np.sqrt(np.mean(quotient_x**2, axis=1))
    eccentricity_y = np.sqrt(np.mean(quotient_y**2, axis=1))
    return (
        0.5
        / math.sqrt(2.0)
        * exact_uniform_w2_1d(eccentricity_x, eccentricity_y)
    )


def scaled_quotient_slb_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: np.ndarray | Sequence[np.ndarray],
    action_y: np.ndarray | Sequence[np.ndarray],
) -> float:
    """Return ``SLB_2(X/C2,Y/C2)/sqrt(2)`` with the manuscript factor 1/2."""

    quotient_x = c2_uniform_quotient(distance_x, action_x).distance
    quotient_y = c2_uniform_quotient(distance_y, action_y).distance
    return (
        0.5
        / math.sqrt(2.0)
        * exact_uniform_w2_1d(quotient_x, quotient_y)
    )


def all_exact_scalar_bounds_p2(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: np.ndarray | Sequence[np.ndarray],
    action_y: np.ndarray | Sequence[np.ndarray],
    *,
    include_quotient: bool = True,
) -> dict[str, float]:
    """Convenience wrapper returning every exact scalar bound in this module."""

    output = {
        feature: scalar_quantile_bound_p2(
            distance_x, distance_y, action_x, action_y, feature
        )
        for feature in FEATURE_KEYS
    }
    output["fourier_mean_sign"] = fourier_mean_sign_quantile_bound_p2(
        distance_x, distance_y, action_x, action_y
    )
    if include_quotient:
        output["scaled_quotient_flb"] = scaled_quotient_flb_p2(
            distance_x, distance_y, action_x, action_y
        )
        output["scaled_quotient_slb"] = scaled_quotient_slb_p2(
            distance_x, distance_y, action_x, action_y
        )
    return output
