"""Focused tests for the exact scalar C2 orbit-profile lower bounds."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from planar_c2.scalar_bounds import (
    FEATURE_KEYS,
    all_exact_scalar_bounds_p2,
    c2_scalar_features,
    c2_distance_change_radii_p2,
    c2_distance_change_values,
    distance_change_flb_p2,
    distance_change_slb_p2,
    c2_uniform_quotient,
    exact_uniform_w2_1d,
    fourier_mean_sign_quantile_bound_p2,
    scalar_quantile_bound_p2,
    scaled_quotient_flb_p2,
    scaled_quotient_slb_p2,
)
from planar_c2.lower_bounds import c2_action, slb_g2_p2


def rectangle_space() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(
        [
            [-2.0, -1.0],
            [2.0, -1.0],
            [2.0, 1.0],
            [-2.0, 1.0],
        ]
    )
    distance = cdist(points, points)
    reflect_left_right = np.asarray([1, 0, 3, 2])
    reflect_top_bottom = np.asarray([3, 2, 1, 0])
    return distance, reflect_left_right, reflect_top_bottom


def test_scalar_features_have_the_stated_c2_formulas() -> None:
    distance = np.asarray(
        [
            [0.0, 1.0, 2.0, 1.0],
            [1.0, 0.0, 1.0, 2.0],
            [2.0, 1.0, 0.0, 1.0],
            [1.0, 2.0, 1.0, 0.0],
        ]
    )
    generator = np.asarray([2, 3, 0, 1])
    features = c2_scalar_features(distance, generator)

    assert tuple(features) == FEATURE_KEYS
    assert features["orbit_mean"][0, 0] == 1.0
    assert features["orbit_rms"][0, 0] == math.sqrt(2.0)
    assert features["fourier_sign"][0, 0] == 1.0
    assert features["quotient_min"][0, 0] == 0.0

    assert features["orbit_mean"][0, 1] == 1.0
    assert features["orbit_rms"][0, 1] == 1.0
    assert features["fourier_sign"][0, 1] == 0.0
    assert features["quotient_min"][0, 1] == 1.0 / math.sqrt(2.0)


def test_distance_change_has_symmetric_law_and_stated_local_radius() -> None:
    distance, generator, _ = rectangle_space()
    values = c2_distance_change_values(distance, generator)
    radii = c2_distance_change_radii_p2(distance, generator)

    assert np.allclose(values[:, generator], -values)
    assert np.allclose(np.sort(values.ravel()), -np.sort(values.ravel())[::-1])
    assert np.allclose(radii, np.sqrt(np.mean(values**2, axis=1)))


def test_distance_change_slb_equals_c2_sign_fourier_bound() -> None:
    distance, action_x, action_y = rectangle_space()
    direct = distance_change_slb_p2(
        distance, distance, action_x, action_y
    )
    fourier = scalar_quantile_bound_p2(
        distance, distance, action_x, action_y, "fourier_sign"
    )
    assert abs(direct - fourier) < 1e-12


def test_distance_change_bounds_vanish_on_identical_g_spaces() -> None:
    distance, generator, _ = rectangle_space()
    assert distance_change_flb_p2(
        distance, distance, generator, generator
    ) < 1e-12
    assert distance_change_slb_p2(
        distance, distance, generator, generator
    ) < 1e-12


def test_exact_uniform_w2_uses_sorted_quantiles() -> None:
    assert exact_uniform_w2_1d(np.asarray([2.0, 0.0]), np.asarray([3.0, 1.0])) == 1.0
    assert abs(
        exact_uniform_w2_1d(np.asarray([0.0]), np.asarray([2.0, 0.0]))
        - math.sqrt(2.0)
    ) < 1e-12
    with pytest.raises(ValueError):
        exact_uniform_w2_1d(np.asarray([]), np.asarray([0.0]))


def test_every_scalar_bound_vanishes_on_identical_g_spaces() -> None:
    distance, generator, _ = rectangle_space()
    bounds = all_exact_scalar_bounds_p2(
        distance, distance, generator, c2_action(generator)
    )
    assert max(abs(value) for value in bounds.values()) < 1e-12


def test_scalar_and_combined_bounds_lie_below_full_orbit_profile_slb() -> None:
    distance, action_x, action_y = rectangle_space()
    full = slb_g2_p2(
        distance,
        distance,
        c2_action(action_x),
        c2_action(action_y),
    )
    scalar = [
        scalar_quantile_bound_p2(
            distance, distance, action_x, action_y, feature
        )
        for feature in FEATURE_KEYS
    ]
    combined = fourier_mean_sign_quantile_bound_p2(
        distance, distance, action_x, action_y
    )
    assert full > 0.0
    assert max((*scalar, combined)) <= full + 1e-12
    assert combined + 1e-12 >= max(
        scalar_quantile_bound_p2(
            distance, distance, action_x, action_y, "orbit_mean"
        ),
        scalar_quantile_bound_p2(
            distance, distance, action_x, action_y, "fourier_sign"
        ),
    )


def test_free_isometric_quotient_and_scaled_bounds() -> None:
    distance, action_x, action_y = rectangle_space()
    quotient_x = c2_uniform_quotient(distance, action_x)
    quotient_y = c2_uniform_quotient(distance, action_y)

    assert quotient_x.distance.shape == (2, 2)
    assert quotient_y.distance.shape == (2, 2)
    assert np.all(np.bincount(quotient_x.orbit_index) == 2)
    assert np.all(np.bincount(quotient_y.orbit_index) == 2)
    assert abs(quotient_x.distance[0, 1] - 2.0) < 1e-12
    assert abs(quotient_y.distance[0, 1] - 4.0) < 1e-12

    quotient_flb = scaled_quotient_flb_p2(
        distance, distance, action_x, action_y
    )
    quotient_slb = scaled_quotient_slb_p2(
        distance, distance, action_x, action_y
    )
    scaled_min = scalar_quantile_bound_p2(
        distance, distance, action_x, action_y, "quotient_min"
    )
    assert quotient_flb > 0.0
    assert quotient_slb > 0.0
    assert abs(quotient_slb - scaled_min) < 1e-12


def test_quotient_rejects_fixed_points_and_nonisometries() -> None:
    distance, free_action, _ = rectangle_space()
    with pytest.raises(ValueError, match="free"):
        c2_uniform_quotient(distance, np.arange(len(distance)))

    nonisometric_distance = distance.copy()
    nonisometric_distance[0, 2] = nonisometric_distance[2, 0] = 5.0
    with pytest.raises(ValueError, match="isometric"):
        c2_uniform_quotient(nonisometric_distance, free_action)
