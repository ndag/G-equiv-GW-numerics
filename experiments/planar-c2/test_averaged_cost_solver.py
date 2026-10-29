"""Independent tensor and solver checks for unrestricted averaged-cost C2-GW.

The dense costs below deliberately use all four group-coordinate pairs.  The
nonisometric examples prevent an isometry-only simplification from passing.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

# Importing the experiment establishes the existing solver's import path.
from planar_curve_experiment import SolverConfig
import c2_action_shapes as existing_solver
import averaged_cost_solver as averaged_solver
from averaged_cost_solver import (
    average_coupling,
    c2_profile_matrices,
    exact_quadratic_step,
    _ordinary_uniform_oracle,
    solve_averaged_c2_gw,
    zgw_gradient,
    zgw_squared_objective,
)


def _dense_profile_objective(
    profiles_x: np.ndarray, profiles_y: np.ndarray, coupling: np.ndarray
) -> float:
    cost = np.mean(
        (
            profiles_x[:, :, None, :, None]
            - profiles_y[:, None, :, None, :]
        )
        ** 2,
        axis=0,
    )
    return float(np.einsum("ij,kl,ijkl->", coupling, coupling, cost))


def _dense_base_objective(
    distance_x: np.ndarray, distance_y: np.ndarray, coupling: np.ndarray
) -> float:
    cost = (
        distance_x[:, None, :, None] - distance_y[None, :, None, :]
    ) ** 2
    return float(np.einsum("ij,kl,ijkl->", coupling, coupling, cost))


def _literal_averaged_tensor(
    distance_x: np.ndarray,
    distance_y: np.ndarray,
    action_x: np.ndarray,
    action_y: np.ndarray,
) -> np.ndarray:
    base_cost = (
        distance_x[:, None, :, None] - distance_y[None, :, None, :]
    ) ** 2
    group_x = (np.arange(len(action_x)), action_x)
    group_y = (np.arange(len(action_y)), action_y)
    averaged_cost = np.zeros_like(base_cost)
    for g in range(2):
        for h in range(2):
            averaged_cost += base_cost[
                np.ix_(group_x[g], group_y[g], group_x[h], group_y[h])
            ] / 4.0
    return averaged_cost


def _nonisometric_example() -> tuple[np.ndarray, ...]:
    points_x = np.asarray([0.0, 1.0, 4.0, 10.0])
    points_y = np.asarray([0.0, 2.0, 3.0, 8.0])
    distance_x = abs(points_x[:, None] - points_x[None, :]) / 10.0
    distance_y = abs(points_y[:, None] - points_y[None, :]) / 8.0
    action_x = np.asarray([1, 0, 3, 2])
    action_y = np.asarray([2, 3, 0, 1])
    coupling = 0.35 * existing_solver.permutation_coupling(
        np.arange(4)
    ) + 0.65 * np.full((4, 4), 1.0 / 16.0)
    return distance_x, distance_y, action_x, action_y, coupling


def _rectangle_example() -> tuple[np.ndarray, ...]:
    points = np.asarray([[-2.0, -1.0], [-2.0, 1.0], [2.0, -1.0], [2.0, 1.0]])
    difference = points[:, None, :] - points[None, :, :]
    distance = np.linalg.norm(difference, axis=-1) / np.sqrt(20.0)
    action_x = np.asarray([2, 3, 0, 1])
    action_y = np.asarray([1, 0, 3, 2])
    return distance, action_x, action_y


def _config() -> SolverConfig:
    return SolverConfig(
        bases_per_family=2,
        seed=19,
        max_iterations=35,
        random_restarts=2,
        bootstrap_repetitions=100,
    )


def test_profiles_keep_all_four_coordinates_for_nonisometric_actions() -> None:
    distance_x, distance_y, action_x, action_y, _ = _nonisometric_example()
    for distance, action in ((distance_x, action_x), (distance_y, action_y)):
        profiles = c2_profile_matrices(distance, action)
        assert profiles.shape == (4, len(distance), len(distance))
        np.testing.assert_array_equal(profiles[0], distance)
        np.testing.assert_array_equal(profiles[1], distance[:, action])
        np.testing.assert_array_equal(profiles[2], distance[action, :])
        np.testing.assert_array_equal(profiles[3], distance[np.ix_(action, action)])
        assert not np.allclose(profiles[0], profiles[3])
        assert not np.allclose(profiles[1], profiles[2])


def test_averaged_objective_matches_literal_tensor_and_projected_coupling() -> None:
    distance_x, distance_y, action_x, action_y, coupling = _nonisometric_example()
    profiles_x = c2_profile_matrices(distance_x, action_x)
    profiles_y = c2_profile_matrices(distance_y, action_y)
    cost = _literal_averaged_tensor(distance_x, distance_y, action_x, action_y)
    literal_objective = float(np.einsum("ij,kl,ijkl->", coupling, coupling, cost))
    averaged = average_coupling(coupling, action_x, action_y)
    assert np.max(abs(coupling - averaged)) > 1e-3
    np.testing.assert_allclose(
        zgw_squared_objective(profiles_x, profiles_y, coupling),
        literal_objective,
        atol=2e-15,
        rtol=2e-14,
    )
    np.testing.assert_allclose(
        literal_objective,
        _dense_base_objective(distance_x, distance_y, averaged),
        atol=2e-15,
        rtol=2e-14,
    )
    np.testing.assert_allclose(
        zgw_squared_objective(profiles_x, profiles_y, averaged),
        literal_objective,
        atol=2e-15,
        rtol=2e-14,
    )


def test_averaging_preserves_invariant_nonuniform_marginals_and_is_idempotent() -> None:
    action_x = np.asarray([1, 0, 3, 2])
    action_y = np.asarray([1, 0, 3, 2, 5, 4])
    mass_x = np.asarray([0.1, 0.1, 0.4, 0.4])
    mass_y = np.asarray([0.1, 0.1, 0.15, 0.15, 0.25, 0.25])
    perturbation = np.random.default_rng(8).normal(size=(4, 6))
    perturbation -= perturbation.mean(axis=0, keepdims=True)
    perturbation -= perturbation.mean(axis=1, keepdims=True)
    coupling = np.outer(mass_x, mass_y) + 0.001 * perturbation
    assert np.min(coupling) > 0.0
    averaged = average_coupling(coupling, action_x, action_y)
    assert np.min(averaged) >= 0.0
    np.testing.assert_allclose(averaged.sum(axis=1), mass_x, atol=2e-16, rtol=0.0)
    np.testing.assert_allclose(averaged.sum(axis=0), mass_y, atol=2e-16, rtol=0.0)
    np.testing.assert_allclose(
        averaged, averaged[np.ix_(action_x, action_y)], atol=0.0, rtol=0.0
    )
    np.testing.assert_allclose(
        average_coupling(averaged, action_x, action_y), averaged, atol=0.0, rtol=0.0
    )


def test_averaging_also_handles_actions_with_fixed_points() -> None:
    coupling = np.random.default_rng(9).uniform(size=(4, 4))
    action_x = np.asarray([1, 0, 2, 3])
    action_y = np.asarray([1, 0, 3, 2])
    expected = 0.5 * (coupling + coupling[np.ix_(action_x, action_y)])
    np.testing.assert_array_equal(average_coupling(coupling, action_x, action_y), expected)


def test_general_nonsymmetric_profile_objective_matches_dense_tensor() -> None:
    rng = np.random.default_rng(22)
    profiles_x = rng.normal(size=(4, 3, 3))
    profiles_y = rng.normal(size=(4, 4, 4))
    coupling = rng.uniform(size=(3, 4))
    coupling /= coupling.sum()
    assert not np.allclose(profiles_x, profiles_x.swapaxes(1, 2))
    np.testing.assert_allclose(
        zgw_squared_objective(profiles_x, profiles_y, coupling),
        _dense_profile_objective(profiles_x, profiles_y, coupling),
        atol=2e-14,
        rtol=2e-14,
    )


@pytest.mark.parametrize("preserve_marginals", [True, False])
def test_full_gradient_matches_nonsymmetric_finite_differences(
    preserve_marginals: bool,
) -> None:
    rng = np.random.default_rng(23)
    profiles_x = rng.normal(size=(4, 3, 3))
    profiles_y = rng.normal(size=(4, 4, 4))
    coupling = np.full((3, 4), 1.0 / 12.0)
    direction = rng.normal(size=coupling.shape)
    if preserve_marginals:
        direction -= direction.mean(axis=0, keepdims=True)
        direction -= direction.mean(axis=1, keepdims=True)
    epsilon = 1e-6
    numerical = (
        _dense_profile_objective(profiles_x, profiles_y, coupling + epsilon * direction)
        - _dense_profile_objective(
            profiles_x, profiles_y, coupling - epsilon * direction
        )
    ) / (2.0 * epsilon)
    analytic = float(np.sum(zgw_gradient(profiles_x, profiles_y, coupling) * direction))
    np.testing.assert_allclose(analytic, numerical, atol=3e-9, rtol=3e-9)


def test_gradient_of_literal_averaged_cost_is_invariant() -> None:
    distance_x, distance_y, action_x, action_y, coupling = _nonisometric_example()
    gradient = zgw_gradient(
        c2_profile_matrices(distance_x, action_x),
        c2_profile_matrices(distance_y, action_y),
        coupling,
    )
    np.testing.assert_allclose(
        gradient, gradient[np.ix_(action_x, action_y)], atol=2e-15, rtol=2e-14
    )


@pytest.mark.parametrize(
    "source_kernel,initial,endpoint,expected_step",
    [
        (
            np.eye(2),
            np.eye(2) / 2.0,
            (np.ones((2, 2)) - np.eye(2)) / 2.0,
            0.5,
        ),
        (
            np.ones((2, 2)) - np.eye(2),
            np.full((2, 2), 0.25),
            np.eye(2) / 2.0,
            1.0,
        ),
        (
            np.ones((2, 2)) - np.eye(2),
            np.eye(2) / 2.0,
            np.full((2, 2), 0.25),
            0.0,
        ),
    ],
)
def test_exact_step_covers_interior_and_boundary_minima(
    source_kernel: np.ndarray,
    initial: np.ndarray,
    endpoint: np.ndarray,
    expected_step: float,
) -> None:
    profiles_x = np.repeat(source_kernel[None, :, :], 4, axis=0)
    profiles_y = np.repeat((np.ones((2, 2)) - np.eye(2))[None, :, :], 4, axis=0)
    direction = endpoint - initial
    step = exact_quadratic_step(profiles_x, profiles_y, initial, direction)
    np.testing.assert_allclose(step, expected_step, atol=2e-14, rtol=0.0)
    result = _dense_profile_objective(profiles_x, profiles_y, initial + step * direction)
    samples = [
        _dense_profile_objective(profiles_x, profiles_y, initial + alpha * direction)
        for alpha in np.linspace(0.0, 1.0, 101)
    ]
    assert result <= min(samples) + 2e-14
    assert result <= samples[0] + 2e-14


def test_exact_step_matches_dense_quadratic_for_nonsymmetric_profiles() -> None:
    rng = np.random.default_rng(24)
    for _ in range(8):
        profiles_x = rng.normal(size=(4, 4, 4))
        profiles_y = rng.normal(size=(4, 4, 4))
        initial = np.full((4, 4), 1.0 / 16.0)
        endpoint = existing_solver.permutation_coupling(rng.permutation(4))
        direction = endpoint - initial
        f0 = _dense_profile_objective(profiles_x, profiles_y, initial)
        f1 = _dense_profile_objective(profiles_x, profiles_y, endpoint)
        fhalf = _dense_profile_objective(
            profiles_x, profiles_y, initial + 0.5 * direction
        )
        quadratic = 2.0 * (f0 + f1 - 2.0 * fhalf)
        linear = f1 - f0 - quadratic
        candidates = [0.0, 1.0]
        if quadratic > 1e-14:
            candidates.append(float(np.clip(-linear / (2.0 * quadratic), 0.0, 1.0)))
        expected_value = min(f0 + linear * alpha + quadratic * alpha**2 for alpha in candidates)
        step = exact_quadratic_step(profiles_x, profiles_y, initial, direction)
        assert 0.0 <= step <= 1.0
        result = _dense_profile_objective(profiles_x, profiles_y, initial + step * direction)
        np.testing.assert_allclose(result, expected_value, atol=3e-14, rtol=3e-14)
        assert result <= f0 + 3e-14


def _poison_invariant_helpers(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("an invariant initialization or optimization helper was called")

    for name in ("_orbits", "_signature_invariant_start", "invariant_vertex",
                 "lift_reduced_coupling", "_c2_oracle"):
        monkeypatch.setattr(existing_solver, name, forbidden)


def test_generic_starts_are_ordinary_feasible_deterministic_and_not_all_invariant(
    monkeypatch,
) -> None:
    distance_x, distance_y, action_x, action_y, _ = _nonisometric_example()
    _poison_invariant_helpers(monkeypatch)
    config = _config()
    starts = existing_solver.ordinary_uniform_starts(distance_x, distance_y, config)
    repeated = existing_solver.ordinary_uniform_starts(distance_x, distance_y, config)
    assert len(starts) == 2 + config.random_restarts
    np.testing.assert_array_equal(starts[1], np.full((4, 4), 1.0 / 16.0))
    for index, (start, again) in enumerate(zip(starts, repeated, strict=True)):
        np.testing.assert_array_equal(start, again)
        assert start.min() >= 0.0
        np.testing.assert_allclose(start.sum(axis=0), 0.25, atol=1e-15)
        np.testing.assert_allclose(start.sum(axis=1), 0.25, atol=1e-15)
        if index != 1:
            assert np.count_nonzero(start) == 4
    assert any(
        np.max(abs(start - start[np.ix_(action_x, action_y)])) > 1e-3
        for start in starts
    )


def test_hungarian_oracle_minimizes_over_all_ordinary_permutations() -> None:
    cost = np.random.default_rng(25).normal(size=(4, 4))
    vertex = _ordinary_uniform_oracle(cost)
    exhaustive_minimum = min(
        np.sum(cost * existing_solver.permutation_coupling(np.asarray(mapping)))
        for mapping in permutations(range(4))
    )
    np.testing.assert_allclose(np.sum(cost * vertex), exhaustive_minimum, atol=1e-15)
    np.testing.assert_allclose(vertex.sum(axis=0), 0.25, atol=1e-15)
    np.testing.assert_allclose(vertex.sum(axis=1), 0.25, atol=1e-15)


def test_solver_returns_raw_noninvariant_iterate_without_final_averaging(monkeypatch) -> None:
    distance_x, distance_y, action_x, action_y, raw = _nonisometric_example()
    _poison_invariant_helpers(monkeypatch)

    def forbidden_projection(*args, **kwargs):
        raise AssertionError("the optimizer must not average its output")

    def return_raw(profiles_x, profiles_y, initial, config):
        objective = zgw_squared_objective(profiles_x, profiles_y, raw)
        return objective, raw.copy(), 0.0, [objective]

    monkeypatch.setattr(averaged_solver, "average_coupling", forbidden_projection)
    monkeypatch.setattr(averaged_solver, "_frank_wolfe", return_raw)
    distance, info = solve_averaged_c2_gw(
        distance_x, distance_y, action_x, action_y, _config()
    )
    np.testing.assert_array_equal(info["coupling"], raw)
    assert info["equivariance_residual"] > 1e-3
    assert info["final_averaging"] is False
    assert info["optimization_domain"] == "all ordinary uniform couplings"
    np.testing.assert_allclose(distance**2, info["objective"] / 4.0, atol=1e-15)


@pytest.mark.parametrize("same_action", [True, False])
def test_full_solver_returns_raw_feasible_coupling_and_averaged_objective(
    same_action: bool, monkeypatch,
) -> None:
    distance, action_x, alternate_action = _rectangle_example()
    action_y = action_x if same_action else alternate_action
    _poison_invariant_helpers(monkeypatch)
    result_distance, information = solve_averaged_c2_gw(
        distance, distance, action_x, action_y, _config()
    )
    coupling = information["coupling"]
    assert coupling.shape == distance.shape
    assert np.min(coupling) >= -1e-14
    np.testing.assert_array_equal(coupling, information["unrestricted_coupling"])
    np.testing.assert_allclose(coupling.sum(axis=0), 0.25, atol=2e-14, rtol=0.0)
    np.testing.assert_allclose(coupling.sum(axis=1), 0.25, atol=2e-14, rtol=0.0)
    cost = _literal_averaged_tensor(distance, distance, action_x, action_y)
    dense_objective = float(np.einsum("ij,kl,ijkl->", coupling, coupling, cost))
    np.testing.assert_allclose(information["objective"], dense_objective, atol=3e-14)
    np.testing.assert_allclose(result_distance**2, information["objective"] / 4.0, atol=2e-14)
    assert information["number_of_starts"] == 2 + _config().random_restarts
    assert information["fw_gap"] >= -2e-14
    assert information["elapsed_seconds"] >= 0.0
    for key in ("source_marginal_residual", "target_marginal_residual",
                "monotonicity_residual", "objective_recomputation_residual"):
        assert information[key] <= 3e-14
    if same_action:
        assert result_distance < 1e-8
    else:
        assert result_distance > 1e-3


def test_compatibility_solver_delegates_without_orbit_restrictions(monkeypatch) -> None:
    distance_x, distance_y, _, action_y, _ = _nonisometric_example()
    action_x = np.asarray([1, 0, 2, 3])
    _poison_invariant_helpers(monkeypatch)
    direct, direct_info = solve_averaged_c2_gw(
        distance_x, distance_y, action_x, action_y, _config()
    )
    legacy_name, information = existing_solver.solve_c2_gw(
        distance_x, distance_y, action_x, action_y, _config()
    )
    assert direct == legacy_name
    np.testing.assert_array_equal(direct_info["coupling"], information["coupling"])
    assert information["final_averaging"] is False
