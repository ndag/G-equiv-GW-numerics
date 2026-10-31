"""Tests for curve generation and C2-equivariant GW matrices."""

from __future__ import annotations

import json

import numpy as np

from planar_c2 import gw as shared_solver
from planar_c2.averaged_cost import (
    c2_profile_matrices,
    solve_averaged_c2_gw,
    averaged_squared_objective,
)
from planar_c2.gw import compute_distance_matrices, solve_ordinary_gw

from planar_c2.curves import (
    ACTION_KEYS,
    CURVE_TYPES,
    Config,
    CurveRecord,
    make_curve_space,
    make_dataset,
    validate_curve,
)


def small_config() -> Config:
    return Config(
        curves_per_type=2,
        points_per_curve=16,
        seed=31,
        max_iterations=35,
        random_restarts=3,
        bootstrap_repetitions=100,
    )


def test_all_curve_types_have_exact_valid_actions() -> None:
    rng = np.random.default_rng(11)
    for base_id, curve_type in enumerate(CURVE_TYPES):
        base = make_curve_space(base_id, curve_type, rng, 24)
        diagnostics = validate_curve(base)
        assert max(diagnostics.values()) < 1e-12
        assert len(base.points) == 24


def test_dataset_is_balanced_factorial_design() -> None:
    bases, records = make_dataset(small_config())
    assert len(bases) == 2 * len(CURVE_TYPES)
    assert len(records) == len(bases) * len(ACTION_KEYS)
    for base in bases:
        selected = [record for record in records if record.base_id == base.base_id]
        assert {record.action for record in selected} == set(ACTION_KEYS)


def test_same_carrier_gw_zero_and_action_changes_c2_gw() -> None:
    config = small_config()
    base = make_curve_space(0, "ellipse", np.random.default_rng(12), 16)
    gw, _ = solve_ordinary_gw(base.distance, base.distance, config.solver())
    same, _ = solve_averaged_c2_gw(
        base.distance,
        base.distance,
        base.actions["reflect-x"],
        base.actions["reflect-x"],
        config.solver(),
    )
    different, _ = solve_averaged_c2_gw(
        base.distance,
        base.distance,
        base.actions["reflect-x"],
        base.actions["reflect-y"],
        config.solver(),
    )
    assert gw < 1e-8
    assert same < 1e-8
    assert different > 1e-3


def test_equal_arclength_sampling_avoids_fixed_points() -> None:
    base = make_curve_space(0, "four-lobed", np.random.default_rng(13), 24)
    for action in base.actions.values():
        assert not np.any(action == np.arange(len(action)))


def test_matrix_pipeline_uses_only_ordinary_starts_and_emits_every_raw_plan(monkeypatch) -> None:
    config = small_config()
    rng = np.random.default_rng(15)
    bases = [make_curve_space(i, curve_type, rng, 16)
             for i, curve_type in enumerate(("ellipse", "pinched-oval"))]
    records = [CurveRecord(3 * base.base_id + action_index, base.base_id,
                           base.family, action)
               for base in bases for action_index, action in enumerate(ACTION_KEYS)]

    def forbidden(*args, **kwargs):
        raise AssertionError("the matrix pipeline called an invariant or legacy optimizer")

    for name in ("_orbits", "_signature_invariant_start", "invariant_vertex",
                 "lift_reduced_coupling", "_c2_oracle", "solve_c2_gw"):
        monkeypatch.setattr(shared_solver, name, forbidden, raising=False)
    ordinary_calls = []
    original_ordinary = shared_solver.solve_ordinary_gw

    def independent_ordinary(dx, dy, solver_config):
        ordinary_calls.append((dx, dy))
        return original_ordinary(dx, dy, solver_config)

    monkeypatch.setattr(shared_solver, "solve_ordinary_gw", independent_ordinary)
    received = []

    def receive_pair(i, j, distance, info):
        received.append((i, j))
        left, right = records[i], records[j]
        bx, by = bases[left.base_id], bases[right.base_id]
        coupling = info["coupling"]
        assert info["final_averaging"] is False
        assert info["number_of_starts"] == 2 + config.random_restarts
        np.testing.assert_allclose(coupling.sum(axis=0), 1.0 / 16.0, atol=2e-14)
        np.testing.assert_allclose(coupling.sum(axis=1), 1.0 / 16.0, atol=2e-14)
        objective = averaged_squared_objective(
            c2_profile_matrices(bx.distance, bx.actions[left.action]),
            c2_profile_matrices(by.distance, by.actions[right.action]), coupling,
        )
        np.testing.assert_allclose(info["objective"], objective, atol=2e-14)
        np.testing.assert_allclose(distance**2, objective / 4.0, atol=2e-14)

    ordinary, group, diagnostics = compute_distance_matrices(
        bases, records, config.solver(), pair_callback=receive_pair
    )
    expected_pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    assert received == expected_pairs
    assert len(ordinary_calls) == 3
    assert diagnostics["averaged_cost_action_pairs"] == len(expected_pairs)
    assert diagnostics["ordinary_initialization_independent_of_action_solver"] is True
    assert diagnostics["ordinary_seeded_with_best_invariant_solution"] is False
    assert diagnostics["final_averaging"] is False
    json.dumps(diagnostics)
    for matrix in (ordinary, group):
        np.testing.assert_array_equal(matrix, matrix.T)
        np.testing.assert_array_equal(np.diag(matrix), np.zeros(6))
    for base in bases:
        selected = [i for i, record in enumerate(records) if record.base_id == base.base_id]
        np.testing.assert_allclose(ordinary[np.ix_(selected, selected)], 0.0, atol=1e-8)
