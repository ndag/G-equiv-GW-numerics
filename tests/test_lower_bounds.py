"""Exact-value and hierarchy tests for the invariant lower bounds."""

from __future__ import annotations

import math

import numpy as np

from planar_c2.lower_bounds import (
    all_invariant_lower_bounds_p2,
    c2_action,
    flb_g_p2,
    slb_g2_p2,
    slb_g_p2,
    tlb_g2_p2,
    tlb_g_p2,
)
from planar_c2.curves import make_curve_space


def test_identical_g_spaces_have_zero_bounds() -> None:
    base = make_curve_space(0, "ellipse", np.random.default_rng(7), 16)
    action = c2_action(base.actions["reflect-x"])
    bounds = all_invariant_lower_bounds_p2(
        base.distance, base.distance, action, action
    )
    assert max(abs(value) for value in bounds.values()) < 1e-12


def test_manuscript_four_point_action_example() -> None:
    distance = np.ones((4, 4), dtype=float) - np.eye(4)
    action_x = c2_action(np.asarray([1, 0, 2, 3]))
    action_y = c2_action(np.asarray([1, 0, 3, 2]))
    expected = 0.5 * math.sqrt(1.0 / 8.0)
    assert abs(slb_g2_p2(distance, distance, action_x, action_y) - expected) < 1e-12
    assert abs(tlb_g2_p2(distance, distance, action_x, action_y) - expected) < 1e-12
    assert flb_g_p2(distance, distance) == 0.0
    assert slb_g_p2(distance, distance) == 0.0
    assert tlb_g_p2(distance, distance) == 0.0


def test_isometric_lower_bound_hierarchy_on_planar_curves() -> None:
    rng = np.random.default_rng(17)
    left = make_curve_space(0, "ellipse", rng, 16)
    right = make_curve_space(1, "pinched-oval", rng, 16)
    bounds = all_invariant_lower_bounds_p2(
        left.distance,
        right.distance,
        c2_action(left.actions["reflect-x"]),
        c2_action(right.actions["half-turn"]),
    )
    tolerance = 1e-12
    assert bounds["flb_g"] <= bounds["tlb_g"] + tolerance
    assert bounds["tlb_g"] <= bounds["tlb_g2"] + tolerance
    assert bounds["slb_g"] <= bounds["slb_g2"] + tolerance
    assert bounds["slb_g2"] <= bounds["tlb_g2"] + tolerance
