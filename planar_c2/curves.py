"""Synthetic planar curves, their C2 actions, and classification rules."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .gw import SolverConfig


ACTION_KEYS = ("reflect-x", "reflect-y", "half-turn")


ACTION_FORMULAS = {
    "reflect-x": r"$(x,y)\mapsto(-x,y)$",
    "reflect-y": r"$(x,y)\mapsto(x,-y)$",
    "half-turn": r"$(x,y)\mapsto(-x,-y)$",
}


ACTION_COLORS = {
    "reflect-x": "#4C78A8",
    "reflect-y": "#F58518",
    "half-turn": "#54A24B",
}


CURVE_TYPES = ("ellipse", "superellipse", "pinched-oval", "four-lobed")


@dataclass(frozen=True)
class Config:
    curves_per_type: int = 5
    points_per_curve: int = 24
    seed: int = 20260828
    max_iterations: int = 45
    random_restarts: int = 10
    bootstrap_repetitions: int = 4000

    def __post_init__(self) -> None:
        if self.curves_per_type < 2:
            raise ValueError("curves_per_type must be at least two")
        if self.points_per_curve < 16 or self.points_per_curve % 4:
            raise ValueError("points_per_curve must be a multiple of four and at least 16")

    def solver(self) -> SolverConfig:
        return SolverConfig(
            seed=self.seed,
            max_iterations=self.max_iterations,
            random_restarts=self.random_restarts,
        )


@dataclass
class CurveSpace:
    base_id: int
    family: str
    parameters: dict[str, float]
    points: np.ndarray
    distance: np.ndarray
    actions: dict[str, np.ndarray]


@dataclass(frozen=True)
class CurveRecord:
    object_id: int
    base_id: int
    family: str
    action: str


def dense_curve(
    curve_type: str, theta: np.ndarray, parameters: dict[str, float]
) -> np.ndarray:
    """Evaluate one first-quadrant curve parameterization."""
    a, b = parameters["a"], parameters["b"]
    cosine = np.cos(theta)
    sine = np.sin(theta)
    if curve_type == "ellipse":
        x, y = a * cosine, b * sine
    elif curve_type == "superellipse":
        exponent = 2.0 / parameters["power"]
        x, y = a * cosine**exponent, b * sine**exponent
    elif curve_type == "pinched-oval":
        # Indent the vertical tips while retaining the two lateral lobes.
        x = a * cosine
        y = b * sine * (1.0 - parameters["amplitude"] * sine**2)
    elif curve_type == "four-lobed":
        radius = 1.0 + parameters["amplitude"] * np.cos(4.0 * theta)
        x, y = a * radius * cosine, b * radius * sine
    else:
        raise ValueError(f"unknown curve type: {curve_type}")
    return np.column_stack([x, y])


def sample_quadrant_equal_arclength(
    curve_type: str, parameters: dict[str, float], count: int
) -> np.ndarray:
    """Sample the midpoint of each equal-length arc in one quadrant."""
    theta = np.linspace(0.0, np.pi / 2.0, 4097)
    dense = dense_curve(curve_type, theta, parameters)
    edge_length = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(edge_length)]
    targets = (np.arange(count, dtype=float) + 0.5) * cumulative[-1] / count
    output = np.empty((count, 2), dtype=float)
    for coordinate in range(2):
        output[:, coordinate] = np.interp(targets, cumulative, dense[:, coordinate])
    return output


def curve_parameters(
    curve_type: str, rng: np.random.Generator
) -> dict[str, float]:
    """Draw mild within-type variation while retaining a horizontal major axis."""
    if curve_type == "ellipse":
        return {
            "a": float(1.52 * np.exp(rng.normal(0.0, 0.035))),
            "b": float(1.00 * np.exp(rng.normal(0.0, 0.025))),
            "power": 2.0,
            "amplitude": 0.0,
        }
    if curve_type == "superellipse":
        return {
            "a": float(1.42 * np.exp(rng.normal(0.0, 0.035))),
            "b": float(1.00 * np.exp(rng.normal(0.0, 0.025))),
            "power": float(4.0 + rng.normal(0.0, 0.18)),
            "amplitude": 0.0,
        }
    if curve_type == "pinched-oval":
        return {
            "a": float(1.18 * np.exp(rng.normal(0.0, 0.03))),
            "b": float(1.28 * np.exp(rng.normal(0.0, 0.025))),
            "power": 2.0,
            "amplitude": float(0.58 + rng.normal(0.0, 0.018)),
        }
    if curve_type == "four-lobed":
        return {
            "a": float(1.18 * np.exp(rng.normal(0.0, 0.03))),
            "b": float(1.00 * np.exp(rng.normal(0.0, 0.025))),
            "power": 2.0,
            "amplitude": float(0.28 + rng.normal(0.0, 0.012)),
        }
    raise ValueError(curve_type)


def permutation_from_transform(points: np.ndarray, signs: tuple[int, int]) -> np.ndarray:
    transformed = points * np.asarray(signs, dtype=float)
    costs = cdist(transformed, points)
    permutation = np.argmin(costs, axis=1)
    residual = costs[np.arange(len(points)), permutation]
    if np.max(residual) > 1e-10 or len(np.unique(permutation)) != len(points):
        raise RuntimeError("coordinate action did not induce a permutation")
    return permutation.astype(int)


def make_curve_space(
    base_id: int,
    curve_type: str,
    rng: np.random.Generator,
    points_per_curve: int,
) -> CurveSpace:
    parameters = curve_parameters(curve_type, rng)
    quadrant = sample_quadrant_equal_arclength(
        curve_type, parameters, points_per_curve // 4
    )
    points = np.vstack(
        [
            quadrant * np.asarray([sx, sy], dtype=float)
            for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
    )
    points = points[rng.permutation(len(points))]
    distance = cdist(points, points)
    distance /= float(np.max(distance))
    actions = {
        "reflect-x": permutation_from_transform(points, (-1, 1)),
        "reflect-y": permutation_from_transform(points, (1, -1)),
        "half-turn": permutation_from_transform(points, (-1, -1)),
    }
    return CurveSpace(base_id, curve_type, parameters, points, distance, actions)


def make_dataset(config: Config) -> tuple[list[CurveSpace], list[CurveRecord]]:
    rng = np.random.default_rng(config.seed)
    bases: list[CurveSpace] = []
    records: list[CurveRecord] = []
    for curve_type in CURVE_TYPES:
        for _ in range(config.curves_per_type):
            base_id = len(bases)
            base = make_curve_space(
                base_id, curve_type, rng, config.points_per_curve
            )
            bases.append(base)
            for action in ACTION_KEYS:
                records.append(
                    CurveRecord(len(records), base_id, curve_type, action)
                )
    return bases, records


def validate_curve(base: CurveSpace, tolerance: float = 2e-10) -> dict[str, float]:
    n = len(base.points)
    diagnostics: dict[str, float] = {}
    if base.distance.shape != (n, n) or np.max(np.abs(base.distance - base.distance.T)) > tolerance:
        raise ValueError("invalid curve metric")
    for action_name, action in base.actions.items():
        if not np.array_equal(action[action], np.arange(n)):
            raise ValueError(f"{action_name} is not an involution")
        if np.any(action == np.arange(n)):
            raise ValueError(f"{action_name} has fixed sampled points")
        residual = float(
            np.max(np.abs(base.distance[np.ix_(action, action)] - base.distance))
        )
        if residual > tolerance:
            raise ValueError(f"{action_name} does not act isometrically")
        diagnostics[f"{action_name}_isometry_residual"] = residual
    return diagnostics


def leave_curve_type_out_predictions(
    distance: np.ndarray,
    records: list[CurveRecord],
    neighbors_per_class: int = 3,
) -> list[str]:
    predictions: list[str] = []
    for i, query in enumerate(records):
        scores = []
        for action in ACTION_KEYS:
            candidates = [
                distance[i, j]
                for j, reference in enumerate(records)
                if reference.family != query.family and reference.action == action
            ]
            scores.append(float(np.mean(np.sort(candidates)[:neighbors_per_class])))
        predictions.append(ACTION_KEYS[int(np.argmin(scores))])
    return predictions


def curve_outline(points: np.ndarray) -> np.ndarray:
    order = np.argsort(np.arctan2(points[:, 1], points[:, 0]))
    ordered = points[order]
    return np.vstack([ordered, ordered[:1]])


def write_manifest(
    bases: list[CurveSpace], records: list[CurveRecord], output_dir: Path
) -> None:
    with (output_dir / "objects.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "object_id",
                "base_id",
                "curve_type",
                "action_class",
                "a",
                "b",
                "power",
                "amplitude",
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
                    parameters["power"],
                    parameters["amplitude"],
                ]
            )
