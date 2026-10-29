#!/usr/bin/env python3
"""Action-classification benchmark on easy-to-visualize planar curves.

Every latent curve is copied with three actions of G=C2: reflection through the
y-axis, reflection through the x-axis, and a half-turn.  The finite carrier,
Euclidean metric, and uniform measure are identical in the three copies.  Only
the designated action changes.

Each action class contains ellipses, superellipses, pinched ovals, and
four-lobed curves.  Curve type is a nuisance factor, not the target class.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import ScaledTranslation
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import cdist, squareform


HERE = Path(__file__).resolve().parent
from c2_action_shapes import (
    Config as SolverConfig,
    accuracy,
    bootstrap_accuracy_difference,
    classical_mds,
    compute_distance_matrices,
    nearest_class_mean_predictions,
    separation_auc,
    solve_c2_gw,
    solve_ordinary_gw,
)


ACTION_KEYS = ("reflect-x", "reflect-y", "half-turn")
ACTION_NAMES = {
    "reflect-x": "left–right reflection",
    "reflect-y": "top–bottom reflection",
    "half-turn": "half-turn",
}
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
CURVE_NAMES = {
    "ellipse": "ellipse",
    "superellipse": "rounded rectangle",
    "pinched-oval": "pinched oval",
    "four-lobed": "four-lobed",
}
CURVE_MARKERS = {
    "ellipse": "o",
    "superellipse": "s",
    "pinched-oval": "^",
    "four-lobed": "D",
}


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
            bases_per_family=2,
            seed=self.seed,
            max_iterations=self.max_iterations,
            random_restarts=self.random_restarts,
            bootstrap_repetitions=self.bootstrap_repetitions,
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
        # The upper and lower midpoints are indented while the off-axis arcs
        # bulge, producing two visible left/right lobes.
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
    """Sample interior midpoints at equal arclength mass in one quadrant."""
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


def action_pair_values(
    distance: np.ndarray, records: list[CurveRecord]
) -> dict[str, list[float]]:
    values = {"same action": [], "two reflections": [], "reflection vs half-turn": []}
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if records[i].base_id == records[j].base_id:
                continue
            left, right = records[i].action, records[j].action
            if left == right:
                key = "same action"
            elif {left, right} == {"reflect-x", "reflect-y"}:
                key = "two reflections"
            else:
                key = "reflection vs half-turn"
            values[key].append(float(distance[i, j]))
    return values


def curve_outline(points: np.ndarray) -> np.ndarray:
    order = np.argsort(np.arctan2(points[:, 1], points[:, 0]))
    ordered = points[order]
    return np.vstack([ordered, ordered[:1]])


def draw_action_sample(
    axis: plt.Axes,
    base: CurveSpace,
    action_name: str,
    *,
    show_title: bool = False,
) -> None:
    points = base.points / float(np.max(cdist(base.points, base.points)))
    outline = curve_outline(points)
    axis.plot(outline[:, 0], outline[:, 1], color="#BBBBBB", linewidth=1.1, zorder=1)
    action = base.actions[action_name]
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
            color=ACTION_COLORS[action_name],
            linewidth=0.85,
            alpha=0.7,
            zorder=2,
        )
    axis.scatter(points[:, 0], points[:, 1], s=9, color="#222222", zorder=3)
    axis.set_xlim(-0.55, 0.55)
    axis.set_ylim(-0.55, 0.55)
    axis.set_aspect("equal")
    axis.axis("off")
    if show_title:
        axis.set_title(
            f"{ACTION_NAMES[action_name]}\n{ACTION_FORMULAS[action_name]}",
            color=ACTION_COLORS[action_name],
            fontsize=10,
        )


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_class_construction(bases: list[CurveSpace], output_dir: Path) -> None:
    style()
    figure, axes = plt.subplots(4, 3, figsize=(10.5, 11.5), constrained_layout=True)
    for row, curve_type in enumerate(CURVE_TYPES):
        base = next(base for base in bases if base.family == curve_type)
        for column, action in enumerate(ACTION_KEYS):
            draw_action_sample(axes[row, column], base, action, show_title=row == 0)
            if column == 0:
                axes[row, column].text(
                    -0.18,
                    0.5,
                    CURVE_NAMES[curve_type],
                    transform=axes[row, column].transAxes,
                    ha="right",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                )
    figure.suptitle(
        "Action classes are columns; curve morphologies are nuisance rows",
        fontsize=15,
    )
    figure.savefig(output_dir / "class-construction.png", bbox_inches="tight")
    plt.close(figure)


def plot_all_samples(bases: list[CurveSpace], output_dir: Path) -> None:
    style()
    for curve_type in CURVE_TYPES:
        selected = [base for base in bases if base.family == curve_type]
        figure, axes = plt.subplots(
            len(selected), 3, figsize=(9.5, 2.3 * len(selected) + 0.8), constrained_layout=True
        )
        for row, base in enumerate(selected):
            for column, action in enumerate(ACTION_KEYS):
                draw_action_sample(axes[row, column], base, action, show_title=row == 0)
                if column == 0:
                    axes[row, column].text(
                        -0.16,
                        0.5,
                        f"base {base.base_id:02d}",
                        transform=axes[row, column].transAxes,
                        ha="right",
                        va="center",
                        fontsize=9,
                    )
        figure.suptitle(
            f"All {3 * len(selected)} {CURVE_NAMES[curve_type]} samples",
            fontsize=14,
        )
        figure.savefig(output_dir / f"all-samples-{curve_type}.png", bbox_inches="tight")
        plt.close(figure)


def plot_heatmaps(
    ordinary: np.ndarray,
    group: np.ndarray,
    records: list[CurveRecord],
    output_dir: Path,
) -> None:
    style()
    order = np.asarray(
        sorted(
            range(len(records)),
            key=lambda i: (
                ACTION_KEYS.index(records[i].action),
                CURVE_TYPES.index(records[i].family),
                records[i].base_id,
            ),
        )
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), constrained_layout=True)
    for axis, matrix, title in zip(
        axes, (ordinary, group), ("ordinary GW", r"$C_2$-GW")
    ):
        image = axis.imshow(matrix[np.ix_(order, order)], cmap="magma", interpolation="nearest")
        block = len(records) // 3
        for boundary in (block - 0.5, 2 * block - 0.5):
            axis.axhline(boundary, color="white", linewidth=0.8)
            axis.axvline(boundary, color="white", linewidth=0.8)
        centers = (np.arange(3) + 0.5) * block - 0.5
        axis.set_xticks(centers, ["left–right", "top–bottom", "half-turn"], rotation=18)
        axis.set_yticks(centers, ["left–right", "top–bottom", "half-turn"])
        axis.set_title(title)
        axis.set_xlabel("samples ordered by action")
        axis.set_ylabel("samples ordered by action")
        figure.colorbar(image, ax=axis, fraction=0.045, label="computed dissimilarity")
    figure.suptitle("Action-ordered curve dissimilarities", fontsize=14)
    figure.savefig(output_dir / "distance-heatmaps.png", bbox_inches="tight")
    plt.close(figure)


def plot_mds_dendrograms(
    ordinary: np.ndarray,
    group: np.ndarray,
    records: list[CurveRecord],
    output_dir: Path,
) -> dict[str, float]:
    style()
    figure, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    explained_values: dict[str, float] = {}
    for row, (method, matrix) in enumerate((("GW", ordinary), ("C2-GW", group))):
        coordinates, explained = classical_mds(matrix)
        explained_values[method] = explained
        axis = axes[row, 0]
        if method == "GW":
            # Ordinary GW gives the three action copies identical coordinates.
            # Apply a tiny screen-space offset solely so that the same filled
            # action colors used in the C2-GW panel remain visible here.
            display_offset_points = {
                "reflect-x": -4.0,
                "reflect-y": 0.0,
                "half-turn": 4.0,
            }
            for curve_type in CURVE_TYPES:
                for action in ACTION_KEYS:
                    selected = [
                        i
                        for i, record in enumerate(records)
                        if record.action == action and record.family == curve_type
                    ]
                    artist = axis.scatter(
                        coordinates[selected, 0],
                        coordinates[selected, 1],
                        marker=CURVE_MARKERS[curve_type],
                        color=ACTION_COLORS[action],
                        s=44,
                        edgecolor="white",
                        linewidth=0.4,
                    )
                    artist.set_offset_transform(
                        axis.transData
                        + ScaledTranslation(
                            display_offset_points[action] / 72.0,
                            0.0,
                            figure.dpi_scale_trans,
                        )
                    )
            axis.text(
                0.02,
                0.98,
                "tiny horizontal display offsets only; GW coordinates coincide",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                color="#555555",
            )
        else:
            for action in ACTION_KEYS:
                for curve_type in CURVE_TYPES:
                    selected = [
                        i
                        for i, record in enumerate(records)
                        if record.action == action and record.family == curve_type
                    ]
                    axis.scatter(
                        coordinates[selected, 0],
                        coordinates[selected, 1],
                        marker=CURVE_MARKERS[curve_type],
                        color=ACTION_COLORS[action],
                        s=44,
                        edgecolor="white",
                        linewidth=0.4,
                    )
        axis.set_title(f"{method} MDS ({100 * explained:.1f}% positive inertia)")
        axis.set_xlabel("MDS 1")
        axis.set_ylabel("MDS 2")

        tree_axis = axes[row, 1]
        tree = linkage(squareform(matrix, checks=False), method="single")
        dendrogram(
            tree,
            ax=tree_axis,
            no_labels=True,
            color_threshold=0,
            above_threshold_color="#777777",
        )
        tree_axis.set_title(f"{method} single-linkage dendrogram")
        tree_axis.set_xlabel("curve samples")
        tree_axis.set_ylabel("computed dissimilarity")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ACTION_COLORS[action], label=ACTION_NAMES[action])
        for action in ACTION_KEYS
    ] + [
        plt.Line2D([], [], marker=CURVE_MARKERS[curve_type], linestyle="", color="#555555", label=CURVE_NAMES[curve_type])
        for curve_type in CURVE_TYPES
    ]
    figure.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False)
    figure.savefig(output_dir / "mds-and-single-linkage.png", bbox_inches="tight")
    plt.close(figure)
    return explained_values


def plot_single_linkage_dendrograms(
    ordinary: np.ndarray,
    group: np.ndarray,
    records: list[CurveRecord],
    output_dir: Path,
) -> None:
    """Plot GW and C2-GW trees with action-colored samples at the leaves."""

    style()
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), constrained_layout=True)
    for axis, matrix, title in zip(
        axes, (ordinary, group), ("ordinary GW", r"$C_2$-GW")
    ):
        tree = linkage(
            squareform(matrix, checks=False),
            method="single",
            optimal_ordering=True,
        )
        result = dendrogram(
            tree,
            ax=axis,
            no_labels=True,
            color_threshold=0,
            above_threshold_color="#777777",
        )
        leaf_x = 5.0 + 10.0 * np.arange(len(result["leaves"]))
        leaf_colors = [
            ACTION_COLORS[records[index].action] for index in result["leaves"]
        ]
        axis.scatter(
            leaf_x,
            np.full(len(leaf_x), 0.015),
            transform=axis.get_xaxis_transform(),
            marker="s",
            s=18,
            color=leaf_colors,
            linewidth=0.0,
            clip_on=False,
            zorder=5,
        )
        axis.set_title(title)
        axis.set_xlabel("samples (leaf color = action)")
        axis.set_ylabel("computed dissimilarity")
    figure.legend(
        handles=[
            plt.Line2D(
                [],
                [],
                marker="s",
                linestyle="",
                color=ACTION_COLORS[action],
                label=ACTION_NAMES[action],
            )
            for action in ACTION_KEYS
        ],
        loc="outside upper center",
        ncol=3,
        frameon=False,
        title="leaf action",
    )
    figure.savefig(output_dir / "gw-c2gw-single-linkage.png", bbox_inches="tight")
    plt.close(figure)


def plot_classification(
    ordinary: np.ndarray,
    group: np.ndarray,
    records: list[CurveRecord],
    metrics: dict,
    output_dir: Path,
) -> None:
    style()
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    width = 0.34
    positions = np.arange(3)
    gw = [
        metrics["base_excluded_action_accuracy"]["GW"],
        metrics["curve_type_held_out_action_accuracy"]["GW"],
        metrics["hard_reflection_auc"]["GW"],
    ]
    c2 = [
        metrics["base_excluded_action_accuracy"]["C2-GW"],
        metrics["curve_type_held_out_action_accuracy"]["C2-GW"],
        metrics["hard_reflection_auc"]["C2-GW"],
    ]
    axes[0].bar(positions - width / 2, gw, width, color="#888888", label="GW")
    axes[0].bar(positions + width / 2, c2, width, color="#4C78A8", label=r"$C_2$-GW")
    axes[0].axhline(1 / 3, color="#555555", linestyle=":", linewidth=1)
    axes[0].axhline(0.5, color="#999999", linestyle="--", linewidth=1)
    axes[0].set_xticks(
        positions,
        ["base-excluded\naccuracy", "curve-type-held-out\naccuracy", "reflection\nAUC"],
    )
    axes[0].set_ylim(0, 1.03)
    axes[0].set_ylabel("score")
    axes[0].set_title("Action classification")
    axes[0].legend(frameon=False)

    distributions = action_pair_values(group, records)
    bodies = axes[1].violinplot(
        list(distributions.values()), showmeans=True, showextrema=False
    )
    for body, color in zip(bodies["bodies"], ("#54A24B", "#E45756", "#F2CF5B")):
        body.set_facecolor(color)
        body.set_alpha(0.75)
    bodies["cmeans"].set_color("#222222")
    axes[1].set_xticks(
        np.arange(1, 4), ["same\naction", "two\nreflections", "reflection vs\nhalf-turn"]
    )
    axes[1].set_ylabel(r"computed $C_2$-GW dissimilarity")
    axes[1].set_title("Action relationship")

    curve_labels = [record.family for record in records]
    base_ids = [record.base_id for record in records]
    curve_gw, _ = nearest_class_mean_predictions(
        ordinary, curve_labels, base_ids, CURVE_TYPES
    )
    curve_c2, _ = nearest_class_mean_predictions(group, curve_labels, base_ids, CURVE_TYPES)
    axes[2].bar(
        [-width / 2, width / 2],
        [accuracy(curve_labels, curve_gw), accuracy(curve_labels, curve_c2)],
        width,
        color=["#888888", "#4C78A8"],
    )
    axes[2].axhline(0.25, color="#555555", linestyle=":", linewidth=1)
    axes[2].set_xticks([0], ["four curve types"])
    axes[2].set_ylim(0, 1.03)
    axes[2].set_ylabel("base-excluded accuracy")
    axes[2].set_title("Geometry-label control")
    axes[2].legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#888888", label="GW"),
            plt.Rectangle((0, 0), 1, 1, color="#4C78A8", label=r"$C_2$-GW"),
        ],
        frameon=False,
    )
    figure.savefig(output_dir / "classification-and-controls.png", bbox_inches="tight")
    plt.close(figure)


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


def run_experiment(output_dir: Path, config: Config) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    bases, records = make_dataset(config)
    validation = [validate_curve(base) for base in bases]
    print(
        f"generated {len(records)} action samples from {len(bases)} curves",
        flush=True,
    )
    ordinary, group, solver_diagnostics = compute_distance_matrices(
        bases, records, config.solver()
    )
    np.savez_compressed(
        output_dir / "distance-matrices.npz", ordinary_gw=ordinary, c2_gw=group
    )
    write_manifest(bases, records, output_dir)

    action_labels = [record.action for record in records]
    curve_labels = [record.family for record in records]
    base_ids = [record.base_id for record in records]
    gw_predictions, gw_margins = nearest_class_mean_predictions(
        ordinary, action_labels, base_ids, ACTION_KEYS
    )
    group_predictions, group_margins = nearest_class_mean_predictions(
        group, action_labels, base_ids, ACTION_KEYS
    )
    gw_held_out = leave_curve_type_out_predictions(ordinary, records)
    group_held_out = leave_curve_type_out_predictions(group, records)
    curve_gw, _ = nearest_class_mean_predictions(
        ordinary, curve_labels, base_ids, CURVE_TYPES
    )
    curve_group, _ = nearest_class_mean_predictions(
        group, curve_labels, base_ids, CURVE_TYPES
    )
    contrast, low, high = bootstrap_accuracy_difference(
        action_labels,
        gw_predictions,
        group_predictions,
        base_ids,
        config.bootstrap_repetitions,
        config.seed,
    )
    metrics = {
        "base_excluded_action_accuracy": {
            "GW": accuracy(action_labels, gw_predictions),
            "C2-GW": accuracy(action_labels, group_predictions),
        },
        "curve_type_held_out_action_accuracy": {
            "GW": accuracy(action_labels, gw_held_out),
            "C2-GW": accuracy(action_labels, group_held_out),
        },
        "action_separation_auc": {
            "GW": separation_auc(ordinary, action_labels, base_ids),
            "C2-GW": separation_auc(group, action_labels, base_ids),
        },
        "hard_reflection_auc": {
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
        "curve_type_accuracy": {
            "GW": accuracy(curve_labels, curve_gw),
            "C2-GW": accuracy(curve_labels, curve_group),
        },
        "action_accuracy_difference_bootstrap": {
            "estimate": contrast,
            "ci95_low": low,
            "ci95_high": high,
            "unit": "latent curve",
        },
        "mean_action_margin": {
            "GW": float(np.mean(gw_margins)),
            "C2-GW": float(np.mean(group_margins)),
        },
    }

    plot_class_construction(bases, output_dir)
    plot_all_samples(bases, output_dir)
    plot_heatmaps(ordinary, group, records, output_dir)
    mds = plot_mds_dendrograms(ordinary, group, records, output_dir)
    plot_single_linkage_dendrograms(ordinary, group, records, output_dir)
    plot_classification(ordinary, group, records, metrics, output_dir)

    same_base_gw = []
    same_base_group = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if records[i].base_id == records[j].base_id:
                same_base_gw.append(float(ordinary[i, j]))
                same_base_group.append(float(group[i, j]))
    results = {
        "config": asdict(config),
        "dataset": {
            "group": "C2",
            "number_of_latent_curves": len(bases),
            "number_of_action_samples": len(records),
            "points_per_curve": config.points_per_curve,
            "action_classes": list(ACTION_KEYS),
            "curve_types": list(CURVE_TYPES),
            "metric": "ambient Euclidean chord distance normalized by diameter",
            "measure": "uniform over equal-arclength quadrant samples and their D2 closure",
        },
        "metrics": metrics,
        "mechanism_checks": {
            "maximum_action_isometry_residual": float(
                max(
                    value
                    for item in validation
                    for key, value in item.items()
                    if key.endswith("isometry_residual")
                )
            ),
            "maximum_same_carrier_GW": float(max(same_base_gw)),
            "minimum_same_carrier_different_action_C2GW": float(min(same_base_group)),
        },
        "solver_diagnostics": solver_diagnostics,
        "mds_positive_inertia_explained": mds,
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_report(results, output_dir)
    return results


def write_report(results: dict, output_dir: Path) -> None:
    metrics = results["metrics"]
    checks = results["mechanism_checks"]
    solver = results["solver_diagnostics"]
    text = f"""# Planar C2 curve experiment: results

## Construction

The target classes are the three designated C2 actions: left–right reflection,
top–bottom reflection, and half-turn.  Curve type is an independent nuisance
factor.  Each class contains ellipses, rounded rectangles, pinched ovals, and
four-lobed curves.

There are {results['dataset']['number_of_latent_curves']} latent curves and
{results['dataset']['number_of_action_samples']} action-decorated samples.  The
three action copies of a latent curve have exactly the same points, Euclidean
metric, and uniform measure.  Only the action permutation changes.

## Results

| evaluation | GW | C2-GW |
|---|---:|---:|
| base-excluded action accuracy | {metrics['base_excluded_action_accuracy']['GW']:.3f} | {metrics['base_excluded_action_accuracy']['C2-GW']:.3f} |
| curve-type-held-out action accuracy | {metrics['curve_type_held_out_action_accuracy']['GW']:.3f} | {metrics['curve_type_held_out_action_accuracy']['C2-GW']:.3f} |
| action separation AUC | {metrics['action_separation_auc']['GW']:.3f} | {metrics['action_separation_auc']['C2-GW']:.3f} |
| hard reflection AUC | {metrics['hard_reflection_auc']['GW']:.3f} | {metrics['hard_reflection_auc']['C2-GW']:.3f} |
| curve-type accuracy | {metrics['curve_type_accuracy']['GW']:.3f} | {metrics['curve_type_accuracy']['C2-GW']:.3f} |

The latent-curve bootstrap contrast in action accuracy is
{metrics['action_accuracy_difference_bootstrap']['estimate']:.3f}, with 95%
interval [{metrics['action_accuracy_difference_bootstrap']['ci95_low']:.3f},
{metrics['action_accuracy_difference_bootstrap']['ci95_high']:.3f}].

## Mechanism checks

- Maximum action-isometry residual: {checks['maximum_action_isometry_residual']:.3e}
- Maximum GW between action copies of one curve: {checks['maximum_same_carrier_GW']:.3e}
- Minimum C2-GW between different actions on one curve: {checks['minimum_same_carrier_different_action_C2GW']:.3e}
- Maximum raw-coupling action residual (descriptive): {solver['maximum_c2_equivariance_residual']:.3e}
- Maximum marginal residual: {solver['maximum_marginal_residual']:.3e}
- Maximum numerical violation of C2-GW >= GW: {solver['maximum_GW_minus_C2GW']:.3e}
- Maximum GW triangle residual: {solver['ordinary_triangle_residual_max']:.3e}
- Maximum C2-GW triangle residual: {solver['C2GW_triangle_residual_max']:.3e}

## Interpretation

GW cannot recover the action class: the underlying metric-measure carrier has
the same distribution in every action class.  C2-GW additionally compares how
the involution pairs points on the curve.  The curve-type-held-out evaluation is
the important generalization test because it prevents classification from being
explained by memorizing one particular curve morphology.

This is intentionally an easy, visual mechanism benchmark.  The two reflection
classes can also differ in their generator-displacement distributions, so the
experiment does not prove that C2-GW is the only action-aware statistic capable
of classification.

The GW objectives are nonconvex. Both solvers use generic row-signature
assignment, product, and ordinary random-permutation starts. Ordinary GW is
initialized independently of the action solver. Action comparisons optimize
the four-coordinate Haar-averaged cost over all ordinary couplings, use ordinary
assignment throughout, and return the raw coupling without final averaging.
Global optimality is not certified.  The triangle residuals report the remaining
pairwise numerical inconsistency.
"""
    (output_dir / "REPORT.md").write_text(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--curves-per-type", type=int, default=Config.curves_per_type)
    parser.add_argument("--points-per-curve", type=int, default=Config.points_per_curve)
    parser.add_argument("--random-restarts", type=int, default=Config.random_restarts)
    parser.add_argument("--seed", type=int, default=Config.seed)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    config = Config(
        curves_per_type=arguments.curves_per_type,
        points_per_curve=arguments.points_per_curve,
        random_restarts=arguments.random_restarts,
        seed=arguments.seed,
    )
    results = run_experiment(arguments.output, config)
    print(json.dumps(results["metrics"], indent=2))


if __name__ == "__main__":
    main()
