#!/usr/bin/env python3
"""Compute all five invariant p=2 lower bounds for the planar C2 experiment.

This script deliberately reuses the already generated dataset and C2-GW
matrix.  It does not rerun the nonconvex GW optimizations.  The deterministic
seed/configuration in output/results.json regenerates the same finite spaces,
after which every lower bound is solved exactly by one-dimensional sorting or
finite linear assignment.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import ScaledTranslation
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from lower_bounds import (
    c2_action,
    flb_g_p2,
    slb_g2_p2,
    slb_g_p2,
    tlb_g2_p2,
    tlb_g_p2,
)
from planar_curve_experiment import (
    ACTION_COLORS,
    ACTION_KEYS,
    ACTION_NAMES,
    CURVE_MARKERS,
    CURVE_NAMES,
    CURVE_TYPES,
    Config,
    accuracy,
    action_pair_values,
    classical_mds,
    leave_curve_type_out_predictions,
    make_dataset,
    nearest_class_mean_predictions,
    separation_auc,
    style,
)


HERE = Path(__file__).resolve().parent

METHOD_KEYS = ("flb_g", "slb_g", "tlb_g", "slb_g2", "tlb_g2")
METHOD_NAMES = {
    "gw": "GW",
    "flb_g": r"$\mathrm{FLB}^{C_2}$",
    "slb_g": r"$\mathrm{SLB}^{C_2}$",
    "tlb_g": r"$\mathrm{TLB}^{C_2}$",
    "slb_g2": r"$\mathrm{SLB}^{C_2^2}$",
    "tlb_g2": r"$\mathrm{TLB}^{C_2^2}$",
    "c2_gw": r"$C_2$-GW",
}
METHOD_COLORS = {
    "gw": "#BDBDBD",
    "flb_g": "#9C9C9C",
    "slb_g": "#6E6E6E",
    "tlb_g": "#3F3F3F",
    "slb_g2": "#E45756",
    "tlb_g2": "#F2A541",
    "c2_gw": "#4C78A8",
}


def _load_config(output_dir: Path) -> Config:
    payload = json.loads((output_dir / "results.json").read_text())
    values = payload["config"]
    return Config(
        curves_per_type=int(values["curves_per_type"]),
        points_per_curve=int(values["points_per_curve"]),
        seed=int(values["seed"]),
        max_iterations=int(values["max_iterations"]),
        random_restarts=int(values["random_restarts"]),
        bootstrap_repetitions=int(values["bootstrap_repetitions"]),
    )


def _load_gw_matrices(output_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(output_dir / "distance-matrices.npz") as archive:
        return (
            np.asarray(archive["ordinary_gw"], dtype=float),
            np.asarray(archive["c2_gw"], dtype=float),
        )


def _load_lower_bound_matrices(
    output_dir: Path,
) -> tuple[dict[str, np.ndarray], list, list]:
    """Reload exact bound matrices while deterministically rebuilding metadata."""

    config = _load_config(output_dir)
    bases, records = make_dataset(config)
    with np.load(output_dir / "lower-bound-distance-matrices.npz") as archive:
        matrices = {
            key: np.asarray(archive[key], dtype=float) for key in METHOD_KEYS
        }
    return matrices, bases, records


def compute_lower_bound_matrices(output_dir: Path) -> tuple[dict[str, np.ndarray], list, list]:
    config = _load_config(output_dir)
    bases, records = make_dataset(config)
    n_objects = len(records)
    matrices = {
        key: np.zeros((n_objects, n_objects), dtype=float) for key in METHOD_KEYS
    }

    # The first three bounds depend only on the underlying metric in this
    # isometric-action experiment.  Cache the 20x20 base-space computations.
    base_cache: dict[tuple[int, int], tuple[float, float, float]] = {}
    for left in range(len(bases)):
        for right in range(left, len(bases)):
            if left == right:
                values = (0.0, 0.0, 0.0)
            else:
                dx, dy = bases[left].distance, bases[right].distance
                values = (
                    flb_g_p2(dx, dy),
                    slb_g_p2(dx, dy),
                    tlb_g_p2(dx, dy),
                )
            base_cache[(left, right)] = values

    for left in range(n_objects):
        for right in range(left + 1, n_objects):
            key = tuple(sorted((records[left].base_id, records[right].base_id)))
            for method, value in zip(("flb_g", "slb_g", "tlb_g"), base_cache[key]):
                matrices[method][left, right] = matrices[method][right, left] = value

    total_pairs = n_objects * (n_objects - 1) // 2
    started = time.perf_counter()
    next_report = 5
    completed = 0
    for left in range(n_objects):
        record_x = records[left]
        base_x = bases[record_x.base_id]
        action_x = c2_action(base_x.actions[record_x.action])
        for right in range(left + 1, n_objects):
            record_y = records[right]
            base_y = bases[record_y.base_id]
            action_y = c2_action(base_y.actions[record_y.action])
            slb_g2 = slb_g2_p2(base_x.distance, base_y.distance, action_x, action_y)
            tlb_g2 = tlb_g2_p2(base_x.distance, base_y.distance, action_x, action_y)
            matrices["slb_g2"][left, right] = matrices["slb_g2"][right, left] = slb_g2
            matrices["tlb_g2"][left, right] = matrices["tlb_g2"][right, left] = tlb_g2

            completed += 1
            percentage = int(100 * completed / total_pairs)
            if percentage >= next_report:
                elapsed = time.perf_counter() - started
                print(
                    f"G^2 lower bounds: {percentage}% ({completed}/{total_pairs}), "
                    f"elapsed {elapsed:.1f}s",
                    flush=True,
                )
                next_report += 5
    return matrices, bases, records


def _ordered_indices(records: list) -> np.ndarray:
    return np.asarray(
        sorted(
            range(len(records)),
            key=lambda index: (
                ACTION_KEYS.index(records[index].action),
                CURVE_TYPES.index(records[index].family),
                records[index].base_id,
            ),
        )
    )


def plot_heatmaps(
    matrices: dict[str, np.ndarray], c2_gw: np.ndarray, records: list, output_dir: Path
) -> None:
    style()
    order = _ordered_indices(records)
    displayed = {**matrices, "c2_gw": c2_gw}
    common_max = float(max(np.max(matrix) for matrix in displayed.values()))
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    block = len(records) // len(ACTION_KEYS)
    centers = (np.arange(len(ACTION_KEYS)) + 0.5) * block - 0.5
    image = None
    for axis, key in zip(axes.ravel(), (*METHOD_KEYS, "c2_gw")):
        image = axis.imshow(
            displayed[key][np.ix_(order, order)],
            cmap="magma",
            vmin=0.0,
            vmax=common_max,
            interpolation="nearest",
        )
        for boundary in (block - 0.5, 2 * block - 0.5):
            axis.axhline(boundary, color="white", linewidth=0.65)
            axis.axvline(boundary, color="white", linewidth=0.65)
        axis.set_xticks(centers, ["L--R", "T--B", "half-turn"], rotation=18)
        axis.set_yticks(centers, ["L--R", "T--B", "half-turn"])
        axis.set_title(METHOD_NAMES[key])
    if image is not None:
        figure.colorbar(
            image, ax=axes.ravel().tolist(), fraction=0.025, label="dissimilarity (common scale)"
        )
    figure.suptitle("Invariant lower bounds and $C_2$-GW", fontsize=15)
    figure.savefig(output_dir / "lower-bound-heatmaps.png", bbox_inches="tight")
    plt.close(figure)


def plot_lower_bound_heatmaps(
    matrices: dict[str, np.ndarray], records: list, output_dir: Path
) -> None:
    """Plot the five exact lower-bound matrices on one common scale.

    This lower-bound-only board is intentionally separate from
    ``lower-bound-heatmaps.png`` (which also includes the numerical C2-GW
    upper bound).  It is the figure used to audit whether the globally solved
    lower bounds themselves contain the advertised action-class structure.
    """

    style()
    order = _ordered_indices(records)
    common_max = float(max(np.max(matrices[key]) for key in METHOD_KEYS))
    figure, axes = plt.subplots(2, 3, figsize=(14.5, 8.6), constrained_layout=True)
    block = len(records) // len(ACTION_KEYS)
    centers = (np.arange(len(ACTION_KEYS)) + 0.5) * block - 0.5
    action_ticks = ["L--R", "T--B", "half-turn"]
    image = None
    for axis, key in zip(axes.ravel(), METHOD_KEYS):
        image = axis.imshow(
            matrices[key][np.ix_(order, order)],
            cmap="magma",
            vmin=0.0,
            vmax=common_max,
            interpolation="nearest",
        )
        for boundary in (block - 0.5, 2 * block - 0.5):
            axis.axhline(boundary, color="white", linewidth=0.7)
            axis.axvline(boundary, color="white", linewidth=0.7)
        axis.set_xticks(centers, action_ticks, rotation=18)
        axis.set_yticks(centers, action_ticks)
        axis.set_title(METHOD_NAMES[key])
    axes.ravel()[-1].axis("off")
    if image is not None:
        figure.colorbar(
            image,
            ax=axes.ravel()[:-1].tolist(),
            fraction=0.025,
            label="lower-bound dissimilarity (common scale)",
        )
    figure.suptitle(
        r"Synthetic $C_2$: $G$-sensitive lower bounds", fontsize=15
    )
    figure.savefig(output_dir / "lower-bounds-heatmaps.png", bbox_inches="tight")
    plt.close(figure)


def _scatter_mds_panel(
    axis: plt.Axes,
    figure: plt.Figure,
    coordinates: np.ndarray,
    records: list,
    *,
    action_blind: bool,
) -> None:
    """Use one action-color / curve-marker convention on every MDS panel."""

    display_offset_points = {
        "reflect-x": -4.0,
        "reflect-y": 0.0,
        "half-turn": 4.0,
    }
    for action in ACTION_KEYS:
        for curve_type in CURVE_TYPES:
            selected = [
                index
                for index, record in enumerate(records)
                if record.action == action and record.family == curve_type
            ]
            artist = axis.scatter(
                coordinates[selected, 0],
                coordinates[selected, 1],
                marker=CURVE_MARKERS[curve_type],
                color=ACTION_COLORS[action],
                s=40,
                edgecolor="white",
                linewidth=0.35,
            )
            # The three action copies coincide exactly for the first-level
            # bounds.  A tiny screen-space offset makes that multiplicity
            # visible without pretending the MDS coordinates differ.
            if action_blind:
                artist.set_offset_transform(
                    axis.transData
                    + ScaledTranslation(
                        display_offset_points[action] / 72.0,
                        0.0,
                        figure.dpi_scale_trans,
                    )
                )
    if action_blind:
        axis.text(
            0.02,
            0.98,
            "display offsets only; action copies coincide",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            color="#555555",
        )


def _action_and_curve_legend_handles() -> list[plt.Line2D]:
    return [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=ACTION_COLORS[action],
            label=ACTION_NAMES[action],
        )
        for action in ACTION_KEYS
    ] + [
        plt.Line2D(
            [],
            [],
            marker=CURVE_MARKERS[curve_type],
            linestyle="",
            color="#555555",
            label=CURVE_NAMES[curve_type],
        )
        for curve_type in CURVE_TYPES
    ]


def plot_lower_bound_mds(
    matrices: dict[str, np.ndarray], records: list, output_dir: Path
) -> dict[str, float]:
    """Classical MDS of every exact lower-bound matrix."""

    style()
    figure, axes = plt.subplots(2, 3, figsize=(14.5, 8.8), constrained_layout=True)
    explained_values: dict[str, float] = {}
    for axis, key in zip(axes.ravel(), METHOD_KEYS):
        coordinates, explained = classical_mds(matrices[key])
        explained_values[key] = explained
        _scatter_mds_panel(
            axis,
            figure,
            coordinates,
            records,
            action_blind=key in {"flb_g", "slb_g", "tlb_g"},
        )
        axis.set_title(f"{METHOD_NAMES[key]} ({100 * explained:.1f}% inertia)")
        axis.set_xlabel("MDS 1")
        axis.set_ylabel("MDS 2")
    legend_axis = axes.ravel()[-1]
    legend_axis.axis("off")
    legend_axis.legend(
        handles=_action_and_curve_legend_handles(),
        loc="center",
        frameon=False,
        ncol=1,
        title="color = action; marker = curve type",
    )
    figure.suptitle(
        r"Synthetic $C_2$: MDS of $G$-sensitive lower bounds", fontsize=15
    )
    figure.savefig(output_dir / "lower-bounds-mds.png", bbox_inches="tight")
    plt.close(figure)
    return explained_values


def plot_lower_bound_dendrograms(
    matrices: dict[str, np.ndarray], records: list, output_dir: Path
) -> None:
    """Single-linkage dendrograms with an action-color strip at the leaves."""

    style()
    figure, axes = plt.subplots(2, 3, figsize=(14.5, 8.8), constrained_layout=True)
    for axis, key in zip(axes.ravel(), METHOD_KEYS):
        tree = linkage(
            squareform(matrices[key], checks=False),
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
        leaf_colors = [ACTION_COLORS[records[index].action] for index in result["leaves"]]
        axis.scatter(
            leaf_x,
            np.full(len(leaf_x), 0.015),
            transform=axis.get_xaxis_transform(),
            marker="s",
            s=13,
            color=leaf_colors,
            linewidth=0.0,
            clip_on=False,
            zorder=5,
        )
        axis.set_title(f"{METHOD_NAMES[key]}")
        axis.set_xlabel("samples (leaf color = action)")
        axis.set_ylabel("lower-bound dissimilarity")
    legend_axis = axes.ravel()[-1]
    legend_axis.axis("off")
    legend_axis.legend(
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
        loc="center",
        frameon=False,
        title="leaf action",
    )
    figure.suptitle(
        r"Synthetic $C_2$: single linkage of $G$-sensitive lower bounds",
        fontsize=15,
    )
    figure.savefig(
        output_dir / "lower-bounds-single-linkage.png", bbox_inches="tight"
    )
    plt.close(figure)


def plot_mds_and_dendrograms(
    matrices: dict[str, np.ndarray], records: list, output_dir: Path
) -> dict[str, float]:
    style()
    figure, axes = plt.subplots(5, 2, figsize=(13, 23), constrained_layout=True)
    explained_values: dict[str, float] = {}
    for row, key in enumerate(METHOD_KEYS):
        matrix = matrices[key]
        coordinates, explained = classical_mds(matrix)
        explained_values[key] = explained
        axis = axes[row, 0]
        action_blind = key in {"flb_g", "slb_g", "tlb_g"}
        display_offset_points = {
            "reflect-x": -4.0,
            "reflect-y": 0.0,
            "half-turn": 4.0,
        }
        for action in ACTION_KEYS:
            for curve_type in CURVE_TYPES:
                selected = [
                    index
                    for index, record in enumerate(records)
                    if record.action == action and record.family == curve_type
                ]
                artist = axis.scatter(
                    coordinates[selected, 0],
                    coordinates[selected, 1],
                    marker=CURVE_MARKERS[curve_type],
                    color=ACTION_COLORS[action],
                    s=42,
                    edgecolor="white",
                    linewidth=0.35,
                )
                if action_blind:
                    artist.set_offset_transform(
                        axis.transData
                        + ScaledTranslation(
                            display_offset_points[action] / 72.0,
                            0.0,
                            figure.dpi_scale_trans,
                        )
                    )
        if action_blind:
            axis.text(
                0.02,
                0.98,
                "display offsets only; action copies coincide",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color="#555555",
            )
        axis.set_title(
            f"{METHOD_NAMES[key]} MDS ({100 * explained:.1f}% positive inertia)"
        )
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
        tree_axis.set_title(f"{METHOD_NAMES[key]} single linkage")
        tree_axis.set_xlabel("curve samples")
        tree_axis.set_ylabel("lower-bound dissimilarity")
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=ACTION_COLORS[action],
            label=ACTION_NAMES[action],
        )
        for action in ACTION_KEYS
    ] + [
        plt.Line2D(
            [],
            [],
            marker=CURVE_MARKERS[curve_type],
            linestyle="",
            color="#555555",
            label=CURVE_NAMES[curve_type],
        )
        for curve_type in CURVE_TYPES
    ]
    figure.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False)
    figure.savefig(
        output_dir / "lower-bound-mds-and-single-linkage.png", bbox_inches="tight"
    )
    plt.close(figure)
    return explained_values


def evaluate_methods(
    matrices: dict[str, np.ndarray],
    ordinary_gw: np.ndarray,
    c2_gw: np.ndarray,
    records: list,
) -> dict[str, dict[str, float]]:
    labels = [record.action for record in records]
    base_ids = [record.base_id for record in records]
    output: dict[str, dict[str, float]] = {}
    for key, matrix in {"gw": ordinary_gw, **matrices, "c2_gw": c2_gw}.items():
        predictions, margins = nearest_class_mean_predictions(
            matrix, labels, base_ids, ACTION_KEYS
        )
        held_out = leave_curve_type_out_predictions(matrix, records)
        pair_values = action_pair_values(matrix, records)
        same = np.asarray(pair_values["same action"], dtype=float)
        different = np.asarray(
            pair_values["two reflections"]
            + pair_values["reflection vs half-turn"],
            dtype=float,
        )
        output[key] = {
            "base_excluded_action_accuracy": accuracy(labels, predictions),
            "curve_type_held_out_action_accuracy": accuracy(labels, held_out),
            "action_separation_auc": separation_auc(matrix, labels, base_ids),
            "hard_reflection_auc": separation_auc(
                matrix,
                labels,
                base_ids,
                allowed_labels={"reflect-x", "reflect-y"},
            ),
            "mean_action_margin": float(np.mean(margins)),
            "mean_same_action_distance": float(np.mean(same)),
            "mean_different_action_distance": float(np.mean(different)),
        }
    return output


def plot_classification(
    evaluations: dict[str, dict[str, float]], output_dir: Path
) -> None:
    style()
    keys = ("gw", *METHOD_KEYS, "c2_gw")
    labels = [METHOD_NAMES[key] for key in keys]
    colors = [METHOD_COLORS[key] for key in keys]
    panels = (
        ("base_excluded_action_accuracy", "base-excluded accuracy", 1.0 / 3.0),
        ("curve_type_held_out_action_accuracy", "curve-type-held-out accuracy", 1.0 / 3.0),
        ("action_separation_auc", "action separation AUC", 0.5),
        ("hard_reflection_auc", "hard reflection AUC", 0.5),
    )
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), constrained_layout=True)
    positions = np.arange(len(keys))
    for axis, (metric, title, reference) in zip(axes.ravel(), panels):
        values = [evaluations[key][metric] for key in keys]
        axis.bar(positions, values, color=colors)
        axis.axhline(reference, color="#555555", linestyle=":", linewidth=1)
        axis.set_xticks(positions, labels, rotation=24, ha="right")
        axis.set_ylim(0.0, 1.03)
        axis.set_title(title)
        axis.set_ylabel("score")
    figure.suptitle("Action-label information", fontsize=15)
    figure.savefig(output_dir / "lower-bound-classification.png", bbox_inches="tight")
    plt.close(figure)


def hierarchy_diagnostics(
    matrices: dict[str, np.ndarray], c2_gw: np.ndarray
) -> dict[str, float]:
    def maximum_violation(left: str, right: str) -> float:
        right_matrix = c2_gw if right == "c2_gw" else matrices[right]
        return float(max(0.0, np.max(matrices[left] - right_matrix)))

    return {
        "max_FLB_G_minus_TLB_G": maximum_violation("flb_g", "tlb_g"),
        "max_TLB_G_minus_TLB_G2": maximum_violation("tlb_g", "tlb_g2"),
        "max_SLB_G_minus_SLB_G2": maximum_violation("slb_g", "slb_g2"),
        "max_SLB_G2_minus_TLB_G2": maximum_violation("slb_g2", "tlb_g2"),
        "max_SLB_G2_minus_C2GW": maximum_violation("slb_g2", "c2_gw"),
        "max_TLB_G2_minus_C2GW": maximum_violation("tlb_g2", "c2_gw"),
        "max_symmetry_residual": float(
            max(np.max(np.abs(matrix - matrix.T)) for matrix in matrices.values())
        ),
        "max_diagonal_residual": float(
            max(np.max(np.abs(np.diag(matrix))) for matrix in matrices.values())
        ),
    }


def tightness_statistics(
    matrices: dict[str, np.ndarray], c2_gw: np.ndarray, records: list
) -> dict[str, dict[str, float]]:
    rows, columns = np.triu_indices(len(c2_gw), k=1)
    upper = c2_gw[rows, columns]
    positive = upper > 1e-10
    same_action = np.asarray(
        [records[i].action == records[j].action for i, j in zip(rows, columns)]
    )
    output: dict[str, dict[str, float]] = {}
    for key, matrix in matrices.items():
        ratios = matrix[rows, columns][positive] / upper[positive]
        same_ratios = matrix[rows, columns][positive & same_action] / upper[
            positive & same_action
        ]
        different_ratios = matrix[rows, columns][positive & ~same_action] / upper[
            positive & ~same_action
        ]
        output[key] = {
            "median_ratio_to_computed_C2GW": float(np.median(ratios)),
            "mean_ratio_to_computed_C2GW": float(np.mean(ratios)),
            "median_same_action_ratio": float(np.median(same_ratios)),
            "median_different_action_ratio": float(np.median(different_ratios)),
            "maximum_ratio_to_computed_C2GW": float(np.max(ratios)),
        }
    return output


def plot_tightness(
    matrices: dict[str, np.ndarray],
    c2_gw: np.ndarray,
    records: list,
    statistics: dict[str, dict[str, float]],
    output_dir: Path,
) -> None:
    style()
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    positions = np.arange(len(METHOD_KEYS))
    width = 0.36
    axes[0].bar(
        positions - width / 2,
        [statistics[key]["median_same_action_ratio"] for key in METHOD_KEYS],
        width,
        color="#777777",
        label="same action",
    )
    axes[0].bar(
        positions + width / 2,
        [statistics[key]["median_different_action_ratio"] for key in METHOD_KEYS],
        width,
        color="#E45756",
        label="different actions",
    )
    axes[0].set_xticks(positions, [METHOD_NAMES[key] for key in METHOD_KEYS], rotation=24)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("median lower bound / computed $C_2$-GW")
    axes[0].set_title("Tightness")
    axes[0].legend(frameon=False)

    rows, columns = np.triu_indices(len(c2_gw), k=1)
    upper = c2_gw[rows, columns]
    positive = upper > 1e-10
    action_match = np.asarray(
        [records[i].action == records[j].action for i, j in zip(rows, columns)]
    )
    for key, marker in (("slb_g2", "o"), ("tlb_g2", "^")):
        for same, color, label_suffix in (
            (True, "#777777", "same action"),
            (False, "#E45756", "different actions"),
        ):
            selected = positive & (action_match == same)
            axes[1].scatter(
                upper[selected],
                matrices[key][rows, columns][selected],
                s=13,
                alpha=0.40,
                marker=marker,
                color=color,
                label=f"{METHOD_NAMES[key]}: {label_suffix}",
            )
    limit = float(np.max(upper))
    axes[1].plot([0, limit], [0, limit], color="#222222", linestyle="--", linewidth=1)
    axes[1].set_xlabel("computed $C_2$-GW")
    axes[1].set_ylabel("lower bound")
    axes[1].set_title("Pairwise certificate")
    axes[1].legend(frameon=False, fontsize=8)
    figure.savefig(output_dir / "lower-bound-tightness.png", bbox_inches="tight")
    plt.close(figure)


def write_report(results: dict, output_dir: Path) -> None:
    evaluation = results["classification"]
    hierarchy = results["hierarchy_diagnostics"]
    tightness = results["tightness"]
    lines = [
        "# Planar C2 curve experiment: invariant lower bounds",
        "",
        "## Exact computation",
        "",
        "All bounds use p=2 and the manuscript's factor 1/2.  The actions in",
        "this experiment are isometric.  Consequently FLB^C2, SLB^C2, and",
        "TLB^C2 equal the corresponding ordinary bounds.  SLB^{C2^2} and",
        "TLB^{C2^2} are computed exactly through the equivalent orbit-profile",
        "formulas.  Uniform finite Wasserstein problems are solved by linear",
        "assignment; no entropic approximation is used.",
        "",
        "## Action-label evaluation",
        "",
        "| method | base-excluded accuracy | held-out-curve accuracy | action AUC | hard-reflection AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ("gw", *METHOD_KEYS, "c2_gw"):
        item = evaluation[key]
        lines.append(
            f"| {METHOD_NAMES[key]} | "
            f"{item['base_excluded_action_accuracy']:.3f} | "
            f"{item['curve_type_held_out_action_accuracy']:.3f} | "
            f"{item['action_separation_auc']:.3f} | "
            f"{item['hard_reflection_auc']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Tightness against computed C2-GW",
            "",
            "The denominator is the multistart numerical C2-GW value, whereas",
            "each numerator below is an exact lower bound.",
            "",
            "| bound | median ratio | same-action median | different-action median | maximum ratio |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key in METHOD_KEYS:
        item = tightness[key]
        lines.append(
            f"| {METHOD_NAMES[key]} | "
            f"{item['median_ratio_to_computed_C2GW']:.3f} | "
            f"{item['median_same_action_ratio']:.3f} | "
            f"{item['median_different_action_ratio']:.3f} | "
            f"{item['maximum_ratio_to_computed_C2GW']:.3f} |"
        )
    lines.extend(["", "## Hierarchy checks", ""])
    for key, value in hierarchy.items():
        lines.append(f"- {key}: {value:.3e}")
    lines.extend(
        [
            "",
            "## Lower-bound geometry diagnostics",
            "",
            "The following lower-bound-only boards use the same sample ordering,",
            "action colors, and method order throughout:",
            "",
            "- `lower-bounds-heatmaps.png`: all five exact distance matrices;",
            "- `lower-bounds-mds.png`: classical MDS of each matrix;",
            "- `lower-bounds-single-linkage.png`: single-linkage dendrograms with",
            "  action-colored leaf strips.",
            "",
            "## Interpretation",
            "",
            "The first three invariant bounds are necessarily action-blind in",
            "this isometric experiment, so they cannot classify the three action",
            "labels.  The two C2^2 bounds compare orbit profiles and can therefore",
            "detect how the involution is arranged relative to the curve metric.",
            "Their performance measures how much of the successful C2-GW signal",
            "is already certified by tractable linear optimal-transport problems.",
            "",
        ]
    )
    (output_dir / "LOWER_BOUNDS_REPORT.md").write_text("\n".join(lines))


def run(output_dir: Path, reuse: bool = False) -> dict:
    started = time.perf_counter()
    cache_path = output_dir / "lower-bound-distance-matrices.npz"
    previous_results_path = output_dir / "lower-bound-results.json"
    previous_results = (
        json.loads(previous_results_path.read_text())
        if reuse and previous_results_path.exists()
        else {}
    )
    matrix_started = time.perf_counter()
    used_cache = bool(reuse and cache_path.exists())
    if used_cache:
        matrices, bases, records = _load_lower_bound_matrices(output_dir)
        matrix_runtime = previous_results.get("matrix_computation_runtime_seconds")
    else:
        matrices, bases, records = compute_lower_bound_matrices(output_dir)
        matrix_runtime = float(time.perf_counter() - matrix_started)
    ordinary_gw, c2_gw = _load_gw_matrices(output_dir)
    expected_shape = next(iter(matrices.values())).shape
    if ordinary_gw.shape != expected_shape or c2_gw.shape != expected_shape:
        raise ValueError("stored GW matrices do not match regenerated dataset")
    evaluations = evaluate_methods(matrices, ordinary_gw, c2_gw, records)
    hierarchy = hierarchy_diagnostics(matrices, c2_gw)
    tightness = tightness_statistics(matrices, c2_gw, records)
    mds = plot_mds_and_dendrograms(matrices, records, output_dir)
    plot_heatmaps(matrices, c2_gw, records, output_dir)
    lower_bound_mds = plot_lower_bound_mds(matrices, records, output_dir)
    plot_lower_bound_heatmaps(matrices, records, output_dir)
    plot_lower_bound_dendrograms(matrices, records, output_dir)
    plot_classification(evaluations, output_dir)
    plot_tightness(matrices, c2_gw, records, tightness, output_dir)
    np.savez_compressed(
        output_dir / "lower-bound-distance-matrices.npz",
        **matrices,
        ordinary_gw=ordinary_gw,
        c2_gw=c2_gw,
    )
    results = {
        "definition": {
            "order": 2,
            "normalization": "all five bounds include the manuscript factor 1/2",
            "measure": "uniform",
            "action": "isometric C2 point permutations",
            "optimization": "exact finite linear assignment; no entropic regularization",
            "number_of_spaces": len(records),
            "points_per_space": len(bases[0].points),
        },
        "classification": evaluations,
        "tightness": tightness,
        "hierarchy_diagnostics": hierarchy,
        "mds_positive_inertia_explained": mds,
        "lower_bound_only_mds_positive_inertia_explained": lower_bound_mds,
        "reused_cached_lower_bound_matrices": used_cache,
        "matrix_computation_runtime_seconds": matrix_runtime,
        "runtime_seconds": float(time.perf_counter() - started),
    }
    (output_dir / "lower-bound-results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    write_report(results, output_dir)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="reuse the exact cached lower-bound matrices and regenerate diagnostics",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    results = run(arguments.output, reuse=arguments.reuse)
    print(json.dumps(results["classification"], indent=2))
    print(f"runtime: {results['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
