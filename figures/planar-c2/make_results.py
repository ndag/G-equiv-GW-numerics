#!/usr/bin/env python3
"""Draw figures from the canonical full 60-space averaged-cost planar C2 run.

This builder only reads saved CSV, JSON, and NPZ artifacts. It does not import
experiment code, regenerate the dataset, or run any transport/GW solver.
The plotted classification scores, tightness statistics, and MDS proportions
are independently recomputed from the saved matrices and checked against the
saved summaries. Every PNG contains the source-file SHA256 hashes and plotted
statistics.

From the manuscript repository:
    python figures/planar-c2/make_results.py
Add --overwrite to replace only the four manuscript PNGs produced here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import ScaledTranslation
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform


HERE = Path(__file__).resolve().parent
DEFAULT_EXPERIMENT_DIR = HERE.parents[1] / "experiments" / "planar-c2"
FILENAMES = (
    "planar-c2-distance-matrices.png",
    "planar-c2-results.png",
    "planar-c2-mds.png",
    "planar-c2-dendrograms.png",
)
ACTION_KEYS = ("reflect-x", "reflect-y", "half-turn")
ACTION_LABELS = ("y-axis", "x-axis", "Central")
ACTION_NAMES = {
    "reflect-x": "Symmetry about the $y$-axis",
    "reflect-y": "Symmetry about the $x$-axis",
    "half-turn": "Central symmetry",
}
ACTION_COLORS = {
    "reflect-x": "#4C78A8",
    "reflect-y": "#F58518",
    "half-turn": "#54A24B",
}
FAMILY_KEYS = ("ellipse", "superellipse", "pinched-oval", "four-lobed")
FAMILY_NAMES = {
    "ellipse": "Ellipse",
    "superellipse": "Rounded rectangle",
    "pinched-oval": "Pinched oval",
    "four-lobed": "Four-lobed",
}
FAMILY_MARKERS = {
    "ellipse": "o",
    "superellipse": "s",
    "pinched-oval": "^",
    "four-lobed": "D",
}
LOWER_KEYS = ("flb_g", "slb_g", "tlb_g", "slb_g2", "tlb_g2")
SUMMARY_KEYS = ("ordinary_gw", "slb_g2", "tlb_g2", "c2_gw")
COMPARISON_KEYS = ("ordinary_gw", *LOWER_KEYS, "c2_gw")
METHOD_LABELS = {
    "ordinary_gw": "GW",
    "flb_g": r"$\mathrm{FLB}_2^{C_2}$",
    "slb_g": r"$\mathrm{SLB}_2^{C_2}$",
    "tlb_g": r"$\mathrm{TLB}_2^{C_2}$",
    "slb_g2": r"$\mathrm{SLB}_2^{C_2\times C_2}$",
    "tlb_g2": r"$\mathrm{TLB}_2^{C_2\times C_2}$",
    "c2_gw": "$C_2$-Equivariant GW",
}
SOURCE_NAMES = (
    "objects.csv",
    "results.json",
    "distance-matrices.npz",
    "lower-bound-distance-matrices.npz",
)
TOLERANCE = 1e-12


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_objects(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def source_hashes(source_dir: Path) -> dict:
    return {
        name: {
            "path": name,
            "sha256": hashlib.sha256((source_dir / name).read_bytes()).hexdigest(),
        }
        for name in SOURCE_NAMES
    }


def validate_objects(objects: list[dict]) -> None:
    require(len(objects) == 60, "The manuscript requires all 60 saved objects.")
    for base_id in range(20):
        family = FAMILY_KEYS[base_id // 5]
        for action_index, action in enumerate(ACTION_KEYS):
            object_id = 3 * base_id + action_index
            row = objects[object_id]
            identity = (
                int(row["object_id"]), int(row["base_id"]),
                row["curve_type"], row["action_class"],
            )
            require(
                identity == (object_id, base_id, family, action),
                f"Unexpected object identity/order at saved row {object_id}.",
            )
            for field in ("a", "b", "power", "amplitude"):
                require(
                    bool(np.isfinite(float(row[field]))),
                    f"Nonfinite parameter {field} for saved object {object_id}.",
                )


def validate_matrix(key: str, matrix: np.ndarray) -> None:
    require(matrix.shape == (60, 60), f"{key} is not a full 60-by-60 matrix.")
    require(bool(np.all(np.isfinite(matrix))), f"{key} contains nonfinite values.")
    require(float(np.min(matrix)) >= -TOLERANCE, f"{key} contains negative values.")
    require(
        bool(np.allclose(matrix, matrix.T, rtol=0, atol=TOLERANCE)),
        f"{key} is not symmetric.",
    )
    require(
        bool(np.allclose(np.diag(matrix), 0, rtol=0, atol=TOLERANCE)),
        f"{key} has a nonzero diagonal.",
    )


def classical_mds(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the first two classical-MDS coordinates and positive inertia."""
    size = len(matrix)
    centering = np.eye(size) - np.ones((size, size)) / size
    gram = -0.5 * centering @ (matrix**2) @ centering
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    retained = np.maximum(values[:2], 0.0)
    coordinates = vectors[:, :2] * np.sqrt(retained)
    positive_total = float(np.maximum(values, 0.0).sum())
    explained = 0.0 if positive_total == 0 else float(retained.sum() / positive_total)
    return coordinates, explained


def class_predictions(matrix: np.ndarray, objects: list[dict], held_out: bool) -> list[str]:
    """Saved protocol: mean of the three closest references in each class."""
    predictions = []
    for query_index, query in enumerate(objects):
        scores = []
        exclusion_key = "curve_type" if held_out else "base_id"
        expected_reference_count = 15 if held_out else 19
        for action in ACTION_KEYS:
            candidates = [
                matrix[query_index, reference_index]
                for reference_index, reference in enumerate(objects)
                if reference["action_class"] == action
                and reference[exclusion_key] != query[exclusion_key]
            ]
            require(
                len(candidates) == expected_reference_count,
                "The saved classification reference count is inconsistent.",
            )
            scores.append(float(np.mean(np.sort(candidates)[:3])))
        # np.argmin retains the saved action order for exact score ties.
        predictions.append(ACTION_KEYS[int(np.argmin(scores))])
    return predictions


def load_saved_statistics(experiment_dir: Path) -> tuple[dict, list[dict], dict, dict]:
    """Validate and recompute every plotted statistic from canonical artifacts."""
    source_dir = experiment_dir / "output"
    hashes = source_hashes(source_dir)
    saved = read_json(source_dir / "results.json")
    objects = read_objects(source_dir / "objects.csv")
    validate_objects(objects)
    dataset = saved["dataset"]
    require(dataset["number_of_latent_curves"] == 20, "Expected 20 saved carriers.")
    require(dataset["number_of_action_samples"] == 60, "Expected 60 saved spaces.")
    require(dataset["points_per_curve"] == 24, "Expected 24 points per saved carrier.")
    require(tuple(dataset["action_classes"]) == ACTION_KEYS, "Action order differs.")
    require(tuple(dataset["curve_types"]) == FAMILY_KEYS, "Curve family order differs.")
    require(saved["config"]["curves_per_type"] == 5, "Expected five curves per family.")
    require(saved["config"]["points_per_curve"] == 24, "Expected the saved 24-point configuration.")
    require(
        saved["solver"]["formulation"] == "averaged_cost"
        and saved["solver"]["optimization_domain"] == "all_couplings"
        and saved["solver"]["final_averaging"] is False,
        "The saved C2 comparison must use averaged cost over all couplings without final averaging.",
    )
    require(
        saved["computed_pair_count"] == saved["total_pair_count"] == 1770,
        "The canonical results must contain all 1770 unordered pairs.",
    )
    require(
        saved["protocol"]["classification_neighbors_per_class"] == 3
        and tuple(saved["protocol"]["class_tie_order"]) == ACTION_KEYS,
        "Saved classification protocol differs.",
    )
    require(
        set(saved["classification"]) == set(COMPARISON_KEYS),
        "The canonical summary must contain exactly seven classification methods.",
    )
    require(
        set(saved["median_lower_over_upper"]) == set(LOWER_KEYS),
        "The canonical summary must contain exactly five tightness medians.",
    )
    require(
        set(saved["mds_positive_inertia_explained"]) == set(SUMMARY_KEYS),
        "The canonical summary must contain exactly four MDS proportions.",
    )
    # All panels share c2_gw from this single authoritative archive. The second
    # archive is checked for consistency and supplies only the five bounds.
    with np.load(source_dir / "distance-matrices.npz", allow_pickle=False) as archive:
        require(
            set(archive.files) == {"ordinary_gw", "c2_gw"},
            "The canonical distance archive must contain only ordinary_gw and c2_gw.",
        )
        matrices = {key: np.array(archive[key], dtype=float) for key in archive.files}
    with np.load(source_dir / "lower-bound-distance-matrices.npz", allow_pickle=False) as archive:
        require(
            set(archive.files) == set(COMPARISON_KEYS),
            "The canonical lower-bound archive has unexpected methods.",
        )
        for key in ("ordinary_gw", "c2_gw"):
            require(
                bool(np.allclose(matrices[key], archive[key], rtol=0, atol=TOLERANCE)),
                f"The canonical archives disagree on {key}.",
            )
        matrices.update({key: np.array(archive[key], dtype=float) for key in LOWER_KEYS})
    for key, matrix in matrices.items():
        validate_matrix(key, matrix)
    rows, columns = np.triu_indices(60, k=1)
    require(len(rows) == saved["computed_pair_count"], "Saved pair coverage is incomplete.")

    accuracies = {}
    truth = np.array([row["action_class"] for row in objects])
    for key in COMPARISON_KEYS:
        values = []
        for held_out in (False, True):
            predictions = class_predictions(matrices[key], objects, held_out)
            accuracy = float(np.mean(truth == np.array(predictions)))
            prefix = "same_family_excluded" if held_out else "same_curve_excluded"
            summary = saved["classification"][key]
            require(
                np.isclose(accuracy, summary[f"{prefix}_accuracy"], rtol=0, atol=TOLERANCE),
                f"{key} classification differs from the canonical summary.",
            )
            require(
                predictions == summary[f"{prefix}_predictions"],
                f"{key} saved predictions differ from the canonical matrix.",
            )
            values.append(accuracy)
        accuracies[key] = values

    upper = matrices["c2_gw"][rows, columns]
    require(bool(np.all(upper > 1e-10)), "All-pair tightness requires positive averaged-cost upper bounds.")
    ratios = {}
    for key in LOWER_KEYS:
        ratio = float(np.median(matrices[key][rows, columns] / upper))
        require(
            np.isclose(ratio, saved["median_lower_over_upper"][key], rtol=0, atol=TOLERANCE),
            f"{key} tightness differs from the canonical summary.",
        )
        require(
            float(np.max(matrices[key][rows, columns] - upper)) <= TOLERANCE,
            f"{key} exceeds the saved averaged-cost upper bound.",
        )
        ratios[key] = ratio

    mds_proportions = {
        key: classical_mds(matrices[key])[1] for key in SUMMARY_KEYS
    }
    for key in SUMMARY_KEYS:
        require(
            np.isclose(
                mds_proportions[key], saved["mds_positive_inertia_explained"][key],
                rtol=0, atol=TOLERANCE,
            ),
            f"{key} MDS positive-inertia proportion differs from the canonical summary.",
        )

    statistics = {
        "number_of_spaces": 60,
        "number_of_carriers": 20,
        "points_per_carrier": 24,
        "unordered_pair_count": 1770,
        "solver_formulation": "averaged_cost",
        "solver_optimization_domain": "all_couplings",
        "solver_final_averaging": False,
        "action_order": list(ACTION_KEYS),
        "classification_neighbors_per_class": 3,
        "classification_reference_counts_per_class": [19, 15],
        "classification_protocols": ["carrier excluded", "family held out"],
        "classification_accuracies": accuracies,
        "all_pair_median_lower_over_averaged_cost_upper": ratios,
        "mds_positive_inertia_explained": mds_proportions,
    }
    return matrices, objects, statistics, hashes


def png_metadata(title: str, statistics: dict, hashes: dict) -> dict[str, str]:
    return {
        "Title": title,
        "Description": "Full saved planar C2 run: 60 spaces, 24 points per carrier, 1770 unordered pairs. C2-equivariant GW uses averaged cost over all couplings without final averaging. GW values are feasible upper bounds.",
        "SourceFilesSHA256": json.dumps(hashes, sort_keys=True),
        "PlottedStatistics": json.dumps(statistics, sort_keys=True),
        "Builder": "figures/planar-c2/make_results.py",
        "BuilderSHA256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "Libraries": json.dumps(
            {
                "matplotlib": matplotlib.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
            sort_keys=True,
        ),
    }


def draw_distance_matrices(matrices: dict, objects: list[dict], destination: Path, metadata: dict) -> None:
    order = np.array([
        index for action in ACTION_KEYS
        for index, record in enumerate(objects) if record["action_class"] == action
    ])
    for block in range(3):
        require(
            [int(objects[index]["base_id"]) for index in order[20 * block:20 * (block + 1)]] == list(range(20)),
            "Heatmap ordering must preserve carrier order within each action block.",
        )
    panels = (
        ("ordinary_gw", "GW"),
        ("slb_g2", METHOD_LABELS["slb_g2"]),
        ("tlb_g2", METHOD_LABELS["tlb_g2"]),
        ("c2_gw", "$C_2$-Equivariant GW"),
    )
    common_maximum = float(max(np.max(matrices[key]) for key, _ in panels))
    figure, axes = plt.subplots(2, 2, figsize=(7.7, 6.65), layout="constrained")
    figure.get_layout_engine().set(wspace=0.08)
    for axis, (key, title) in zip(axes.ravel(), panels, strict=True):
        plotted = matrices[key][np.ix_(order, order)]
        artist = axis.imshow(plotted, cmap="magma", vmin=0, vmax=common_maximum, interpolation="nearest")
        for boundary in (19.5, 39.5):
            axis.axhline(boundary, color="white", linewidth=0.7, alpha=0.85)
            axis.axvline(boundary, color="white", linewidth=0.7, alpha=0.85)
        axis.set_xticks((9.5, 29.5, 49.5), ACTION_LABELS)
        axis.set_yticks((9.5, 29.5, 49.5), ACTION_LABELS)
        axis.tick_params(length=0, pad=5)
        axis.set_title(title, pad=9, fontsize=13)
        for spine in axis.spines.values():
            spine.set_visible(False)
    colorbar = figure.colorbar(artist, ax=axes, fraction=0.04, pad=0.025, shrink=0.88)
    colorbar.set_label("Comparison value (common scale)", fontsize=12)
    colorbar.ax.tick_params(labelsize=11)
    figure.savefig(
        destination, dpi=300, facecolor="white", metadata=metadata,
        bbox_inches="tight", pad_inches=0.08,
    )
    plt.close(figure)


def draw_results(statistics: dict, destination: Path, metadata: dict) -> None:
    figure, (classification, tightness) = plt.subplots(
        1, 2, figsize=(8.2, 4.8), gridspec_kw={"width_ratios": (1.7, 1)},
    )
    figure.subplots_adjust(left=0.245, right=0.97, bottom=0.145, top=0.84, wspace=0.68)
    positions = np.arange(len(COMPARISON_KEYS))
    height = 0.32
    colors = ("#4C78A8", "#E59A37")
    for protocol, (offset, color) in enumerate(zip((-0.18, 0.18), colors, strict=True)):
        values = [statistics["classification_accuracies"][key][protocol] for key in COMPARISON_KEYS]
        bars = classification.barh(positions + offset, values, height=height, color=color)
        for bar, value in zip(bars, values, strict=True):
            classification.text(
                value - 0.025, bar.get_y() + bar.get_height() / 2,
                f"{100 * value:.1f}%" if value < 1 else "100%",
                ha="right", va="center", color="white", fontsize=10.5, fontweight="bold",
            )
    classification.axvline(1 / 3, linestyle=":", color="#777777", linewidth=1, zorder=0)
    classification.set_xlim(0, 1)
    classification.set_ylim(len(COMPARISON_KEYS) - 0.5, -0.5)
    classification.set_yticks(positions, [METHOD_LABELS[key] for key in COMPARISON_KEYS])
    classification.set_xticks((0, 0.5, 1))
    classification.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    classification.set_xlabel("Action classification accuracy", fontsize=11.5)
    classification.set_title("(a) Action classification", fontsize=13, pad=36)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color) for color in colors]
    classification.legend(
        handles, ("Carrier excluded", "Family held out"), loc="lower left",
        bbox_to_anchor=(-0.03, 1.015), ncol=1, frameon=False,
        fontsize=10.5, borderaxespad=0, handlelength=1.2, labelspacing=0.25,
    )

    ratio_positions = np.arange(len(LOWER_KEYS))
    ratios = [statistics["all_pair_median_lower_over_averaged_cost_upper"][key] for key in LOWER_KEYS]
    ratio_colors = ("#969696", "#969696", "#969696", "#4C78A8", "#4C78A8")
    bars = tightness.barh(ratio_positions, ratios, height=0.56, color=ratio_colors)
    for bar, ratio in zip(bars, ratios, strict=True):
        inside = ratio > 0.65
        tightness.text(
            ratio - 0.035 if inside else ratio + 0.028,
            bar.get_y() + bar.get_height() / 2, f"{ratio:.3f}",
            ha="right" if inside else "left", va="center", fontsize=11,
            color="white" if inside else "#222222",
            fontweight="bold" if inside else "normal",
        )
    tightness.set_yticks(ratio_positions, [METHOD_LABELS[key] for key in LOWER_KEYS])
    tightness.set_ylim(len(LOWER_KEYS) - 0.5, -0.5)
    tightness.set_xlim(0, 1)
    tightness.set_xticks((0, 0.5, 1))
    tightness.set_xlabel("Median lower bound /\naveraged-cost upper bound", fontsize=11.5)
    tightness.set_title("(b) Tightness", fontsize=13, pad=36)
    tightness.text(
        0.0, 1.02, "All 1770 unordered pairs", transform=tightness.transAxes,
        ha="left", va="bottom", fontsize=10.5, color="#555555",
    )
    for axis in (classification, tightness):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E5E5E5", linewidth=0.7)
        axis.tick_params(axis="y", length=0, pad=6, labelsize=11)
        axis.tick_params(axis="x", labelsize=10.5, length=3)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#999999")
    figure.savefig(
        destination, dpi=300, facecolor="white", metadata=metadata,
        bbox_inches="tight", pad_inches=0.08,
    )
    plt.close(figure)


def action_and_family_handles() -> list[Line2D]:
    return [
        Line2D(
            [], [], marker="o", linestyle="", color=ACTION_COLORS[action],
            label=ACTION_NAMES[action], markersize=6,
        )
        for action in ACTION_KEYS
    ] + [
        Line2D(
            [], [], marker=FAMILY_MARKERS[family], linestyle="", color="#555555",
            label=FAMILY_NAMES[family], markersize=6,
        )
        for family in FAMILY_KEYS
    ]


def draw_mds(
    matrices: dict, objects: list[dict], statistics: dict,
    destination: Path, metadata: dict,
) -> None:
    panels = (
        ("ordinary_gw", "GW"),
        ("slb_g2", METHOD_LABELS["slb_g2"]),
        ("tlb_g2", METHOD_LABELS["tlb_g2"]),
        ("c2_gw", r"$C_2$-Equivariant GW"),
    )
    offsets = {"reflect-x": -3.6, "reflect-y": 0.0, "half-turn": 3.6}
    figure, axes = plt.subplots(2, 2, figsize=(7.8, 6.9), layout="constrained")
    for axis, (key, label) in zip(axes.ravel(), panels, strict=True):
        coordinates, explained = classical_mds(matrices[key])
        require(
            np.isclose(
                explained,
                statistics["mds_positive_inertia_explained"][key],
                rtol=0,
                atol=TOLERANCE,
            ),
            f"{key} MDS proportion changed during plotting.",
        )
        for action in ACTION_KEYS:
            for family in FAMILY_KEYS:
                selected = [
                    index for index, record in enumerate(objects)
                    if record["action_class"] == action
                    and record["curve_type"] == family
                ]
                artist = axis.scatter(
                    coordinates[selected, 0], coordinates[selected, 1],
                    marker=FAMILY_MARKERS[family], color=ACTION_COLORS[action],
                    s=30, edgecolor="white", linewidth=0.35,
                )
                if key == "ordinary_gw":
                    artist.set_offset_transform(
                        axis.transData
                        + ScaledTranslation(
                            offsets[action] / 72.0, 0.0, figure.dpi_scale_trans
                        )
                    )
        if key == "ordinary_gw":
            axis.text(
                0.02, 0.98, "Display offsets only; action copies coincide",
                transform=axis.transAxes, ha="left", va="top",
                fontsize=8.2, color="#555555",
            )
        axis.set_title(f"{label} ({100 * explained:.1f}%)", fontsize=12.5, pad=7)
        axis.set_xlabel("MDS 1")
        axis.set_ylabel("MDS 2")
        axis.set_aspect("equal", adjustable="datalim")
        axis.grid(color="#E8E8E8", linewidth=0.55)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)
    figure.legend(
        handles=action_and_family_handles(), loc="outside upper center",
        ncol=4, frameon=False, fontsize=9.2,
    )
    figure.savefig(
        destination, dpi=300, facecolor="white", metadata=metadata,
        bbox_inches="tight", pad_inches=0.08,
    )
    plt.close(figure)


def draw_dendrograms(
    matrices: dict, objects: list[dict], destination: Path, metadata: dict,
) -> None:
    panels = (
        ("ordinary_gw", "GW"),
        ("slb_g2", METHOD_LABELS["slb_g2"]),
        ("tlb_g2", METHOD_LABELS["tlb_g2"]),
        ("c2_gw", r"$C_2$-Equivariant GW"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(7.8, 6.55), layout="constrained")
    for axis, (key, label) in zip(axes.ravel(), panels, strict=True):
        hierarchy = linkage(
            squareform(matrices[key], checks=True),
            method="single",
            optimal_ordering=True,
        )
        tree = dendrogram(
            hierarchy, ax=axis, no_labels=True, color_threshold=0,
            above_threshold_color="#777777",
        )
        leaves = tree["leaves"]
        leaf_x = 5.0 + 10.0 * np.arange(len(leaves))
        axis.scatter(
            leaf_x, np.full(len(leaves), 0.016),
            transform=axis.get_xaxis_transform(), marker="s", s=12,
            color=[ACTION_COLORS[objects[index]["action_class"]] for index in leaves],
            linewidth=0, clip_on=False, zorder=5,
        )
        axis.set_title(label, fontsize=12.5, pad=7)
        axis.set_xlabel("Samples")
        axis.set_ylabel("Comparison value")
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)
        for collection in axis.collections[:-1]:
            collection.set_linewidth(0.8)
    figure.legend(
        handles=[
            Line2D(
                [], [], marker="s", linestyle="", color=ACTION_COLORS[action],
                label=ACTION_NAMES[action], markersize=6,
            )
            for action in ACTION_KEYS
        ],
        loc="outside upper center", ncol=3, frameon=False, fontsize=9.5,
    )
    figure.savefig(
        destination, dpi=300, facecolor="white", metadata=metadata,
        bbox_inches="tight", pad_inches=0.08,
    )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--output", type=Path, default=HERE, help="Manuscript PNG destination directory.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacement of the four generated manuscript PNGs only.")
    args = parser.parse_args()
    experiment_dir = args.experiment_dir.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    if output_dir.is_relative_to(experiment_dir):
        parser.error("The PNG destination must be outside the read-only source experiment.")
    paths = [output_dir / filename for filename in FILENAMES]
    if any(path.resolve().is_relative_to(experiment_dir) for path in paths):
        parser.error("A PNG destination resolves inside the read-only source experiment.")
    if not args.overwrite:
        for path in paths:
            if path.exists():
                parser.error(f"Output exists; use --overwrite to replace it: {path}")

    matrices, objects, statistics, hashes = load_saved_statistics(experiment_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 12,
        "mathtext.fontset": "dejavusans", "figure.facecolor": "white",
        "savefig.facecolor": "white", "axes.labelcolor": "#222222",
        "text.color": "#222222", "xtick.color": "#222222", "ytick.color": "#222222",
    }):
        draw_distance_matrices(
            matrices, objects, paths[0], png_metadata("Planar C2 comparison matrices", statistics, hashes),
        )
        draw_results(
            statistics, paths[1], png_metadata("Planar C2 action classification and lower-bound tightness", statistics, hashes),
        )
        draw_mds(
            matrices, objects, statistics, paths[2],
            png_metadata("Planar C2 multidimensional scaling", statistics, hashes),
        )
        draw_dendrograms(
            matrices, objects, paths[3],
            png_metadata("Planar C2 single-linkage dendrograms", statistics, hashes),
        )
    require(hashes == source_hashes(experiment_dir / "output"), "A source artifact changed during figure generation.")
    for path in paths:
        print(f"Saved {path}")
    print("Validated 60 spaces, 1770 pairs, all seven classification comparisons, and five all-pair tightness medians.")
    print("All source artifact hashes are unchanged and embedded in all four PNGs.")


if __name__ == "__main__":
    main()
