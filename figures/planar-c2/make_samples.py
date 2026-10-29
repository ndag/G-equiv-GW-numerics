#!/usr/bin/env python3
"""Plot the twenty saved carriers without regenerating the experiment.

Only the manuscript PNG is written. The saved points, metrics, actions, and
object manifest are checked before plotting; the source hashes are stored
in the PNG metadata.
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
from scipy.spatial.distance import cdist


HERE = Path(__file__).resolve().parent
DEFAULT_EXPERIMENT_DIR = HERE.parents[1] / "experiments" / "planar-c2"
FILENAME = "planar-c2-samples.png"
FAMILY_KEYS = ("ellipse", "superellipse", "pinched-oval", "four-lobed")
FAMILY_LABELS = ("Ellipses", "Superellipses", "Pinched ovals", "Four-lobed\ncurves")
ACTION_KEYS = ("reflect-x", "reflect-y", "half-turn")
SOURCE_NAMES = (
    "objects.csv",
    "dataset.npz",
)


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_samples(experiment_dir: Path) -> tuple[np.ndarray, dict[str, str]]:
    source_dir = experiment_dir / "output"
    objects = read_manifest(source_dir / "objects.csv")
    if len(objects) != 60:
        raise ValueError("The canonical saved manifest must contain sixty objects.")

    with np.load(source_dir / "dataset.npz", allow_pickle=False) as data:
        points = data["points"].copy()
        distances = data["distances"]
        actions = data["actions"]
        if points.shape != (20, 24, 2) or distances.shape != (20, 24, 24):
            raise ValueError("The figure requires twenty saved 24-point carriers.")
        if actions.shape != (20, 3, 24) or tuple(data["action_order"]) != ACTION_KEYS:
            raise ValueError("The saved action arrays differ from the experiment.")
        if not np.isfinite(points).all() or not np.isfinite(distances).all():
            raise ValueError("Saved coordinates and distances must be finite.")

        for base_id, carrier in enumerate(points):
            family = FAMILY_KEYS[base_id // 5]
            for action_index, action in enumerate(ACTION_KEYS):
                object_id = 3 * base_id + action_index
                row = objects[object_id]
                identity = (
                    int(row["object_id"]), int(row["base_id"]),
                    row["curve_type"], row["action_class"],
                )
                if identity != (object_id, base_id, family, action):
                    raise ValueError(f"Unexpected identity at saved object {object_id}.")
                for key in ("a", "b", "power", "amplitude"):
                    if not np.isfinite(float(row[key])):
                        raise ValueError(f"The saved manifest has a nonfinite parameter {key}.")
                if (
                    data["object_ids"][object_id] != object_id
                    or data["base_ids"][object_id] != base_id
                    or data["curve_families"][object_id] != family
                    or data["object_actions"][object_id] != action
                ):
                    raise ValueError("The canonical coordinate archive and manifest differ.")
                permutation = actions[base_id, action_index]
                signs = ((-1, 1), (1, -1), (-1, -1))[action_index]
                if not np.array_equal(np.sort(permutation), np.arange(24)):
                    raise ValueError("Each saved generator must be a permutation.")
                if not np.allclose(carrier[permutation], carrier * signs, rtol=0, atol=1e-12):
                    raise ValueError(f"The saved {action} action does not match its coordinates.")

            diameter = float(cdist(carrier, carrier).max())
            if diameter <= 0:
                raise ValueError("The sampled diameter must be positive.")
            points[base_id] = carrier / diameter
            if not np.allclose(cdist(points[base_id], points[base_id]), distances[base_id], rtol=0, atol=1e-12):
                raise ValueError("Normalized coordinates must reproduce the saved metric.")

    hashes = {
        name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
        for name in SOURCE_NAMES
    }
    return points, hashes


def draw_samples(points: np.ndarray, hashes: dict[str, str], output_path: Path) -> None:
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    ):
        figure, axes = plt.subplots(4, 5, figsize=(9.0, 5.5), dpi=300)
        figure.subplots_adjust(left=0.19, right=0.99, bottom=0.025, top=0.93,
                               wspace=0.08, hspace=0.08)
        limit = max(0.55, float(np.abs(points).max()) + 0.025)
        for base_id, axis in enumerate(axes.flat):
            carrier = points[base_id]
            order = np.argsort(np.arctan2(carrier[:, 1], carrier[:, 0]))
            outline = carrier[np.r_[order, order[:1]]]
            axis.plot(outline[:, 0], outline[:, 1], color="#9CA9B4", linewidth=1.05,
                      zorder=1)
            axis.scatter(carrier[:, 0], carrier[:, 1], s=15, color="#294D67",
                         edgecolors="white", linewidths=0.25, zorder=2)
            axis.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
            axis.axis("off")
            row, column = divmod(base_id, 5)
            if row == 0:
                axis.set_title(f"Variation {column + 1}", fontsize=13, pad=9)

        for row, label in enumerate(FAMILY_LABELS):
            position = axes[row, 0].get_position()
            figure.text(0.17, (position.y0 + position.y1) / 2, label,
                        ha="right", va="center", fontsize=14, linespacing=1.2)
        figure.savefig(
            output_path, dpi=300,
            metadata={
                "Title": "Twenty sampled planar carriers in the C2 experiment",
                "Description": (
                    "Four families, five variations each, twenty-four points per carrier. "
                    "Coordinates are normalized by each sampled diameter; common equal "
                    "axis limits are used. Segments connect angle-ordered points as a "
                    "visual guide, not as metric edges. "
                    "Saved coordinates are read from the canonical dataset archive."
                ),
                "SourceFilesSHA256": json.dumps(hashes, sort_keys=True),
                "Builder": "figures/planar-c2/make_samples.py",
                "BuilderSHA256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--output", type=Path, default=HERE, help="Manuscript figure directory.")
    parser.add_argument("--overwrite", action="store_true", help=f"Replace only {FILENAME}.")
    args = parser.parse_args()
    experiment_dir = args.experiment_dir.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    output_path = output_dir / FILENAME
    if output_dir.is_relative_to(experiment_dir):
        parser.error("The output must be outside the read-only experiment directory.")
    if output_path.exists() and not args.overwrite:
        parser.error(f"Output already exists; use --overwrite to replace {output_path}.")

    points, hashes = load_samples(experiment_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    draw_samples(points, hashes, output_path)
    print(f"Validated all twenty saved carriers; wrote {output_path} (2700 x 1650 pixels).")


if __name__ == "__main__":
    main()
