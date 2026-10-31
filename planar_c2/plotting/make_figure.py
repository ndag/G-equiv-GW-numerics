#!/usr/bin/env python3
"""Draw the first saved ellipse with each of the three C2 actions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .. import curves as experiment


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = ROOT / "data" / "planar-c2"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "paper" / "figures"
FILENAME = "planar-c2-actions.png"
ACTION_KEYS = ("reflect-x", "reflect-y", "half-turn")
TITLES = (
    "Symmetry about the $y$-axis",
    "Symmetry about the $x$-axis",
    "Central symmetry",
)

def load_saved_ellipse(input_dir: Path):
    """Validate the saved metadata and regenerate the first ellipse in memory."""
    results_path = input_dir / "results.json"
    manifest_path = input_dir / "objects.csv"
    with results_path.open(encoding="utf-8") as handle:
        results = json.load(handle)
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"The saved object manifest is empty: {manifest_path}")
    expected_first = {
        "object_id": "0",
        "base_id": "0",
        "curve_type": "ellipse",
        "action_class": "reflect-x",
    }
    if any(rows[0].get(key) != value for key, value in expected_first.items()):
        raise ValueError("The first saved record must be object 0 on ellipse base 0.")
    if len(rows) < 3 or any(
        rows[index].get("base_id") != "0"
        or rows[index].get("curve_type") != "ellipse"
        or rows[index].get("action_class") != action
        for index, action in enumerate(ACTION_KEYS)
    ):
        raise ValueError("The first three saved records must share ellipse base 0.")

    saved_config = results["config"]
    dataset = results["dataset"]
    solver = results["solver"]
    if (
        solver.get("formulation") != "averaged_cost"
        or solver.get("optimization_domain") != "all_couplings"
        or solver.get("final_averaging") is not False
    ):
        raise ValueError("The saved run must use averaged cost over all couplings.")
    if saved_config.get("points_per_curve") != 24:
        raise ValueError("This manuscript figure requires the saved 24-point run.")
    if (
        dataset.get("group") != "C2"
        or dataset.get("points_per_curve") != 24
        or tuple(dataset.get("action_classes", ())) != ACTION_KEYS
        or dataset.get("number_of_action_samples") != len(rows)
    ):
        raise ValueError("Saved dataset metadata is inconsistent with the manifest.")

    import numpy as np

    config = experiment.Config(**saved_config)
    bases, records = experiment.make_dataset(config)
    if len(bases) != dataset["number_of_latent_curves"] or len(records) != len(rows):
        raise ValueError("The reproduced dataset size differs from the saved run.")
    for row, record in zip(rows, records, strict=True):
        identity = (
            int(row["object_id"]),
            int(row["base_id"]),
            row["curve_type"],
            row["action_class"],
        )
        expected = (record.object_id, record.base_id, record.family, record.action)
        if identity != expected:
            raise ValueError(f"Saved object {row['object_id']} differs from make_dataset.")
        for name, value in bases[record.base_id].parameters.items():
            if not np.isclose(float(row[name]), value, rtol=0.0, atol=1e-12):
                raise ValueError(f"Saved object {row['object_id']} has a different {name}.")

    base = bases[0]
    if base.base_id != 0 or base.family != "ellipse" or base.points.shape != (24, 2):
        raise ValueError("The reproduced base 0 is not the saved 24-point ellipse.")
    experiment.validate_curve(base)
    hashes = {
        name: hashlib.sha256((input_dir / name).read_bytes()).hexdigest()
        for name in ("results.json", "objects.csv")
    }
    hashes["planar_c2/curves.py"] = hashlib.sha256(Path(experiment.__file__).read_bytes()).hexdigest()
    return base, saved_config, hashes


def draw_figure(base, output_path: Path, saved_config: dict, hashes: dict) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.spatial.distance import cdist

    diameter = float(np.max(cdist(base.points, base.points)))
    points = base.points / diameter
    if not np.allclose(cdist(points, points), base.distance, rtol=0.0, atol=1e-12):
        raise ValueError("Plot coordinates must use the experiment's diameter normalization.")
    outline = experiment.curve_outline(points)
    common_xlim = (-0.56, 0.56)
    half_height = float(np.max(np.abs(points[:, 1]))) + 0.06
    common_ylim = (-half_height, half_height)

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "mathtext.fontset": "dejavusans",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    ):
        figure, axes = plt.subplots(1, 3, figsize=(8.4, 2.8), dpi=300)
        for axis, action_name, title in zip(axes, ACTION_KEYS, TITLES, strict=True):
            axis.plot(
                outline[:, 0], outline[:, 1], color="#BBBBBB", linewidth=1.0, zorder=1
            )
            action = base.actions[action_name]
            visited: set[int] = set()
            pair_count = 0
            for index, partner_value in enumerate(action):
                if index in visited:
                    continue
                partner = int(partner_value)
                if partner == index or int(action[partner]) != index:
                    raise ValueError(f"{action_name} must consist of 12 two-point orbits.")
                visited.update((index, partner))
                segment = points[[index, partner]]
                axis.plot(
                    segment[:, 0],
                    segment[:, 1],
                    color=experiment.ACTION_COLORS[action_name],
                    linewidth=0.95,
                    alpha=0.8,
                    zorder=2,
                )
                pair_count += 1
            if len(visited) != 24 or pair_count != 12:
                raise ValueError(f"{action_name} does not pair every saved point.")
            axis.scatter(
                points[:, 0],
                points[:, 1],
                s=16,
                color="#222222",
                edgecolors="white",
                linewidths=0.3,
                zorder=3,
            )
            axis.set_xlim(*common_xlim)
            axis.set_ylim(*common_ylim)
            axis.set_aspect("equal")
            axis.axis("off")
            axis.set_title(
                f"{title}\n{experiment.ACTION_FORMULAS[action_name]}",
                fontsize=12,
                color="#222222",
                linespacing=1.45,
                pad=10,
            )

        figure.tight_layout(pad=0.55, w_pad=1.1)
        figure.savefig(
            output_path,
            dpi=300,
            metadata={
                "Title": "Three C2 actions on the saved first ellipse",
                "Description": (
                    "Same diameter-normalized 24-point ellipse in all panels; "
                    "object IDs 0, 1, 2 share base 0. "
                    f"Saved configuration: {json.dumps(saved_config, sort_keys=True)}"
                ),
                "SourceFilesSHA256": json.dumps(hashes, sort_keys=True),
                "Builder": "planar_c2/plotting/make_figure.py",
                "BuilderSHA256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
        help="Directory containing the saved numerical inputs.",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Figure destination; defaults to runs/paper/figures.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help=f"Explicitly allow replacement of {FILENAME} only.",
    )
    args = parser.parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    output_path = output_dir / FILENAME
    if output_dir.is_relative_to(input_dir):
        parser.error("The output must be outside the numerical input directory.")
    if output_path.exists() and not args.overwrite:
        parser.error(f"Output already exists; use --overwrite to replace it: {output_path}")

    base, saved_config, hashes = load_saved_ellipse(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    draw_figure(base, output_path, saved_config, hashes)
    print(f"Saved {output_path} (2520 x 840 pixels; 8.4 x 2.8 inches at 300 dpi)")


if __name__ == "__main__":
    main()
