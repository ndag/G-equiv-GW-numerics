"""Load saved results and validate the statistics reported in the paper."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ACTION_KEYS = ("reflect-x", "reflect-y", "half-turn")
FAMILY_KEYS = ("ellipse", "superellipse", "pinched-oval", "four-lobed")
LOWER_KEYS = ("flb_g", "slb_g", "tlb_g", "slb_g2", "tlb_g2")
SUMMARY_KEYS = ("ordinary_gw", "slb_g2", "tlb_g2", "c2_gw")
COMPARISON_KEYS = ("ordinary_gw", *LOWER_KEYS, "c2_gw")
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
    """Return two classical-MDS coordinates and their fraction of positive inertia."""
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
    """Predict the class with the smallest mean distance to its three closest references."""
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
        # np.argmin selects the first minimum, so exact ties follow ACTION_KEYS.
        predictions.append(ACTION_KEYS[int(np.argmin(scores))])
    return predictions


def load_saved_statistics(input_dir: Path) -> tuple[dict, list[dict], dict, dict]:
    """Recompute classification, bound ratios, and MDS summaries from saved matrices."""
    hashes = source_hashes(input_dir)
    saved = read_json(input_dir / "results.json")
    objects = read_objects(input_dir / "objects.csv")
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
        "The saved results must contain all 1770 unordered pairs.",
    )
    require(
        saved["protocol"]["classification_neighbors_per_class"] == 3
        and tuple(saved["protocol"]["class_tie_order"]) == ACTION_KEYS,
        "Saved classification protocol differs.",
    )
    require(
        set(saved["classification"]) == set(COMPARISON_KEYS),
        "The saved summary must contain exactly seven classification methods.",
    )
    require(
        set(saved["median_lower_over_upper"]) == set(LOWER_KEYS),
        "The saved summary must contain exactly five tightness medians.",
    )
    require(
        set(saved["mds_positive_inertia_explained"]) == set(SUMMARY_KEYS),
        "The saved summary must contain exactly four MDS proportions.",
    )
    # Cross-check the GW matrices stored in both archives.
    with np.load(input_dir / "distance-matrices.npz", allow_pickle=False) as archive:
        require(
            set(archive.files) == {"ordinary_gw", "c2_gw"},
            "The saved distance archive must contain only ordinary_gw and c2_gw.",
        )
        matrices = {key: np.array(archive[key], dtype=float) for key in archive.files}
    with np.load(input_dir / "lower-bound-distance-matrices.npz", allow_pickle=False) as archive:
        require(
            set(archive.files) == set(COMPARISON_KEYS),
            "The saved lower-bound archive has unexpected methods.",
        )
        for key in ("ordinary_gw", "c2_gw"):
            require(
                bool(np.allclose(matrices[key], archive[key], rtol=0, atol=TOLERANCE)),
                f"The saved archives disagree on {key}.",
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
                f"{key} classification differs from the saved summary.",
            )
            require(
                predictions == summary[f"{prefix}_predictions"],
                f"{key} saved predictions differ from the saved matrix.",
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
            f"{key} tightness differs from the saved summary.",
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
            f"{key} MDS positive-inertia proportion differs from the saved summary.",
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
