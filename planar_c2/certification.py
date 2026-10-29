#!/usr/bin/env python3
"""Certify the saved synthetic C2 action-classification run.

The saved ``c2_gw`` matrix contains values of the Haar-averaged cost at raw
ordinary uniform couplings, optimized over all such couplings. Consequently it
is an entrywise *upper* bound U on the unknown
global optimum.  The saved ``tlb_g2`` matrix is the exactly solved
TLB_2^{C2^2}, hence an entrywise *lower* bound L.  This script checks

    L_ij <= d^C2_GW(X_i, X_j) <= U_ij

and propagates those intervals through two classification rules:

1. 1-nearest-neighbour classification;
2. the experiment's saved protocol: the mean of the three nearest references
   in each class, followed by the class with the smallest mean.

For either rule, if the upper score of one class is strictly smaller than the
lower scores of every other class, its prediction is certified independently
of which globally optimal C2-GW distances occur inside the intervals.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "planar-c2"
DEFAULT_OUTPUT = ROOT / "runs" / "certification"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(output_dir: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    metadata = json.loads((output_dir / "results.json").read_text())
    solver = metadata.get("solver", {})
    if (solver.get("formulation") != "averaged_cost"
            or solver.get("optimization_domain") != "all_couplings"
            or solver.get("final_averaging") is not False):
        raise ValueError("Certification requires the saved averaged-cost run on all couplings")
    matrix_path = output_dir / "lower-bound-distance-matrices.npz"
    manifest_path = output_dir / "objects.csv"
    with np.load(matrix_path, allow_pickle=False) as archive:
        lower = np.asarray(archive["tlb_g2"], dtype=float)
        upper = np.asarray(archive["c2_gw"], dtype=float)
    with manifest_path.open(newline="") as handle:
        records = list(csv.DictReader(handle))

    if lower.shape != upper.shape or lower.ndim != 2 or lower.shape[0] != lower.shape[1]:
        raise ValueError("saved lower and upper matrices must be square with the same shape")
    if lower.shape[0] != len(records):
        raise ValueError("objects.csv order/size does not match the saved matrices")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("saved matrices must have finite entries")
    if np.min(lower) < -1e-12 or np.min(upper) < -1e-12:
        raise ValueError("saved matrices must be nonnegative")
    if not np.allclose(lower, lower.T, atol=1e-12, rtol=0) or not np.allclose(upper, upper.T, atol=1e-12, rtol=0):
        raise ValueError("saved matrices must be symmetric")
    if np.max(np.abs(np.diag(lower))) > 1e-12 or np.max(np.abs(np.diag(upper))) > 1e-12:
        raise ValueError("saved matrices must have zero diagonals")
    with np.load(output_dir / "distance-matrices.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["c2_gw"], upper):
            raise ValueError("saved distance archives disagree on the C2 upper bound")
    return lower, upper, records


def summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "minimum": float(np.min(values)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "maximum": float(np.max(values)),
    }


def pairwise_bracket_diagnostics(
    lower: np.ndarray,
    upper: np.ndarray,
    records: list[dict[str, str]],
    tolerance: float,
) -> dict[str, object]:
    row, column = np.triu_indices(len(records), k=1)
    lower_values = lower[row, column]
    upper_values = upper[row, column]
    slack = upper_values - lower_values
    positive = upper_values > tolerance
    ratios = lower_values[positive] / upper_values[positive]
    relative_width = slack[positive] / upper_values[positive]
    same_action = np.asarray(
        [
            records[i]["action_class"] == records[j]["action_class"]
            for i, j in zip(row, column)
        ],
        dtype=bool,
    )

    def subset(mask: np.ndarray) -> dict[str, object]:
        valid = mask & positive
        subset_slack = slack[mask]
        subset_ratio = ratios[mask[positive]]
        subset_width = relative_width[mask[positive]]
        return {
            "pair_count": int(np.sum(mask)),
            "globally_optimal_value_certified_count": int(
                np.sum(np.abs(subset_slack) <= tolerance)
            ),
            "absolute_gap_U_minus_L": summary(subset_slack),
            "ratio_L_over_U": summary(subset_ratio),
            "relative_interval_width_(U-L)/U": summary(subset_width),
            "fraction_relative_width_at_most_0.05": float(np.mean(subset_width <= 0.05)),
            "fraction_relative_width_at_most_0.10": float(np.mean(subset_width <= 0.10)),
        }

    all_pairs = np.ones(len(row), dtype=bool)
    return {
        "unordered_off_diagonal_pair_count": int(len(row)),
        "tolerance": tolerance,
        "lower_bound_violation_count": int(np.sum(lower_values > upper_values + tolerance)),
        "maximum_L_minus_U": float(np.max(lower_values - upper_values)),
        "all_pairs": subset(all_pairs),
        "same_action_pairs": subset(same_action),
        "different_action_pairs": subset(~same_action),
    }


def k_smallest_mean(values: np.ndarray, k: int) -> float:
    values = np.asarray(values, dtype=float)
    if k < 1 or len(values) < k:
        raise ValueError(f"need at least {k} candidates, received {len(values)}")
    return float(np.mean(np.partition(values, k - 1)[:k]))


def candidate_filter(mode: str, query: dict[str, str]) -> Callable[[dict[str, str]], bool]:
    if mode == "base_excluded":
        return lambda reference: reference["base_id"] != query["base_id"]
    if mode == "held_out_family":
        return lambda reference: reference["curve_type"] != query["curve_type"]
    raise ValueError(f"unknown evaluation mode: {mode}")


def interval_classification_certificate(
    lower: np.ndarray,
    upper: np.ndarray,
    records: list[dict[str, str]],
    mode: str,
    neighbors_per_class: int,
    tolerance: float,
) -> dict[str, object]:
    classes = tuple(dict.fromkeys(record["action_class"] for record in records))
    upper_predictions: list[str] = []
    lower_score_predictions: list[str] = []
    certified_predictions: list[str | None] = []
    certificate_margins: list[float] = []

    for i, query in enumerate(records):
        eligible = candidate_filter(mode, query)
        lower_scores: list[float] = []
        upper_scores: list[float] = []
        for action_class in classes:
            indices = [
                j
                for j, reference in enumerate(records)
                if reference["action_class"] == action_class and eligible(reference)
            ]
            lower_scores.append(k_smallest_mean(lower[i, indices], neighbors_per_class))
            upper_scores.append(k_smallest_mean(upper[i, indices], neighbors_per_class))

        predicted_index = int(np.argmin(upper_scores))
        lower_predicted_index = int(np.argmin(lower_scores))
        competing_lower = min(
            lower_scores[c] for c in range(len(classes)) if c != predicted_index
        )
        margin = float(competing_lower - upper_scores[predicted_index])
        is_certified = margin > tolerance

        upper_predictions.append(classes[predicted_index])
        lower_score_predictions.append(classes[lower_predicted_index])
        certified_predictions.append(classes[predicted_index] if is_certified else None)
        if is_certified:
            certificate_margins.append(margin)

    labels = np.asarray([record["action_class"] for record in records])
    upper_predictions_array = np.asarray(upper_predictions)
    lower_predictions_array = np.asarray(lower_score_predictions)
    certified_mask = np.asarray([value is not None for value in certified_predictions])
    certified_correct_mask = np.asarray(
        [value == label for value, label in zip(certified_predictions, labels)]
    )

    return {
        "neighbors_per_class": neighbors_per_class,
        "query_count": len(records),
        "upper_score_classifier_accuracy": float(np.mean(upper_predictions_array == labels)),
        "lower_score_classifier_accuracy": float(np.mean(lower_predictions_array == labels)),
        "interval_certified_prediction_count": int(np.sum(certified_mask)),
        "interval_certified_correct_count": int(np.sum(certified_correct_mask)),
        "interval_certified_correct_fraction_of_all_queries": float(
            np.mean(certified_correct_mask)
        ),
        "uncertified_query_count": int(np.sum(~certified_mask)),
        "certified_incorrect_count": int(np.sum(certified_mask & ~certified_correct_mask)),
        "certificate_margin": (
            summary(np.asarray(certificate_margins)) if certificate_margins else None
        ),
    }


def build_certification(output_dir: Path, tolerance: float = 1e-10) -> dict[str, object]:
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    lower, upper, records = load_inputs(output_dir)
    if np.any(lower > upper + tolerance):
        raise ValueError("Saved lower bounds exceed the averaged-cost upper bounds")
    protocols: dict[str, object] = {}
    for mode in ("base_excluded", "held_out_family"):
        protocols[mode] = {
            "genuine_1_nearest_neighbour": interval_classification_certificate(
                lower, upper, records, mode, neighbors_per_class=1, tolerance=tolerance
            ),
            "saved_3_nearest_per_class_mean": interval_classification_certificate(
                lower, upper, records, mode, neighbors_per_class=3, tolerance=tolerance
            ),
        }

    matrix_path = output_dir / "lower-bound-distance-matrices.npz"
    manifest_path = output_dir / "objects.csv"
    return {
        "certificate": {
            "lower_L": "exact TLB_2^{C2^2} (saved key: tlb_g2)",
            "unknown": "globally minimized d_{GW,2}^{C2}",
            "upper_U": "raw all-couplings averaged-cost value from multistart nonconvex optimization (saved key: c2_gw)",
            "formulation": "averaged_cost",
            "optimization_domain": "all_couplings",
            "final_averaging": False,
            "pairwise_statement": "L_ij <= d_{GW,2}^{C2}(X_i,X_j) <= U_ij",
            "decision_rule": (
                "A predicted class c is certified when its upper class score is "
                "strictly below every competing lower class score."
            ),
        },
        "inputs": {
            "number_of_spaces": len(records),
            "matrix_file": matrix_path.name,
            "matrix_file_sha256": file_sha256(matrix_path),
            "manifest_file": manifest_path.name,
            "manifest_file_sha256": file_sha256(manifest_path),
        },
        "pairwise_brackets": pairwise_bracket_diagnostics(
            lower, upper, records, tolerance
        ),
        "classification_certificates": protocols,
    }


def write_report(results: dict[str, object], output_dir: Path) -> None:
    pairwise = results["pairwise_brackets"]
    all_pairs = pairwise["all_pairs"]
    same = pairwise["same_action_pairs"]
    different = pairwise["different_action_pairs"]
    classification = results["classification_certificates"]

    rows = []
    for mode, mode_results in classification.items():
        for protocol, values in mode_results.items():
            margin = values["certificate_margin"]
            rows.append(
                "| "
                + " | ".join(
                    [
                        mode.replace("_", "-"),
                        ("genuine 1-NN" if protocol.startswith("genuine") else "saved 3-nearest/class mean"),
                        f"{values['upper_score_classifier_accuracy']:.3f}",
                        f"{values['lower_score_classifier_accuracy']:.3f}",
                        f"{values['interval_certified_correct_count']}/{values['query_count']}",
                        f"{margin['minimum']:.6f}" if margin else "--",
                    ]
                )
                + " |"
            )

    report = rf"""# Exact certificate for the saved synthetic C2 run

For every unordered pair, let

\[
L_{{ij}}=\operatorname{{TLB}}_2^{{C_2^2}}(\mathbb X_i,\mathbb X_j),
\qquad
U_{{ij}}=\widehat d_{{\mathrm{{GW}},2}}^{{C_2}}(\mathbb X_i,\mathbb X_j).
\]

`L` is solved globally as a finite linear assignment. `U` is the Haar-averaged
cost evaluated at the raw ordinary uniform coupling returned by the multistart
nonconvex solver over all couplings. The averaged-cost characterization of
equivariant GW makes this a feasible upper bound without averaging the returned
coupling. Hence

\[
L_{{ij}}\le d_{{\mathrm{{GW}},2}}^{{C_2}}(\mathbb X_i,\mathbb X_j)\le U_{{ij}}.
\]

## Pairwise brackets

| subset | pairs | exact value certified (`L=U`) | median `L/U` | median relative width |
|---|---:|---:|---:|---:|
| all | {all_pairs['pair_count']} | {all_pairs['globally_optimal_value_certified_count']} | {all_pairs['ratio_L_over_U']['median']:.6f} | {all_pairs['relative_interval_width_(U-L)/U']['median']:.6f} |
| same action | {same['pair_count']} | {same['globally_optimal_value_certified_count']} | {same['ratio_L_over_U']['median']:.6f} | {same['relative_interval_width_(U-L)/U']['median']:.6f} |
| different action | {different['pair_count']} | {different['globally_optimal_value_certified_count']} | {different['ratio_L_over_U']['median']:.6f} | {different['relative_interval_width_(U-L)/U']['median']:.6f} |

- Lower-bound violations above tolerance: {pairwise['lower_bound_violation_count']}.
- Maximum numerical `L-U`: {pairwise['maximum_L_minus_U']:.3e}.
- A reported local value is globally certified pairwise whenever `L=U`
  (within the stated numerical tolerance).

## Classification certificates

For class `c`, sort all eligible pairwise distances to references in that
class.  The mean of the `k` smallest lower bounds is a lower bound on the exact
`k`-neighbour class score, and the mean of the `k` smallest feasible upper
bounds is an upper bound.  Therefore

\[
U_{{i,c}}<\min_{{c'\ne c}}L_{{i,c'}}
\quad\Longrightarrow\quad
c\text{{ is the exact-distance prediction}}.
\]

| evaluation | protocol | upper-score accuracy | lower-score accuracy | certified correct | minimum certificate margin |
|---|---|---:|---:|---:|---:|
{chr(10).join(rows)}

The `k=1` rows are genuine 1-NN. The `k=3` rows reproduce the saved protocol:
average the three closest eligible references within each action class, then
choose the smallest class mean. Only the decisions counted as certified are
guaranteed for the unknown globally optimal `C2-GW` distances. Other decisions
remain observations from the saved local upper bounds. Pairwise global
optimality is claimed only for intervals whose endpoints agree within the
stated tolerance.
"""
    (output_dir / "CERTIFICATION_REPORT.md").write_text(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()

    source = args.input_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if output.is_relative_to(ROOT / "data") or output.is_relative_to(source):
        parser.error("Write certificates outside the numerical input directory.")
    results = build_certification(source, tolerance=args.tolerance)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "certification-results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n")
    write_report(results, output)
    pairwise = results["pairwise_brackets"]
    print(f"wrote {json_path}")
    print(f"pairwise lower-bound violations: {pairwise['lower_bound_violation_count']}")
    for mode, protocols in results["classification_certificates"].items():
        for name, values in protocols.items():
            print(
                f"{mode}, {name}: "
                f"{values['interval_certified_correct_count']}/{values['query_count']} "
                "correct decisions certified"
            )


if __name__ == "__main__":
    main()
