#!/usr/bin/env python3
"""Validate Table 1 against the saved results and export CSV and LaTeX."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .results import (
    ACTION_KEYS,
    COMPARISON_KEYS,
    LOWER_KEYS,
    TOLERANCE,
    class_predictions,
    read_json,
    read_objects,
    require,
    validate_matrix,
    validate_objects,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "data" / "planar-c2"
METHODS = (
    ("ordinary_gw", "GW feasible upper bound", "GW feasible upper bound"),
    ("flb_g", "FLB_2^{C_2}", r"$\operatorname{FLB}_2^{C_2}$"),
    ("slb_g", "SLB_2^{C_2}", r"$\operatorname{SLB}_2^{C_2}$"),
    ("tlb_g", "TLB_2^{C_2}", r"$\operatorname{TLB}_2^{C_2}$"),
    ("slb_g2", "SLB_2^{C_2 x C_2}", r"$\operatorname{SLB}_2^{C_2\times C_2}$"),
    ("tlb_g2", "TLB_2^{C_2 x C_2}", r"$\operatorname{TLB}_2^{C_2\times C_2}$"),
    ("c2_gw", "C2-Equivariant GW feasible upper bound", r"$C_2$--Equivariant GW feasible upper bound"),
)
FIELDS = ("method", "same_curve_excluded_accuracy", "same_family_excluded_accuracy", "median_lower_over_upper")


def repository_path(path: Path) -> Path:
    path = path.expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def compute_table_rows(input_dir: Path) -> list[dict[str, str]]:
    saved = read_json(input_dir / "results.json")
    objects = read_objects(input_dir / "objects.csv")
    validate_objects(objects)
    require(saved["config"]["curves_per_type"] == 5
            and saved["config"]["points_per_curve"] == 24,
            "Table 1 requires five curves per family and 24 points per curve.")
    protocol = saved["protocol"]
    require(protocol["classification_neighbors_per_class"] == 3
            and tuple(protocol["class_tie_order"]) == ACTION_KEYS,
            "The saved classification rule differs from the manuscript.")
    require(saved["solver"]["formulation"] == "averaged_cost"
            and saved["solver"]["optimization_domain"] == "all_couplings"
            and saved["solver"]["final_averaging"] is False,
            "Expected the manuscript's averaged-cost numerical snapshot.")
    require(saved["computed_pair_count"] == saved["total_pair_count"] == 1770,
            "Table 1 requires all 1770 unordered comparisons.")
    require(set(saved["classification"]) == set(COMPARISON_KEYS)
            and set(saved["median_lower_over_upper"]) == set(LOWER_KEYS),
            "The recorded summaries must contain exactly seven methods and five median ratios.")
    with np.load(input_dir / "lower-bound-distance-matrices.npz", allow_pickle=False) as archive:
        require(set(archive.files) == set(COMPARISON_KEYS), "Unexpected comparison matrices.")
        matrices = {key: np.array(archive[key], dtype=float) for key in archive.files}
    with np.load(input_dir / "distance-matrices.npz", allow_pickle=False) as archive:
        require(set(archive.files) == {"ordinary_gw", "c2_gw"}, "Unexpected GW matrices.")
        for key in archive.files:
            require(bool(np.allclose(matrices[key], archive[key], rtol=0, atol=TOLERANCE)),
                    f"The two saved archives disagree on {key}.")
    for key, matrix in matrices.items():
        validate_matrix(key, matrix)

    pairs = np.triu_indices(len(objects), k=1)
    upper = matrices["c2_gw"][pairs]
    require(bool(np.all(upper > 1e-10)), "The all-pair median requires positive upper bounds.")
    truth = np.array([row["action_class"] for row in objects])
    rows = []
    for key, label, _ in METHODS:
        row = {"method": label}
        for held_out, prefix in ((False, "same_curve_excluded"), (True, "same_family_excluded")):
            predictions = class_predictions(matrices[key], objects, held_out)
            accuracy = float(np.mean(truth == np.array(predictions)))
            recorded = saved["classification"][key]
            require(bool(np.isclose(accuracy, recorded[prefix + "_accuracy"], rtol=0, atol=TOLERANCE)),
                    f"{key}: {prefix} accuracy differs from results.json.")
            require(predictions == recorded[prefix + "_predictions"],
                    f"{key}: {prefix} predictions differ from results.json.")
            row[prefix + "_accuracy"] = "100%" if accuracy == 1 else f"{100 * accuracy:.1f}%"
        ratio_text = "--"
        if key in LOWER_KEYS:
            lower = matrices[key][pairs]
            require(float(np.max(lower - upper)) <= TOLERANCE, f"{key} exceeds a saved upper bound.")
            ratio = float(np.median(lower / upper))
            require(bool(np.isclose(ratio, saved["median_lower_over_upper"][key], rtol=0, atol=TOLERANCE)),
                    f"{key}: median ratio differs from results.json.")
            ratio_text = f"{ratio:.3f}"
        row["median_lower_over_upper"] = ratio_text
        rows.append(row)
    return rows


def export_table(input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    for protected in (DEFAULT_INPUT_DIR, input_dir):
        protected = protected.resolve()
        if output_dir == protected or output_dir.is_relative_to(protected):
            raise ValueError("Table exports must be outside the numerical snapshot.")
    rows = compute_table_rows(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path, tex_path = output_dir / "table-1.csv", output_dir / "table-1.tex"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "% Table 1; requires amsmath and booktabs in the containing document.",
        r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
        r"Method & \shortstack{Same curve excluded\\accuracy} & \shortstack{Same family excluded\\accuracy} & \shortstack{Median\\$L/U$} \\",
        r"\midrule",
    ]
    for row, (_, _, tex_label) in zip(rows, METHODS, strict=True):
        values = [row[field].replace("%", r"\%") for field in FIELDS[1:]]
        lines.append(" & ".join([tex_label, *values]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, tex_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Directory containing saved results.json, objects.csv, and matrices.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "paper", help="Destination for table-1.csv and table-1.tex.")
    arguments = parser.parse_args()
    paths = export_table(repository_path(arguments.input_dir), repository_path(arguments.output_dir))
    print("Validated all Table 1 statistics against results.json (absolute tolerance 1e-12).")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
