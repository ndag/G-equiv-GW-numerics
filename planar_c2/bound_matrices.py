"""Compute the five lower-bound matrices for the planar C2 experiment."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .lower_bounds import (
    c2_action,
    flb_g_p2,
    slb_g2_p2,
    slb_g_p2,
    tlb_g2_p2,
    tlb_g_p2,
)
from .curves import Config, make_dataset


METHOD_KEYS = ("flb_g", "slb_g", "tlb_g", "slb_g2", "tlb_g2")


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


def compute_lower_bound_matrices(output_dir: Path) -> tuple[dict[str, np.ndarray], list, list]:
    config = _load_config(output_dir)
    bases, records = make_dataset(config)
    n_objects = len(records)
    matrices = {
        key: np.zeros((n_objects, n_objects), dtype=float) for key in METHOD_KEYS
    }

    # The first three bounds depend only on the underlying metric in this
    # isometric-action experiment. Cache the base-space computations.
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
