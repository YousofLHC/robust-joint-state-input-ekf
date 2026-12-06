"""Replay and instrument the saved UrbanNav RJSI-EKF outage result."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_urbannav_real_validation as urban


ARRAY_FIELDS = {
    "state_covariance_prior",
    "state_covariance_post",
    "state_input_cross_prior",
    "state_input_cross_post",
    "state_prior",
    "state_post",
    "state_reference",
    "state_prediction_error",
    "innovation",
    "innovation_covariance",
    "measurement_matrix",
    "state_gain",
    "input_gain",
    "effective_input_gain",
    "robust_weights",
}


def _jsonable(row: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, value in row.items():
        if key in ARRAY_FIELDS:
            result[key] = json.dumps(np.asarray(value).tolist(), separators=(",", ":"))
        elif isinstance(value, (np.bool_, bool)):
            result[key] = bool(value)
        elif isinstance(value, (np.integer, int)):
            result[key] = int(value)
        elif isinstance(value, (np.floating, float)):
            result[key] = float(value)
        else:
            result[key] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--saved-results-dir", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "urbannav_outage_audit",
    )
    args = parser.parse_args()

    urban.DATA = args.dataset_dir
    loaded = urban.load_aligned_data()
    rows = loaded["rows"]
    prior_results = args.saved_results_dir
    saved = pd.read_csv(prior_results / "estimates.csv")
    search = pd.read_csv(prior_results / "hyperparameter_search.csv")
    selected = search.iloc[0]

    no_fix = [i for i, row in enumerate(rows) if row["gnss"] is None]
    if not no_fix:
        raise ValueError("The aligned data contain no GNSS outage to instrument")
    start, stop = min(no_fix), max(no_fix)
    diagnostic_indices = set(range(max(1, start - 1), min(len(rows), stop + 2)))
    result = urban.filter_track(
        rows,
        loaded["sigmas"],
        estimate_input=True,
        robust=True,
        beta=float(selected["beta"]),
        gamma=float(selected["gamma"]),
        input_noise_per_second=float(selected["input_noise_per_second"]),
        diagnostic_indices=diagnostic_indices,
    )

    column_map = {
        "east": "rjsi_ekf_selected_east_m",
        "north": "rjsi_ekf_selected_north_m",
        "speed": "rjsi_ekf_selected_speed_mps",
        "input": "rjsi_ekf_selected_input_accel_mps2",
    }
    errors = {
        name: float(
            np.nanmax(
                np.abs(result["state"][:, index] - saved[column].to_numpy())
            )
        )
        for index, (name, column) in enumerate(
            (("east", column_map["east"]), ("north", column_map["north"]),
             ("heading", None), ("speed", column_map["speed"]))
        )
        if column is not None
    }
    errors["input"] = float(
        np.nanmax(np.abs(result["input"] - saved[column_map["input"]].to_numpy()))
    )
    max_replay_error = max(errors.values())
    if max_replay_error > 1e-8:
        raise RuntimeError(
            f"Instrumented replay differs from saved estimates: {errors}"
        )

    diagnostics = result["diagnostics"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_path = args.output_dir / "outage_diagnostics.csv"
    with diagnostic_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(_jsonable(row) for row in diagnostics)

    outage = [row for row in diagnostics if not row["gnss_available"]]
    before = next(row for row in diagnostics if row["index"] == start - 1)
    after = next(row for row in diagnostics if row["index"] == stop + 1)
    estimated_input = np.asarray([row["input_mean_post"] for row in outage])
    estimated_speed = np.asarray([row["state_post"][3] for row in outage])
    position_error = np.asarray([row["position_error_m"] for row in outage])
    gt_speed = np.asarray([row["state_reference"][3] for row in outage])
    input_gain_norm = np.asarray(
        [np.linalg.norm(row["input_gain"]) for row in outage]
    )
    effective_gain_norm = np.asarray(
        [np.linalg.norm(row["effective_input_gain"]) for row in outage]
    )
    summary = {
        "outage_start_index": start,
        "outage_end_index": stop,
        "outage_start_time_s": int(rows[start]["time"]),
        "outage_end_time_s": int(rows[stop]["time"]),
        "outage_epochs": len(outage),
        "selected_parameters": {
            "beta": float(selected["beta"]),
            "gamma": float(selected["gamma"]),
            "input_noise_per_second": float(selected["input_noise_per_second"]),
        },
        "maximum_replay_absolute_error": max_replay_error,
        "replay_absolute_errors": errors,
        "input_estimate_at_last_gnss": float(before["input_mean_post"]),
        "input_estimate_outage_range": [
            float(np.min(estimated_input)),
            float(np.max(estimated_input)),
        ],
        "input_estimate_outage_change": float(
            estimated_input[-1] - estimated_input[0]
        ),
        "input_gain_norm_max_during_outage": float(np.max(input_gain_norm)),
        "effective_input_gain_norm_max_during_outage": float(
            np.max(effective_gain_norm)
        ),
        "estimated_speed_start_end_mps": [
            float(estimated_speed[0]),
            float(estimated_speed[-1]),
        ],
        "estimated_speed_outage_min_max_mps": [
            float(np.min(estimated_speed)),
            float(np.max(estimated_speed)),
        ],
        "ground_truth_speed_start_end_mps": [
            float(gt_speed[0]),
            float(gt_speed[-1]),
        ],
        "ground_truth_speed_outage_min_max_mps": [
            float(np.min(gt_speed)),
            float(np.max(gt_speed)),
        ],
        "position_error_start_end_m": [
            float(position_error[0]),
            float(position_error[-1]),
        ],
        "position_error_max_m": float(np.max(position_error)),
        "last_gnss_epoch_input_gain_norm": float(
            np.linalg.norm(before["input_gain"])
        ),
        "first_reacquired_gnss_input_gain_norm": float(
            np.linalg.norm(after["input_gain"])
        ),
        "ground_truth_speed_derivative_is_only_an_offline_reference": True,
        "true_unknown_input_is_not_measured_in_this_dataset": True,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    times = np.asarray([row["time"] for row in diagnostics], dtype=float)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for axis in axes:
        axis.axvspan(
            rows[start]["time"], rows[stop]["time"], color="#d95f02", alpha=0.12
        )
        axis.grid(alpha=0.25)
    axes[0].plot(
        times,
        [row["state_post"][3] for row in diagnostics],
        label="RJSI-EKF speed estimate",
    )
    axes[0].plot(
        times,
        [row["state_reference"][3] for row in diagnostics],
        label="SPAN-CPT reference speed",
    )
    axes[0].set_ylabel("Speed (m/s)")
    axes[0].legend()
    axes[1].plot(
        times,
        [row["input_mean_post"] for row in diagnostics],
        label="Estimated unknown acceleration",
    )
    axes[1].plot(
        times,
        [row["input_reference_from_gt_speed"] for row in diagnostics],
        label="Offline derivative of reference speed",
        alpha=0.7,
    )
    axes[1].set_ylabel("Acceleration (m/s²)")
    axes[1].legend()
    axes[2].plot(
        times, [row["position_error_m"] for row in diagnostics], color="#7570b3"
    )
    axes[2].set_ylabel("Position error (m)")
    axes[2].set_xlabel("UTC epoch (s)")
    fig.suptitle("UrbanNav outage replay; shaded region has no GNSS fixes")
    fig.tight_layout()
    fig.savefig(args.output_dir / "outage_diagnostics.png", dpi=220)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
