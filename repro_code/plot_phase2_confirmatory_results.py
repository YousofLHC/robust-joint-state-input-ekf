"""Plot frozen Phase 2 results from the saved trial CSV and analysis JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
TRIALS_PATH = REPO_ROOT / "data" / "phase2_confirmatory_trials.csv"
ANALYSIS_PATH = REPO_ROOT / "data" / "phase2_confirmatory" / "analysis.json"
FIGURE_DIR = REPO_ROOT / "figures"
CELLS = (
    "full_gaussian",
    "full_outlier",
    "position_gaussian",
    "position_outlier",
)
LABELS = {
    "full_gaussian": "Position + speed\nGaussian",
    "full_outlier": "Position + speed\n5% outliers",
    "position_gaussian": "Position only\nGaussian",
    "position_outlier": "Position only\n5% outliers",
}
COLORS = {
    "full_gaussian": "#2878B5",
    "full_outlier": "#D9534F",
    "position_gaussian": "#5AAE61",
    "position_outlier": "#8E63B0",
}


def _read_trials() -> list[dict]:
    with TRIALS_PATH.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 4 * 2566 * 3:
        raise ValueError(f"Expected 30,792 trial rows; found {len(rows)}")
    if any(row["status"] != "completed" or row["usable"] != "1" for row in rows):
        raise ValueError("This figure requires complete, usable results for every trial")
    return rows


def _paired_log_ratios(rows: list[dict], cell: str, metric: str) -> np.ndarray:
    by_replicate: dict[int, dict[str, dict]] = {}
    for row in rows:
        if row["cell"] == cell:
            by_replicate.setdefault(int(row["replicate"]), {})[row["method"]] = row
    expected_methods = {"RJSI-EKF-robust", "RJSI-EKF-Gaussian"}
    if len(by_replicate) != 2566 or any(
        not expected_methods.issubset(methods.keys())
        for methods in by_replicate.values()
    ):
        raise ValueError(f"Incomplete paired rows for {cell}")
    return np.asarray([
        np.log(float(methods["RJSI-EKF-robust"][metric]))
        - np.log(float(methods["RJSI-EKF-Gaussian"][metric]))
        for methods in by_replicate.values()
    ])


def main() -> None:
    rows = _read_trials()
    analysis = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    if analysis["status"] != "complete" or len(analysis["primary"]) != 4:
        raise ValueError("Frozen analysis is incomplete or has an unexpected shape")

    fig, axes = plt.subplots(
        1, 3, figsize=(15.4, 5.2),
        gridspec_kw={"width_ratios": [1.05, 1.5, 1.25]},
        constrained_layout=True,
    )
    primary_ax, cdf_ax, secondary_ax = axes

    y = np.arange(len(CELLS))
    primary = {item["cell"]: item for item in analysis["primary"]}
    primary_ax.axvspan(1 / 1.05, 1.05, color="#E8EEF3", zorder=0)
    primary_ax.axvline(1.0, color="#222222", linestyle="--", linewidth=1)
    primary_ax.axvline(1 / 1.05, color="#777777", linestyle=":", linewidth=0.9)
    primary_ax.axvline(1.05, color="#777777", linestyle=":", linewidth=0.9)
    for index, cell in enumerate(CELLS):
        item = primary[cell]
        ratio = item["complete_pair_descriptive"]["geometric_rmse_ratio"]
        lower, upper = item["superiority_ci_ratio_bonferroni"]
        primary_ax.errorbar(
            ratio,
            index,
            xerr=[[ratio - lower], [upper - ratio]],
            fmt="o",
            color=COLORS[cell],
            capsize=3,
            markersize=6,
            linewidth=1.6,
        )
    primary_ax.set_xscale("log")
    primary_ax.set_xlim(0.58, 1.075)
    primary_ax.set_yticks(y, [LABELS[cell] for cell in CELLS])
    primary_ax.invert_yaxis()
    primary_ax.set_xlabel("Input RMSE ratio (robust / Gaussian)")
    primary_ax.set_title("A  Primary endpoint\n98.75% simultaneous CIs")
    primary_ax.grid(axis="x", alpha=0.2)

    for cell in CELLS:
        log_ratios = np.sort(_paired_log_ratios(rows, cell, "input_rmse"))
        ratios = np.exp(log_ratios)
        cdf = np.arange(1, len(ratios) + 1) / len(ratios)
        cdf_ax.step(
            ratios,
            cdf,
            where="post",
            color=COLORS[cell],
            linewidth=1.7,
            label=LABELS[cell].replace("\n", " "),
        )
    cdf_ax.axvline(1.0, color="#222222", linestyle="--", linewidth=1)
    cdf_ax.axvline(1 / 1.05, color="#777777", linestyle=":", linewidth=0.9)
    cdf_ax.axvline(1.05, color="#777777", linestyle=":", linewidth=0.9)
    cdf_ax.set_xscale("log")
    cdf_ax.set_xlim(0.12, 5.5)
    cdf_ax.set_ylim(0, 1)
    cdf_ax.set_xlabel("Per-profile input RMSE ratio (robust / Gaussian)")
    cdf_ax.set_ylabel("Empirical cumulative fraction")
    cdf_ax.set_title("B  Distribution across 2,566 profiles/cell")
    cdf_ax.grid(alpha=0.2)
    cdf_ax.legend(loc="lower right", fontsize=7, frameon=False)

    secondary = {
        (item["cell"], item["metric"]): item
        for item in analysis["secondary"]
    }
    secondary_ax.axvline(1.0, color="#222222", linestyle="--", linewidth=1)
    labels = []
    positions = []
    values = []
    lower_errors = []
    upper_errors = []
    colors = []
    for cell_index, cell in enumerate(CELLS):
        for metric_index, metric in enumerate(("position_rmse", "velocity_rmse")):
            index = cell_index * 2 + metric_index
            item = secondary[(cell, metric)]
            ratio = item["descriptive"]["geometric_rmse_ratio"]
            lower, upper = item["ci95_ratio"]
            labels.append(
                f"{LABELS[cell].replace(chr(10), ' ')} — "
                f"{'position' if metric == 'position_rmse' else 'speed'}"
            )
            positions.append(index)
            values.append(ratio)
            lower_errors.append(ratio - lower)
            upper_errors.append(upper - ratio)
            colors.append(COLORS[cell])
    for value, position, lower, upper, color in zip(
        values, positions, lower_errors, upper_errors, colors
    ):
        secondary_ax.errorbar(
            value,
            position,
            xerr=[[lower], [upper]],
            fmt="none",
            ecolor=color,
            capsize=2.5,
            linewidth=1.4,
        )
    secondary_ax.scatter(values, positions, c=colors, s=22, zorder=3)
    secondary_ax.set_xscale("log")
    secondary_ax.set_xlim(0.52, 1.07)
    secondary_ax.set_yticks(positions, labels, fontsize=7)
    secondary_ax.invert_yaxis()
    secondary_ax.set_xlabel("RMSE ratio (robust / Gaussian)")
    secondary_ax.set_title("C  Secondary state endpoints\nNominal 95% CIs")
    secondary_ax.grid(axis="x", alpha=0.2)

    fig.suptitle(
        "Frozen Phase 2 simulation: robust versus matched Gaussian RJSI-EKF",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.02,
        "Ratios below 1 favor robust mode. Dotted lines mark the ±5% practical margin. "
        "Cells are synthetic; no real-world acceleration truth is evaluated.",
        ha="center",
        fontsize=8,
    )
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURE_DIR / "phase2_confirmatory_effects.png"
    pdf_path = FIGURE_DIR / "phase2_confirmatory_effects.pdf"
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
