"""Plot paired held-out differences from the adaptive-beta study."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "adaptive_beta_study"


def main() -> None:
    with (RESULTS / "paired_comparison.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if row["scenario"] != "ALL"] + [
        row for row in rows if row["scenario"] == "ALL"
    ]

    means = np.asarray(
        [
            float(row["mean_position_rmse_difference_adaptive_minus_fixed"])
            * 1000.0
            for row in rows
        ]
    )
    lower = np.asarray(
        [(float(row["ci95_low"]) * 1000.0) for row in rows]
    )
    upper = np.asarray(
        [(float(row["ci95_high"]) * 1000.0) for row in rows]
    )
    errors = np.vstack((means - lower, upper - means))
    labels = [
        "All scenario-trials" if row["scenario"] == "ALL" else row["scenario"]
        for row in rows
    ]
    y = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(8.4, 4.5), constrained_layout=True)
    colors = ["#7b3294" if label == "All scenario-trials" else "#008c95" for label in labels]
    for index, (mean, color) in enumerate(zip(means, colors)):
        ax.errorbar(
            mean,
            y[index],
            xerr=errors[:, index].reshape(2, 1),
            fmt="D" if labels[index] == "All scenario-trials" else "o",
            color=color,
            ecolor=color,
            markersize=6,
            capsize=3,
            linewidth=1.5,
            zorder=3,
        )
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired change in position RMSE (mm; adaptive − fixed)")
    ax.set_title("Held-out comparison of persistence-triggered input gain")
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(
        0.01,
        -0.02,
        "Negative values favor adaptive β. Bars are unadjusted paired 95% Student-t CIs; "
        "methods share held-out seeds.",
        ha="left",
        va="top",
        fontsize=8,
        color="#444444",
    )
    fig.savefig(RESULTS / "paired_position_rmse.png", dpi=240, bbox_inches="tight")
    fig.savefig(RESULTS / "paired_position_rmse.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
