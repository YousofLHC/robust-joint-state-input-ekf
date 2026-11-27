"""Summarize the ablation and sensitivity experiments reported in the paper."""
from pathlib import Path

import pandas as pd


RESULTS = Path(__file__).resolve().parent / "results"


def summarize_ablation():
    trials = pd.read_csv(RESULTS / "ablation_trials.csv")
    summary = trials.groupby(
        ["contam", "scenario", "use_input", "use_cross", "robust", "beta"]
    )[["pos_rmse", "in_rmse"]].mean().reset_index()
    summary.round(4).to_csv(RESULTS / "ablation_summary.csv", index=False)

    full = summary[
        (summary.use_input == 1) & (summary.use_cross == 1)
        & (summary.robust == 1) & (summary.beta == 0.3)
    ]
    components = [
        ("no input recon", (summary.use_input == 0) & (summary.use_cross == 1)
         & (summary.robust == 1) & (summary.beta == 0.3)),
        ("no cross-cov", (summary.use_input == 1) & (summary.use_cross == 0)
         & (summary.robust == 1) & (summary.beta == 0.3)),
        ("no robust shaping", (summary.use_input == 1) & (summary.use_cross == 1)
         & (summary.robust == 0) & (summary.beta == 0.3)),
        ("beta=1 (no damping)", (summary.use_input == 1) & (summary.use_cross == 1)
         & (summary.robust == 1) & (summary.beta == 1.0)),
    ]

    lines = []
    for name, mask in components:
        component = summary[mask]
        paired = component.merge(
            full, on=["contam", "scenario"], suffixes=("_off", "_full"),
            validate="one_to_one",
        )
        pos_delta = 100 * (
            paired.pos_rmse_off - paired.pos_rmse_full
        ) / paired.pos_rmse_full
        input_delta = 100 * (
            paired.in_rmse_off - paired.in_rmse_full
        ) / paired.in_rmse_full
        lines.extend([
            f"--- removing {name} (positive = proposed full model better) ---",
            f"  pos: median {pos_delta.median():+.2f}%  "
            f"range [{pos_delta.min():+.2f}, {pos_delta.max():+.2f}%]",
            f"  in : median {input_delta.median():+.2f}%  "
            f"range [{input_delta.min():+.2f}, {input_delta.max():+.2f}%]",
        ])

    (RESULTS / "ablation_effects.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def summarize_sensitivity():
    trials = pd.read_csv(RESULTS / "sens_trials.csv")
    summary = trials.groupby(
        ["param", "scenario", "value1"]
    )[["pos_rmse", "in_rmse"]].mean().reset_index()
    summary.round(4).to_csv(RESULTS / "sensitivity_summary.csv", index=False)


if __name__ == "__main__":
    summarize_ablation()
    summarize_sensitivity()
