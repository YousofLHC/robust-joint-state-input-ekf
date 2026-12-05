"""Generate descriptive visualizations from the archived RJSI-EKF trial data."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "repro_code" / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 10,
    "axes.labelsize": 8.5,
    "figure.dpi": 180,
})

TRIALS = pd.read_csv(DATA / "all_trials_with_b3.csv")
COLORS = {"Huber-EKF": "#0072B2", "AEKF-AUG": "#D55E00"}


def _families():
    first = TRIALS.drop_duplicates("scenario").set_index("scenario")
    labels = {}
    for scenario, row in first.iterrows():
        family = str(row.get("family", "")).strip()
        if family and family.lower() != "nan":
            labels[scenario] = f"Set 3 · {family}"
        else:
            battery = str(row.get("battery", "")).strip()
            labels[scenario] = {
                "main": "Set 1",
                "new": "Set 2",
                "b3": "Set 3",
            }.get(battery, "Other")
    return labels


def plot_input_rmse_heatmap():
    methods = ["RJSI-EKF", "AEKF-AUG", "TS-UMV", "M-UIEKF"]
    table = (TRIALS[TRIALS["method"].isin(methods)]
             .pivot_table(index="scenario", columns="method",
                          values="in_rmse", aggfunc="mean")
             .reindex(columns=methods))
    family = _families()
    table = table.sort_index(key=lambda idx: idx.map(
        lambda s: (family.get(s, ""), s)))
    values = table.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.1, 10.2))
    image = ax.imshow(values, aspect="auto", interpolation="nearest",
                      cmap="magma_r")
    ax.set_xticks(np.arange(len(methods)), methods, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(table)), table.index, fontsize=6.5)
    ax.set_title("Input-estimation RMSE across the 55 simulated scenarios")
    ax.set_xlabel("Input-estimating filter")
    ax.set_ylabel("Scenario")
    cbar = fig.colorbar(image, ax=ax, pad=0.02)
    cbar.set_label("Mean input RMSE (m/s²)")
    fig.tight_layout()
    fig.savefig(FIGURES / "input_rmse_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_family_improvement():
    maps = pd.read_csv(DATA / "superiority_map.csv")
    family = _families()
    maps["group"] = maps["scenario"].map(family)
    order = ["Set 1", "Set 2"] + [
        f"Set 3 · {letter}" for letter in "ABCDEFGX"
    ]
    order = [group for group in order if group in set(maps["group"])]
    baselines = ["Huber-EKF", "AEKF-AUG"]
    positions = np.arange(len(order), dtype=float)
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    for offset, baseline in zip((-width / 2, width / 2), baselines):
        samples = [
            maps.loc[(maps["baseline"] == baseline) & (maps["group"] == group),
                     "imp_pct"].dropna().to_numpy()
            for group in order
        ]
        box = ax.boxplot(
            samples, positions=positions + offset, widths=width * 0.82,
            patch_artist=True, showfliers=False, manage_ticks=False,
            medianprops={"color": "black", "linewidth": 1.0},
            whiskerprops={"linewidth": 0.8},
            capprops={"linewidth": 0.8},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(COLORS[baseline])
            patch.set_alpha(0.65)
    ax.axhline(0, color="0.35", linestyle="--", linewidth=0.8)
    ax.set_xticks(positions, [group.replace("Set 3 · ", "") for group in order])
    ax.set_xlabel("Scenario set / family")
    ax.set_ylabel("Position-RMSE improvement (%)")
    ax.set_title("Scenario-wise position-RMSE improvement by scenario family")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[name], alpha=0.65,
                          label=f"vs {name}")
            for name in baselines
        ],
        loc="best", frameon=False,
    )
    ax.grid(axis="y", alpha=0.22, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "family_improvement_distributions.pdf",
                bbox_inches="tight")
    plt.close(fig)


def plot_method_rank():
    means = (TRIALS.groupby(["scenario", "method"], as_index=False)["pos_rmse"]
             .mean())
    means["rank"] = means.groupby("scenario")["pos_rmse"].rank(
        method="average", ascending=True)
    order = (means.groupby("method")["rank"].mean()
             .sort_values().index.tolist())
    rank_arrays = [
        means.loc[means["method"] == method, "rank"].to_numpy()
        for method in order
    ]
    colors = ["#009E73" if method == "RJSI-EKF" else "#8A8A8A"
              for method in order]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    box = ax.boxplot(rank_arrays, patch_artist=True, showfliers=False,
                     medianprops={"color": "black", "linewidth": 1.1})
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    ax.set_xticks(np.arange(1, len(order) + 1), order, rotation=25, ha="right")
    ax.set_ylabel("Within-scenario rank (1 = lowest mean RMSE)")
    ax.set_title("Distribution of position-RMSE ranks across scenarios")
    ax.invert_yaxis()
    ax.grid(axis="y", alpha=0.22, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "position_rmse_rank_distribution.pdf",
                bbox_inches="tight")
    plt.close(fig)


def plot_beta_delay_tradeoff():
    summary = pd.read_csv(RESULTS / "beta_delay_summary.csv")
    scenarios = ["Step", "Abrupt"]
    colors = {"Step": "#0072B2", "Abrupt": "#D55E00"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
    for ax, scenario in zip(axes, scenarios):
        group = summary[summary["scenario"] == scenario].sort_values("beta")
        x = group["beta"].to_numpy()
        line = ax.errorbar(
            x, group["median_input_rmse"],
            yerr=np.vstack([
                group["median_input_rmse"] - group["rmse_q25"],
                group["rmse_q75"] - group["median_input_rmse"],
            ]),
            color=colors[scenario], marker="o", capsize=2.5, linewidth=1.3,
            label="Input RMSE (IQR)",
        )
        ax.set_xlabel("Input damping, β")
        ax.set_ylabel("Median input RMSE (m/s²)")
        ax.set_title(scenario)
        ax.grid(alpha=0.22, linewidth=0.5)
        ax2 = ax.twinx()
        ax2.errorbar(
            x, group["median_delay_s"],
            yerr=np.vstack([
                group["median_delay_s"] - group["delay_q25_s"],
                group["delay_q75_s"] - group["median_delay_s"],
            ]),
            color="#009E73", marker="s", linestyle="--", capsize=2.5,
            linewidth=1.2, label="Detection delay (IQR)",
        )
        ax2.set_ylabel("Median detection delay (s)", color="#007A58")
        ax2.tick_params(axis="y", labelcolor="#007A58")
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2,
                  loc="upper right", frameon=False, fontsize=7)
    fig.suptitle("Damping trade-off on two selected input profiles",
                 y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "beta_delay_tradeoff.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_input_rmse_heatmap()
    plot_family_improvement()
    plot_method_rank()
    plot_beta_delay_tradeoff()
    print("Wrote 4 descriptive figures to", FIGURES)
