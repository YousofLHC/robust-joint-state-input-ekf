"""Independent-seed test of covariance-whitened radial innovation shaping."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from core import (
    DT,
    HuberEKF,
    RJSIEKF,
    input_rmse,
    position_rmse,
    simulate_plant,
)
from scenarios3 import build_battery3


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "radial_robust_study"
TUNING_SEED = 202612050
TEST_SEED = 202612150
TUNING_TRIALS = 12
TEST_TRIALS = 30
Q_D = 0.005
BETA = 0.3
GAMMA_GRID = (1.5, 2.5, 4.0)
SCENARIO_NAMES = (
    "Step",
    "NoSpeed-MS",
    "NoSpeed-Glitch5",
    "Mismatch-Combo",
    "Outage-L4",
)


def _scenario_registry() -> dict[str, dict]:
    from core import build_scenarios

    scenarios = {
        name: {
            "d": dynamics,
            "channel": channel,
            "family": "anchor",
            "sev": None,
            "desc": description,
            "plateau": None,
            "n_trials": 30,
            "out_windows": None,
            "lag": False,
        }
        for name, (dynamics, channel, description) in build_scenarios().items()
    }
    scenarios.update(build_battery3())
    return scenarios


def _run_filter(name: str, data: dict, gamma: float = 2.5) -> dict:
    channel = data["pos_only"]
    if name == "RJSI-EKF componentwise":
        filt = RJSIEKF(
            pos_only=channel,
            Qd=Q_D,
            beta=BETA,
            gamma=2.5,
            robust_mode="componentwise",
        )
    elif name == "RJSI-EKF radial":
        filt = RJSIEKF(
            pos_only=channel,
            Qd=Q_D,
            beta=BETA,
            gamma=gamma,
            robust_mode="radial",
        )
    elif name == "Huber-EKF":
        filt = HuberEKF(pos_only=channel, gamma=2.5)
    else:
        raise ValueError(f"Unknown filter: {name}")
    return filt.run(data)


def _trial(
    scenario: dict,
    scenario_index: int,
    trial: int,
    seed_base: int,
    filters: tuple[str, ...],
    gamma: float,
) -> list[dict]:
    seed = seed_base + 1000 * scenario_index + trial
    data = simulate_plant(scenario["d"], seed, scenario["channel"])
    result_rows = []
    for name in filters:
        result = _run_filter(name, data, gamma)
        row = {
            "scenario": scenario["name"],
            "trial": trial,
            "seed": seed,
            "filter": name,
            "gamma": gamma if name == "RJSI-EKF radial" else "",
            "position_rmse": position_rmse(data["x_hist"], result["xhat"]),
            "velocity_rmse": float(
                np.sqrt(np.mean((data["x_hist"][1:, 3] - result["xhat"][1:, 3]) ** 2))
            ),
            "input_rmse": (
                input_rmse(data["d_phys"], result["dhat"])
                if result["dhat"] is not None
                else ""
            ),
            "psd_failures": result["npsd_fail"],
        }
        windows = scenario.get("out_windows")
        if windows:
            mask = np.zeros(len(data["d_phys"]), dtype=bool)
            for start, stop in windows:
                indices = np.arange(len(mask))
                state_times = (indices + 1) * DT
                mask |= (state_times >= start) & (state_times < stop)
            position_error = data["x_hist"][1:, :2] - result["xhat"][1:, :2]
            row["outage_window_rmse"] = float(
                np.sqrt(np.mean(np.sum(position_error[mask] ** 2, axis=1)))
            )
        else:
            row["outage_window_rmse"] = ""
        result_rows.append(row)
    return result_rows


def _mean_by_scenario(rows: list[dict], filter_name: str) -> dict[str, float]:
    result = {}
    for scenario_name in SCENARIO_NAMES:
        values = [
            row["position_rmse"]
            for row in rows
            if row["scenario"] == scenario_name and row["filter"] == filter_name
        ]
        result[scenario_name] = float(np.mean(values))
    return result


def main() -> None:
    registry = _scenario_registry()
    scenarios = [
        {"name": name, **registry[name]}
        for name in SCENARIO_NAMES
    ]

    tuning_rows: list[dict] = []
    for gamma in GAMMA_GRID:
        candidate_rows = []
        for scenario_index, scenario in enumerate(scenarios):
            for trial in range(TUNING_TRIALS):
                candidate_rows.extend(
                    _trial(
                        scenario,
                        scenario_index,
                        trial,
                        TUNING_SEED,
                        ("RJSI-EKF radial",),
                        gamma,
                    )
                )
        per_scenario = _mean_by_scenario(candidate_rows, "RJSI-EKF radial")
        tuning_rows.append(
            {
                "gamma": gamma,
                "macro_mean_scenario_rmse": float(np.mean(list(per_scenario.values()))),
                **{f"{name}_rmse": score for name, score in per_scenario.items()},
            }
        )
    selected = min(tuning_rows, key=lambda row: row["macro_mean_scenario_rmse"])
    selected_gamma = float(selected["gamma"])

    test_rows: list[dict] = []
    for scenario_index, scenario in enumerate(scenarios):
        for trial in range(TEST_TRIALS):
            test_rows.extend(
                _trial(
                    scenario,
                    scenario_index,
                    trial,
                    TEST_SEED,
                    (
                        "RJSI-EKF componentwise",
                        "RJSI-EKF radial",
                        "Huber-EKF",
                    ),
                    selected_gamma,
                )
            )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "tuning.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(tuning_rows[0]))
        writer.writeheader()
        writer.writerows(tuning_rows)
    with (OUT / "test_trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(test_rows[0]))
        writer.writeheader()
        writer.writerows(test_rows)

    summary_rows = []
    for scenario_name in SCENARIO_NAMES:
        methods = {
            name: [
                row
                for row in test_rows
                if row["scenario"] == scenario_name and row["filter"] == name
            ]
            for name in ("RJSI-EKF componentwise", "RJSI-EKF radial", "Huber-EKF")
        }
        for name, method_rows in methods.items():
            summary_rows.append(
                {
                    "scenario": scenario_name,
                    "filter": name,
                    "gamma": selected_gamma if name == "RJSI-EKF radial" else "",
                    "trials": len(method_rows),
                    "position_rmse_mean": float(
                        np.mean([row["position_rmse"] for row in method_rows])
                    ),
                    "position_rmse_sd": float(
                        np.std([row["position_rmse"] for row in method_rows], ddof=1)
                    ),
                    "velocity_rmse_mean": float(
                        np.mean([row["velocity_rmse"] for row in method_rows])
                    ),
                    "input_rmse_mean": (
                        float(np.mean([row["input_rmse"] for row in method_rows]))
                        if name != "Huber-EKF"
                        else ""
                    ),
                    "outage_window_rmse_mean": (
                        float(
                            np.mean(
                                [
                                    row["outage_window_rmse"]
                                    for row in method_rows
                                ]
                            )
                        )
                        if scenario_name == "Outage-L4"
                        else ""
                    ),
                    "psd_failures": sum(
                        row["psd_failures"] for row in method_rows
                    ),
                }
            )
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    report = [
        "Radial robust innovation study",
        "==============================",
        "Tuning and test use disjoint, deterministic seed ranges.",
        f"Tuning trials per scenario/gamma: {TUNING_TRIALS}.",
        f"Held-out trials per scenario/method: {TEST_TRIALS}.",
        f"Selected radial pseudo-Huber threshold: gamma={selected_gamma}.",
        f"Selection criterion: macro-average scenario mean position RMSE over tuning seeds.",
        "No held-out trial is used for model or parameter selection.",
        "The study is exploratory and does not revise the manuscript's confirmatory analysis.",
        "",
        "Held-out mean position RMSE:",
    ]
    for row in summary_rows:
        report.append(
            f"{row['scenario']} | {row['filter']} | "
            f"{row['position_rmse_mean']:.6f} m "
            f"(SD {row['position_rmse_sd']:.6f}); "
            f"input RMSE={row['input_rmse_mean']}; "
            f"outage-window RMSE={row['outage_window_rmse_mean']}"
        )
    (OUT / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
