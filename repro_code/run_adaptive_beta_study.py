"""Independent-seed evaluation of persistence-triggered input-gain adaptation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from core import (
    DT,
    HuberEKF,
    RJSIEKF,
    input_rmse,
    position_rmse,
    run_filter_with_status,
    simulate_plant,
)
from scenarios3 import build_battery3


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "adaptive_beta_study"
TUNING_SEED = 202612250
TEST_SEED = 202612450
TUNING_TRIALS = 12
TEST_TRIALS = 30
BETA = 0.3
Q_D = 0.005
BETA_MAX = 0.7
CUSUM_REFERENCE = 0.5
THRESHOLD_GRID = (3.0, 4.0, 6.0, 8.0)
HOLD_STEPS_GRID = (1, 5, 10, 20)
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


def _run_filter(
    name: str, data: dict, threshold: float, hold_steps: int
) -> dict:
    pos_only = data["pos_only"]
    if name == "RJSI-EKF fixed":
        filt = RJSIEKF(pos_only=pos_only, Qd=Q_D, beta=BETA)
    elif name == "RJSI-EKF adaptive-beta":
        filt = RJSIEKF(
            pos_only=pos_only,
            Qd=Q_D,
            beta=BETA,
            adaptive_beta=True,
            beta_max=BETA_MAX,
            cusum_reference=CUSUM_REFERENCE,
            cusum_threshold=threshold,
            adaptive_hold_steps=hold_steps,
        )
    elif name == "Huber-EKF":
        filt = HuberEKF(pos_only=pos_only)
    else:
        raise ValueError(f"Unknown filter: {name}")
    return run_filter_with_status(filt, data)


def _trial(
    scenario: dict,
    scenario_index: int,
    trial: int,
    seed_base: int,
    filters: tuple[str, ...],
    threshold: float,
    hold_steps: int,
) -> list[dict]:
    seed = seed_base + 1000 * scenario_index + trial
    data = simulate_plant(scenario["d"], seed, scenario["channel"])
    rows = []
    for name in filters:
        result, diagnostics = _run_filter(name, data, threshold, hold_steps)
        usable = diagnostics["usable"]
        row = {
            "scenario": scenario["name"],
            "trial": trial,
            "seed": seed,
            "filter": name,
            "threshold": threshold if name == "RJSI-EKF adaptive-beta" else "",
            "hold_steps": hold_steps if name == "RJSI-EKF adaptive-beta" else "",
            "position_rmse": (
                position_rmse(data["x_hist"], result["xhat"])
                if usable else np.nan
            ),
            "velocity_rmse": float(
                np.sqrt(
                    np.mean(
                        (data["x_hist"][1:, 3] - result["xhat"][1:, 3]) ** 2
                    )
                )
            ) if usable else np.nan,
            "input_rmse": (
                input_rmse(data["d_phys"], result["dhat"])
                if usable and result["dhat"] is not None else np.nan
            ),
            "adaptive_fraction": (
                float(np.mean(result["beta"][1:] > BETA))
                if usable and name == "RJSI-EKF adaptive-beta" else np.nan
            ),
            "first_adaptation_s": (
                float(
                    (np.flatnonzero(result["beta"][1:] > BETA)[0] + 1) * DT
                )
                if name == "RJSI-EKF adaptive-beta"
                and usable
                and np.any(result["beta"][1:] > BETA)
                else np.nan
            ),
            "psd_failures": result["npsd_fail"],
        }
        row.update(diagnostics)
        windows = scenario.get("out_windows")
        if windows and usable:
            mask = np.zeros(len(data["d_phys"]), dtype=bool)
            state_times = (np.arange(len(mask)) + 1) * DT
            for start, stop in windows:
                mask |= (state_times >= start) & (state_times < stop)
            position_error = data["x_hist"][1:, :2] - result["xhat"][1:, :2]
            row["outage_window_rmse"] = float(
                np.sqrt(np.mean(np.sum(position_error[mask] ** 2, axis=1)))
            )
        else:
            row["outage_window_rmse"] = np.nan
        rows.append(row)
    return rows


def _scenario_means(rows: list[dict], filter_name: str) -> dict[str, float]:
    return {
        scenario_name: float(
            np.mean(
                [
                    row["position_rmse"]
                    for row in rows
                    if row["scenario"] == scenario_name
                    and row["filter"] == filter_name
                    and row["usable"]
                ]
            )
        )
        for scenario_name in SCENARIO_NAMES
    }


def main() -> None:
    registry = _scenario_registry()
    scenarios = [
        {"name": name, **registry[name]}
        for name in SCENARIO_NAMES
    ]

    tuning_rows = []
    tuning_trial_rows = []
    for threshold in THRESHOLD_GRID:
        for hold_steps in HOLD_STEPS_GRID:
            candidate_rows = []
            for scenario_index, scenario in enumerate(scenarios):
                for trial in range(TUNING_TRIALS):
                    candidate_rows.extend(
                        _trial(
                            scenario,
                            scenario_index,
                            trial,
                            TUNING_SEED,
                            ("RJSI-EKF adaptive-beta",),
                            threshold,
                            hold_steps,
                        )
                    )
            tuning_trial_rows.extend(candidate_rows)
            scenario_scores = _scenario_means(
                candidate_rows, "RJSI-EKF adaptive-beta"
            )
            candidate_complete = all(row["usable"] for row in candidate_rows)
            tuning_rows.append(
                {
                    "cusum_threshold": threshold,
                    "hold_steps": hold_steps,
                    "macro_mean_scenario_rmse": (
                        float(np.mean(list(scenario_scores.values())))
                        if candidate_complete else np.inf
                    ),
                    "trial_records": len(candidate_rows),
                    "failed_trials": sum(not row["usable"] for row in candidate_rows),
                    **{
                        f"{name}_rmse": score
                        for name, score in scenario_scores.items()
                    },
                }
            )
    selected = min(tuning_rows, key=lambda row: row["macro_mean_scenario_rmse"])
    if not np.isfinite(selected["macro_mean_scenario_rmse"]):
        OUT.mkdir(parents=True, exist_ok=True)
        for filename, rows in (
            ("tuning.csv", tuning_rows),
            ("tuning_trials.csv", tuning_trial_rows),
        ):
            with (OUT / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        raise RuntimeError("Every adaptive-beta tuning configuration had failed trials")
    selected_threshold = float(selected["cusum_threshold"])
    selected_hold_steps = int(selected["hold_steps"])

    test_rows = []
    for scenario_index, scenario in enumerate(scenarios):
        for trial in range(TEST_TRIALS):
            test_rows.extend(
                _trial(
                    scenario,
                    scenario_index,
                    trial,
                    TEST_SEED,
                    (
                        "RJSI-EKF fixed",
                        "RJSI-EKF adaptive-beta",
                        "Huber-EKF",
                    ),
                    selected_threshold,
                    selected_hold_steps,
                )
            )

    OUT.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("tuning.csv", tuning_rows),
        ("tuning_trials.csv", tuning_trial_rows),
        ("test_trials.csv", test_rows),
    ):
        with (OUT / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary_rows = []
    filter_names = (
        "RJSI-EKF fixed",
        "RJSI-EKF adaptive-beta",
        "Huber-EKF",
    )
    for scenario_name in SCENARIO_NAMES:
        for filter_name in filter_names:
            method_rows = [
                row
                for row in test_rows
                if row["scenario"] == scenario_name
                and row["filter"] == filter_name
            ]
            valid_rows = [row for row in method_rows if row["usable"]]
            summary_rows.append(
                {
                    "scenario": scenario_name,
                    "filter": filter_name,
                    "cusum_threshold": (
                        selected_threshold
                        if filter_name == "RJSI-EKF adaptive-beta"
                        else ""
                    ),
                    "adaptive_hold_steps": (
                        selected_hold_steps
                        if filter_name == "RJSI-EKF adaptive-beta"
                        else ""
                    ),
                    "trials": len(valid_rows),
                    "trial_records": len(method_rows),
                    "failed_trials": len(method_rows) - len(valid_rows),
                    "position_rmse_mean": float(
                        np.mean([row["position_rmse"] for row in valid_rows])
                    ) if valid_rows else np.nan,
                    "position_rmse_sd": float(
                        np.std(
                            [row["position_rmse"] for row in valid_rows], ddof=1
                        )
                    ) if len(valid_rows) > 1 else np.nan,
                    "velocity_rmse_mean": float(
                        np.mean([row["velocity_rmse"] for row in method_rows])
                    ),
                    "input_rmse_mean": (
                        float(np.mean([row["input_rmse"] for row in method_rows]))
                        if filter_name != "Huber-EKF"
                        else ""
                    ),
                    "adaptive_fraction_mean": (
                        float(
                            np.mean(
                                [row["adaptive_fraction"] for row in method_rows]
                            )
                        )
                        if filter_name == "RJSI-EKF adaptive-beta"
                        else ""
                    ),
                    "pre_first_step_adaptation_rate": (
                        float(
                            np.mean(
                                [
                                    row["first_adaptation_s"] != ""
                                    and row["first_adaptation_s"] < 10.0
                                    for row in method_rows
                                ]
                            )
                        )
                        if scenario_name == "Step"
                        and filter_name == "RJSI-EKF adaptive-beta"
                        else ""
                    ),
                    "first_adaptation_s_median": (
                        float(
                            np.median(
                                [
                                    row["first_adaptation_s"]
                                    for row in method_rows
                                    if row["first_adaptation_s"] != ""
                                ]
                            )
                        )
                        if filter_name == "RJSI-EKF adaptive-beta"
                        and any(
                            row["first_adaptation_s"] != ""
                            for row in method_rows
                        )
                        else ""
                    ),
                    "outage_window_rmse_mean": (
                        float(
                            np.mean(
                                [row["outage_window_rmse"] for row in method_rows]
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

    paired_rows = []
    for scenario_name in (*SCENARIO_NAMES, "ALL"):
        paired_differences = []
        scenario_names = SCENARIO_NAMES if scenario_name == "ALL" else (scenario_name,)
        for current_scenario in scenario_names:
            method_rows = [
                row for row in test_rows if row["scenario"] == current_scenario
            ]
            fixed = {
                row["trial"]: row
                for row in method_rows
                if row["filter"] == "RJSI-EKF fixed"
            }
            adaptive = {
                row["trial"]: row
                for row in method_rows
                if row["filter"] == "RJSI-EKF adaptive-beta"
            }
            paired_differences.extend(
                adaptive[trial]["position_rmse"] - fixed[trial]["position_rmse"]
                for trial in sorted(fixed)
            )
        differences = np.asarray(paired_differences, dtype=float)
        standard_error = float(
            np.std(differences, ddof=1) / np.sqrt(len(differences))
        )
        critical_value = float(student_t.ppf(0.975, len(differences) - 1))
        paired_rows.append(
            {
                "scenario": scenario_name,
                "trials": len(differences),
                "mean_position_rmse_difference_adaptive_minus_fixed": float(
                    np.mean(differences)
                ),
                "ci95_low": float(
                    np.mean(differences) - critical_value * standard_error
                ),
                "ci95_high": float(
                    np.mean(differences) + critical_value * standard_error
                ),
            }
        )
    with (OUT / "paired_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)

    report_lines = [
        "Persistence-triggered input-gain adaptation study",
        "==================================================",
        "Parameter tuning and evaluation use disjoint deterministic seed ranges.",
        f"Tuning seed base: {TUNING_SEED}; held-out seed base: {TEST_SEED}.",
        f"Tuning trials per scenario/threshold: {TUNING_TRIALS}.",
        f"Held-out trials per scenario/method: {TEST_TRIALS}.",
        f"Selected CUSUM threshold: {selected_threshold}.",
        f"Selected high-gain duration: {selected_hold_steps} update(s).",
        f"Baseline beta={BETA}; temporarily increased beta={BETA_MAX}.",
        f"CUSUM reference={CUSUM_REFERENCE} standardized input-increment units.",
        "Selection criterion: macro-average scenario mean position RMSE on tuning seeds.",
        "This exploratory study does not revise the manuscript's confirmatory analysis.",
        "",
        "Held-out summary:",
    ]
    for row in summary_rows:
        report_lines.append(
            f"{row['scenario']} | {row['filter']} | "
            f"position RMSE={row['position_rmse_mean']:.6f} "
            f"(SD {row['position_rmse_sd']:.6f}) | "
            f"input RMSE={row['input_rmse_mean']} | "
            f"adaptive fraction={row['adaptive_fraction_mean']} | "
            f"first adaptation median={row['first_adaptation_s_median']} s | "
            f"outage-window RMSE={row['outage_window_rmse_mean']}"
        )
    report_lines.append("")
    report_lines.append(
        "Paired held-out position-RMSE difference (adaptive minus fixed; "
        "95% Student-t CI):"
    )
    for row in paired_rows:
        report_lines.append(
            f"{row['scenario']} | n={row['trials']} | "
            f"mean difference="
            f"{row['mean_position_rmse_difference_adaptive_minus_fixed']:+.6f} | "
            f"CI [{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}]"
        )
    step_adaptive = next(
        row
        for row in summary_rows
        if row["scenario"] == "Step"
        and row["filter"] == "RJSI-EKF adaptive-beta"
    )
    report_lines.append(
        "Step-scenario pre-change activation rate "
        f"(adaptation before t=10 s): "
        f"{step_adaptive['pre_first_step_adaptation_rate']:.3f}."
    )
    (OUT / "report.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
