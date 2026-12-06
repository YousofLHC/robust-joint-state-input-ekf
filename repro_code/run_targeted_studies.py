"""Run targeted beta-delay and joint input-covariance pathway studies."""
import csv
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import (
    MAIN_SCENARIOS,
    RJSIEKF,
    build_new_scenarios,
    build_scenarios,
    detection_delays,
    expected_step_changes,
    input_rmse,
    make_filter,
    position_rmse,
    run_filter_with_status,
    simulate_plant,
)
from scenarios3 import BATTERY3_ORDER, build_battery3


BASE_SEED = 20260719
QD = 0.005
BETA_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
BETA_TRIALS = 30
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

MAIN = build_scenarios()
MAIN.update(build_new_scenarios())
B3 = build_battery3()


def scenario_data(name, trial):
    """Return one deterministic shared-noise realization for all methods."""
    if name in B3:
        index = BATTERY3_ORDER.index(name)
        spec = B3[name]
        seed = BASE_SEED + 1000 * (400 + index) + trial
        channel = dict(spec["channel"])
        mask_builder = channel.pop("mask_builder", None)
        if mask_builder is not None:
            channel["miss"] = mask_builder(seed)
        return spec["d"], channel, seed

    seed = BASE_SEED + 1000 * MAIN_SCENARIOS.index(name) + trial
    d_arr, channel, _ = MAIN[name]
    return d_arr, dict(channel), seed


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"No results were produced for {path}")
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_beta_delay():
    rows = []
    for scenario in ("Step", "Abrupt"):
        for trial in range(BETA_TRIALS):
            d_arr, channel, seed = scenario_data(scenario, trial)
            data = simulate_plant(d_arr, seed=seed, channel=channel)
            for beta in BETA_GRID:
                filt = RJSIEKF(Qd=QD, beta=beta, robust=True)
                result, diagnostics = run_filter_with_status(filt, data)
                usable = diagnostics["usable"]
                delays = (
                    detection_delays(
                        d_arr, result["dhat"], reference=data["d_phys"]
                    )
                    if usable else []
                )
                row = {
                    "scenario": scenario,
                    "trial": trial,
                    "beta": beta,
                    "input_rmse": (
                        input_rmse(data["d_phys"], result["dhat"])
                        if usable else np.nan
                    ),
                    "trial_median_delay_s": (
                        float(np.median(delays)) if delays else np.nan
                    ),
                    "n_input_changes_detected": len(delays),
                    "n_input_changes_expected": expected_step_changes(d_arr),
                    "input_change_detection_rate": (
                        len(delays) / expected_step_changes(d_arr)
                        if expected_step_changes(d_arr) else np.nan
                    ),
                }
                row.update(diagnostics)
                rows.append(row)

    trials_path = os.path.join(RESULTS, "beta_delay_trials.csv")
    write_rows(trials_path, rows)
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["scenario", "beta"], sort=True).agg(
        n_trials=("input_rmse", "count"),
        n_trial_records=("trial", "nunique"),
        failed_trials=("usable", lambda x: int((~x.astype(bool)).sum())),
        median_input_rmse=("input_rmse", "median"),
        rmse_q25=("input_rmse", lambda x: x.quantile(0.25)),
        rmse_q75=("input_rmse", lambda x: x.quantile(0.75)),
        median_delay_s=("trial_median_delay_s", "median"),
        delay_q25_s=("trial_median_delay_s", lambda x: x.quantile(0.25)),
        delay_q75_s=("trial_median_delay_s", lambda x: x.quantile(0.75)),
        median_detected_changes=("n_input_changes_detected", "median"),
        median_detection_rate=("input_change_detection_rate", "median"),
    ).reset_index()
    summary.to_csv(
        os.path.join(RESULTS, "beta_delay_summary.csv"), index=False,
        float_format="%.6f",
    )
    print(f"Wrote {len(rows)} paired beta-delay trials to {trials_path}")
    print(summary.to_string(index=False))


PD_SCENARIOS = ("Step", "Abrupt", "NoSpeed-MS", "NoSpeed-Glitch5", "Outage-L4")


def _paired_summary(left, right):
    difference = left - right
    n = len(difference)
    mean_diff = float(difference.mean())
    if n > 1:
        sem = stats.sem(difference)
        ci = stats.t.interval(0.95, n - 1, loc=mean_diff, scale=sem)
        p_value = float(stats.ttest_rel(left, right).pvalue)
    else:
        ci = (np.nan, np.nan)
        p_value = np.nan
    return mean_diff, float(ci[0]), float(ci[1]), p_value


def run_pd_prediction_ablation():
    rows = []
    for scenario in PD_SCENARIOS:
        d_arr, channel, _ = scenario_data(scenario, 0)
        pos_only = bool(channel.get("pos_only", False))
        for trial in range(30):
            d_arr, channel, seed = scenario_data(scenario, trial)
            data = simulate_plant(d_arr, seed=seed, channel=channel)
            for method, pd_in_pred in (
                ("RJSI-EKF-PdOn", True),
                ("RJSI-EKF-PdOff", False),
            ):
                filt = RJSIEKF(
                    pos_only=pos_only, Qd=QD, beta=0.3, robust=True,
                    pd_in_pred=pd_in_pred,
                )
                result, diagnostics = run_filter_with_status(filt, data)
                usable = diagnostics["usable"]
                row = {
                    "scenario": scenario,
                    "trial": trial,
                    "method": method,
                    "pos_rmse": (
                        position_rmse(data["x_hist"], result["xhat"])
                        if usable else np.nan
                    ),
                    "in_rmse": (
                        input_rmse(data["d_phys"], result["dhat"])
                        if usable else np.nan
                    ),
                    "psd_fail": result["npsd_fail"],
                }
                row.update(diagnostics)
                rows.append(row)

            huber = make_filter("Huber-EKF", pos_only=pos_only)
            huber_result, diagnostics = run_filter_with_status(huber, data)
            row = {
                "scenario": scenario,
                "trial": trial,
                "method": "Huber-EKF",
                "pos_rmse": (
                    position_rmse(data["x_hist"], huber_result["xhat"])
                    if diagnostics["usable"] else np.nan
                ),
                "in_rmse": np.nan,
                "psd_fail": huber_result["npsd_fail"],
            }
            row.update(diagnostics)
            rows.append(row)

    trials_path = os.path.join(RESULTS, "pd_prediction_ablation_trials.csv")
    write_rows(trials_path, rows)
    frame = pd.DataFrame(rows)
    summary_rows = []
    for scenario in frame.scenario.drop_duplicates():
        group = frame[frame.scenario == scenario]
        on = group[group.method == "RJSI-EKF-PdOn"].set_index("trial")
        off = group[group.method == "RJSI-EKF-PdOff"].set_index("trial")
        huber = group[group.method == "Huber-EKF"].set_index("trial")
        for metric in ("pos_rmse", "in_rmse"):
            pairs = off[[metric]].join(
                on[[metric]], lsuffix="_off", rsuffix="_on"
            ).dropna()
            off_values = pairs[f"{metric}_off"]
            on_values = pairs[f"{metric}_on"]
            mean_diff, ci_lo, ci_hi, p_value = _paired_summary(
                off_values, on_values
            )
            if metric == "pos_rmse":
                huber_mean = float(huber[metric].mean())
                on_vs_huber = 100.0 * (huber_mean - float(on_values.mean())) / huber_mean
                off_vs_huber = 100.0 * (huber_mean - float(off_values.mean())) / huber_mean
            else:
                on_vs_huber = np.nan
                off_vs_huber = np.nan
            summary_rows.append({
                "scenario": scenario,
                "metric": metric,
                "n_trials": len(pairs),
                "pd_on_mean": float(on_values.mean()),
                "pd_off_mean": float(off_values.mean()),
                "off_minus_on_mean": mean_diff,
                "off_minus_on_95ci_low": ci_lo,
                "off_minus_on_95ci_high": ci_hi,
                "paired_t_p_unadjusted": p_value,
                "pd_on_improvement_vs_huber_pct": on_vs_huber,
                "pd_off_improvement_vs_huber_pct": off_vs_huber,
            })

    summary_path = os.path.join(RESULTS, "pd_prediction_ablation_summary.csv")
    pd.DataFrame(summary_rows).to_csv(
        summary_path, index=False, float_format="%.6g"
    )
    print(f"Wrote {len(rows)} paired process-covariance trials to {trials_path}")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    requested = set(sys.argv[1:]) or {"all"}
    allowed = {"all", "beta-delay", "pd-prediction"}
    unknown = requested - allowed
    if unknown:
        raise SystemExit(f"Unknown study selector(s): {', '.join(sorted(unknown))}")
    if "all" in requested or "beta-delay" in requested:
        run_beta_delay()
    if "all" in requested or "pd-prediction" in requested:
        run_pd_prediction_ablation()
