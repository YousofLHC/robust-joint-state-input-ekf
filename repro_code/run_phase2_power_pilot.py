"""Exploratory paired pilot for Phase 2 sample-size estimation.

This runner is not a confirmatory evaluation and must not be used as evidence
for method superiority.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2, nct, t as student_t

from core import AEKFAug, N_STEPS, RJSIEKF, DT, input_rmse, position_rmse
from core import run_filter_with_status, simulate_plant, velocity_rmse


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "data"
PILOT_TRIALS = 50
PILOT_ENTROPY = 20261206
MIN_DWELL_STEPS = 80
N_CHANGES = 4
MAX_ABS_INPUT = 0.25
MIN_LEVEL_CHANGE = 0.10
QD = 0.005
BETA = 0.3
GAMMA = 2.5

CELLS = (
    ("full_gaussian", False, False),
    ("full_outlier", False, True),
    ("position_gaussian", True, False),
    ("position_outlier", True, True),
)

METHODS = ("RJSI-EKF-robust", "RJSI-EKF-Gaussian", "AEKF-AUG")


def _seed_value(sequence: np.random.SeedSequence) -> int:
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def generate_input_profile(seed: int) -> tuple[np.ndarray, list[int], list[float]]:
    rng = np.random.default_rng(seed)
    candidates = np.arange(MIN_DWELL_STEPS, N_STEPS - MIN_DWELL_STEPS)
    change_steps = None
    for _ in range(10000):
        proposed = np.sort(
            rng.choice(candidates, size=N_CHANGES, replace=False)
        )
        if (
            proposed[0] >= MIN_DWELL_STEPS
            and np.all(np.diff(proposed) >= MIN_DWELL_STEPS)
            and N_STEPS - proposed[-1] >= MIN_DWELL_STEPS
        ):
            change_steps = proposed.astype(int).tolist()
            break
    if change_steps is None:
        raise RuntimeError("Could not generate separated input change times")

    levels = [0.0]
    for _ in range(N_CHANGES):
        for _attempt in range(10000):
            level = float(rng.uniform(-MAX_ABS_INPUT, MAX_ABS_INPUT))
            if abs(level - levels[-1]) >= MIN_LEVEL_CHANGE:
                levels.append(level)
                break
        else:
            raise RuntimeError("Could not generate separated input levels")

    edges = [0, *change_steps, N_STEPS]
    values = np.empty(N_STEPS, dtype=float)
    for i, level in enumerate(levels):
        values[edges[i]:edges[i + 1]] = level
    return values, change_steps, levels


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _required_n(sd: float, delta: float, alpha: float, power: float) -> int:
    if not np.isfinite(sd) or sd < 0.0:
        raise ValueError(f"Pilot paired SD must be finite and nonnegative: {sd}")
    if sd == 0.0:
        return 2
    for n in range(2, 100001):
        df = n - 1
        critical = float(student_t.ppf(1.0 - alpha / 2.0, df))
        noncentrality = delta * np.sqrt(n) / sd
        achieved = float(
            nct.sf(critical, df, noncentrality)
            + nct.cdf(-critical, df, noncentrality)
        )
        if achieved >= power:
            return n
    raise RuntimeError("Required pilot-based sample size exceeds 100000")


def _finite_or_none(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def _power_rows(trial_rows: list[dict]) -> tuple[list[dict], dict]:
    power_rows = []
    blocked_cells = []
    alpha_cell = 0.05 / len(CELLS)
    effects = (0.02, 0.05, 0.10)

    for cell_name, _, _ in CELLS:
        by_method = {}
        for method in ("RJSI-EKF-robust", "RJSI-EKF-Gaussian"):
            by_method[method] = {
                row["replicate"]: row
                for row in trial_rows
                if row["cell"] == cell_name and row["method"] == method
            }
        paired = []
        failures = []
        for replicate in range(PILOT_TRIALS):
            robust = by_method["RJSI-EKF-robust"].get(replicate)
            gaussian = by_method["RJSI-EKF-Gaussian"].get(replicate)
            if (
                robust is None
                or gaussian is None
                or not robust["usable"]
                or not gaussian["usable"]
            ):
                failures.append(replicate)
                continue
            robust_rmse = float(robust["input_rmse"])
            gaussian_rmse = float(gaussian["input_rmse"])
            if robust_rmse <= 0.0 or gaussian_rmse <= 0.0:
                raise ValueError("Log-RMSE ratio requires positive RMSE values")
            paired.append(float(np.log(robust_rmse / gaussian_rmse)))

        if failures:
            blocked_cells.append(
                f"{cell_name}: failed or missing paired replicates {failures}"
            )
        values = np.asarray(paired, dtype=float)
        if len(values) < 2:
            power_rows.append({
                "cell": cell_name,
                "n_complete_pairs": int(len(values)),
                "failed_replicates": json.dumps(failures),
                "mean_log_ratio": None,
                "sd_log_ratio": None,
                "sd_ci95_low": None,
                "sd_ci95_high": None,
                "required_n_2pct": None,
                "required_n_5pct": None,
                "required_n_10pct": None,
            })
            continue

        n_pilot = len(values)
        sd = float(np.std(values, ddof=1))
        df = n_pilot - 1
        sd_ci_low = np.sqrt(df * sd**2 / chi2.ppf(0.975, df))
        sd_ci_high = np.sqrt(df * sd**2 / chi2.ppf(0.025, df))
        required = {
            effect: _required_n(
                sd=sd,
                delta=float(np.log1p(effect)),
                alpha=alpha_cell,
                power=0.80,
            )
            for effect in effects
        }
        power_rows.append({
            "cell": cell_name,
            "n_complete_pairs": int(n_pilot),
            "failed_replicates": json.dumps(failures),
            "mean_log_ratio": _finite_or_none(np.mean(values)),
            "sd_log_ratio": _finite_or_none(sd),
            "sd_ci95_low": _finite_or_none(sd_ci_low),
            "sd_ci95_high": _finite_or_none(sd_ci_high),
            "required_n_2pct": required[0.02],
            "required_n_5pct": required[0.05],
            "required_n_10pct": required[0.10],
        })

    power_ready = not blocked_cells and all(
        row["required_n_5pct"] is not None for row in power_rows
    )
    max_n = (
        max(row["required_n_5pct"] for row in power_rows)
        if power_ready else None
    )
    summary = {
        "status": "exploratory_power_pilot_only",
        "pilot_entropy": PILOT_ENTROPY,
        "pilot_replicates_per_cell": PILOT_TRIALS,
        "independent_unit": "randomized input-profile replicate",
        "primary_statistic": "log(input_RMSE_robust / input_RMSE_gaussian)",
        "minimum_relevant_relative_difference": 0.05,
        "alpha_family": 0.05,
        "number_of_primary_cell_contrasts": len(CELLS),
        "conservative_per_cell_alpha": alpha_cell,
        "target_power": 0.80,
        "power_ready": power_ready,
        "required_confirmatory_replicates_per_cell": max_n,
        "blocked_reasons": blocked_cells,
        "sensitivity_effects": list(effects),
        "cells": power_rows,
        "confirmatory_runs_authorized": False,
    }
    return power_rows, summary


def main() -> None:
    seed_rows = []
    replicate_streams = np.random.SeedSequence(PILOT_ENTROPY).spawn(PILOT_TRIALS)
    for replicate, replicate_sequence in enumerate(replicate_streams):
        child_streams = replicate_sequence.spawn(1 + len(CELLS))
        profile_seed = _seed_value(child_streams[0])
        _, change_steps, levels = generate_input_profile(profile_seed)
        for cell_index, (cell_name, pos_only, contaminated) in enumerate(CELLS):
            simulation_seed = _seed_value(child_streams[cell_index + 1])
            seed_rows.append({
                "replicate": replicate,
                "cell": cell_name,
                "profile_seed": profile_seed,
                "simulation_seed": simulation_seed,
                "pos_only": int(pos_only),
                "contaminated": int(contaminated),
                "change_steps": json.dumps(change_steps),
                "change_times_s": json.dumps(
                    [round(step * DT, 1) for step in change_steps]
                ),
                "input_levels_mps2": json.dumps(levels),
            })

    profile_seeds = {
        row["profile_seed"] for row in seed_rows
    }
    simulation_seeds = [
        row["simulation_seed"] for row in seed_rows
    ]
    if (
        len(profile_seeds) != PILOT_TRIALS
        or len(simulation_seeds) != len(set(simulation_seeds))
        or profile_seeds.intersection(simulation_seeds)
    ):
        raise RuntimeError("SeedSequence produced a duplicate seed")

    _write_csv(DATA_DIR / "phase2_power_pilot_seed_registry.csv", seed_rows)

    rows = []
    for cell_name, pos_only, contaminated in CELLS:
        for replicate in range(PILOT_TRIALS):
            seed_entry = next(
                row for row in seed_rows
                if row["cell"] == cell_name and row["replicate"] == replicate
            )
            profile_seed = int(seed_entry["profile_seed"])
            simulation_seed = int(seed_entry["simulation_seed"])
            d_arr, _, _ = generate_input_profile(profile_seed)
            channel = {"pos_only": pos_only}
            if contaminated:
                channel["contamination"] = (0.05, 8.0)
            data = simulate_plant(d_arr, seed=simulation_seed, channel=channel)

            for method in METHODS:
                if method == "RJSI-EKF-robust":
                    filt = RJSIEKF(
                        pos_only=pos_only, Qd=QD, beta=BETA, robust=True,
                        gamma=GAMMA, robust_mode="componentwise",
                    )
                elif method == "RJSI-EKF-Gaussian":
                    filt = RJSIEKF(
                        pos_only=pos_only, Qd=QD, beta=BETA, robust=False,
                        gamma=GAMMA, robust_mode="componentwise",
                    )
                else:
                    filt = AEKFAug(pos_only=pos_only, Qd=QD)

                result, diagnostics = run_filter_with_status(filt, data)
                usable = bool(diagnostics["usable"])
                row = {
                    "replicate": replicate,
                    "cell": cell_name,
                    "profile_seed": profile_seed,
                    "simulation_seed": simulation_seed,
                    "method": method,
                    "input_rmse": (
                        input_rmse(data["d_phys"], result["dhat"])
                        if usable and result.get("dhat") is not None else np.nan
                    ),
                    "position_rmse": (
                        position_rmse(data["x_hist"], result["xhat"])
                        if usable else np.nan
                    ),
                    "velocity_rmse": (
                        velocity_rmse(data["x_hist"], result["xhat"])
                        if usable else np.nan
                    ),
                    "status": diagnostics["status"],
                    "usable": int(usable),
                    "completed_steps": diagnostics["completed_steps"],
                    "failure_step": diagnostics["failure_step"],
                    "exception_type": diagnostics["exception_type"],
                    "exception_message": diagnostics["exception_message"],
                    "warning_log": diagnostics["warning_log"],
                }
                rows.append(row)

    _write_csv(DATA_DIR / "phase2_power_pilot_trials.csv", rows)
    power_rows, summary = _power_rows(rows)
    _write_csv(DATA_DIR / "phase2_power_pilot_power_by_cell.csv", power_rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "phase2_power_pilot_power.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
