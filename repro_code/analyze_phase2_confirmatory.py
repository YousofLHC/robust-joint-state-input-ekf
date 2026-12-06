"""Analyze completed Phase 2 confirmatory trial rows without rerunning filters."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
from scipy.stats import t as student_t

from run_phase2_power_pilot import CELLS


ROOT = Path(__file__).resolve().parent
TRIALS_PATH = ROOT.parent / "data" / "phase2_confirmatory_trials.csv"
OUTPUT_PATH = ROOT.parent / "data" / "phase2_confirmatory" / "analysis.json"
ROBUST = "RJSI-EKF-robust"
GAUSSIAN = "RJSI-EKF-Gaussian"
DESCRIPTIVE = "AEKF-AUG"
EXPECTED_METHODS = (ROBUST, GAUSSIAN, DESCRIPTIVE)
METRICS = ("input_rmse", "position_rmse", "velocity_rmse")


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    values = [float(value) for value in p_values]
    if any(not np.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
        raise ValueError("p-values must be finite values in [0, 1]")
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [0.0] * len(values)
    running_max = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running_max = max(running_max, (count - rank) * values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def _float_or_none(value: object) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _is_usable(row: dict) -> bool:
    return row.get("status") == "completed" and str(row.get("usable")) in ("1", "True", "true")


def _paired_log_ratios(
    rows_by_cell: dict[str, dict[int, dict[str, dict]]],
    cell: str,
    metric: str,
) -> tuple[np.ndarray, list[int]]:
    ratios = []
    failed_replicates = []
    by_replicate = rows_by_cell[cell]
    for replicate, methods in sorted(by_replicate.items()):
        robust = methods.get(ROBUST)
        gaussian = methods.get(GAUSSIAN)
        if (
            robust is None
            or gaussian is None
            or not _is_usable(robust)
            or not _is_usable(gaussian)
        ):
            failed_replicates.append(replicate)
            continue
        robust_value = _float_or_none(robust.get(metric))
        gaussian_value = _float_or_none(gaussian.get(metric))
        if (
            robust_value is None
            or gaussian_value is None
            or robust_value <= 0.0
            or gaussian_value <= 0.0
        ):
            failed_replicates.append(replicate)
            continue
        ratios.append(math.log(robust_value) - math.log(gaussian_value))
    return np.asarray(ratios, dtype=float), failed_replicates


def _mean_test(values: np.ndarray, null: float, alternative: str) -> dict:
    if len(values) < 2:
        mean_log_ratio = float(np.mean(values))
        geometric_ratio = _exp_or_none(mean_log_ratio)
        return {
            "n": int(len(values)),
            "mean": None,
            "sd": None,
            "t": None,
            "p": None,
        }
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    if sd == 0.0:
        if mean == null:
            statistic = 0.0
            p_value = 1.0
        else:
            statistic = None
            p_value = 0.0
    else:
        statistic = (mean - null) / (sd / math.sqrt(len(values)))
        df = len(values) - 1
        if alternative == "two-sided":
            p_value = 2.0 * float(student_t.sf(abs(statistic), df))
        elif alternative == "less":
            p_value = float(student_t.cdf(statistic, df))
        elif alternative == "greater":
            p_value = float(student_t.sf(statistic, df))
        else:
            raise ValueError(f"Unknown alternative: {alternative}")
    return {
        "n": int(len(values)),
        "mean": mean,
        "sd": sd,
        "t": float(statistic) if statistic is not None else None,
        "p": min(1.0, float(p_value)),
    }


def _interval(values: np.ndarray, confidence: float) -> list[float] | None:
    if len(values) < 2:
        return None
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    if sd == 0.0:
        return [mean, mean]
    alpha = 1.0 - confidence
    half_width = float(
        student_t.ppf(1.0 - alpha / 2.0, len(values) - 1)
        * sd / math.sqrt(len(values))
    )
    return [mean - half_width, mean + half_width]


def _describe(values: np.ndarray) -> dict:
    if len(values) == 0:
        return {
            "n": 0,
            "mean_log_ratio": None,
            "sd_log_ratio": None,
            "median_log_ratio": None,
            "quantiles_log_ratio": None,
            "geometric_rmse_ratio": None,
            "geometric_rmse_ratio_representable": None,
        }
    mean_log_ratio = float(np.mean(values))
    geometric_ratio = _exp_or_none(mean_log_ratio)
    return {
        "n": int(len(values)),
        "mean_log_ratio": mean_log_ratio,
        "sd_log_ratio": (
            float(np.std(values, ddof=1)) if len(values) > 1 else None
        ),
        "median_log_ratio": float(np.median(values)),
        "quantiles_log_ratio": {
            "q025": float(np.quantile(values, 0.025)),
            "q25": float(np.quantile(values, 0.25)),
            "q75": float(np.quantile(values, 0.75)),
            "q975": float(np.quantile(values, 0.975)),
        },
        "geometric_rmse_ratio": geometric_ratio,
        "geometric_rmse_ratio_representable": geometric_ratio is not None,
    }


def _exp_or_none(value: float) -> float | None:
    if value > math.log(sys.float_info.max):
        return None
    try:
        result = math.exp(value)
    except OverflowError:
        return None
    return result if result > 0.0 else None


def _unique_trial_rows(rows: list[dict]) -> None:
    keys = [
        (row["cell"], int(row["replicate"]), row["method"])
        for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate cell/replicate/method rows in trial results")


def analyze_trials(
    rows: list[dict],
    expected_replicates: int | None = None,
) -> dict:
    _unique_trial_rows(rows)
    cell_names = [cell[0] for cell in CELLS]
    rows_by_cell: dict[str, dict[int, dict[str, dict]]] = {
        name: {} for name in cell_names
    }
    for row in rows:
        if row["cell"] not in rows_by_cell:
            raise ValueError(f"Unknown cell in trial results: {row['cell']}")
        replicate = int(row["replicate"])
        methods = rows_by_cell[row["cell"]].setdefault(replicate, {})
        if row["method"] in methods:
            raise ValueError("Duplicate method row within a replicate")
        methods[row["method"]] = row

    alpha_family = 0.05
    alpha_primary = alpha_family / len(cell_names)
    effect_margin = math.log(1.05)
    primary = []
    secondary = []
    descriptive = []
    missing_trial_rows = []

    for cell in cell_names:
        replicate_rows = rows_by_cell[cell]
        expected_ids = (
            set(range(expected_replicates))
            if expected_replicates is not None
            else set(replicate_rows)
        )
        observed_ids = set(replicate_rows)
        missing_ids = sorted(expected_ids - observed_ids)
        unexpected_ids = sorted(observed_ids - expected_ids)
        if unexpected_ids:
            raise ValueError(f"Unexpected replicate IDs in {cell}: {unexpected_ids[:5]}")
        for replicate in sorted(expected_ids):
            methods = replicate_rows.get(replicate, {})
            for method in EXPECTED_METHODS:
                if method not in methods:
                    missing_trial_rows.append({
                        "cell": cell,
                        "replicate": replicate,
                        "method": method,
                    })

        primary_values, failed_primary = _paired_log_ratios(
            rows_by_cell, cell, "input_rmse"
        )
        # _paired_log_ratios sees rows present in the file; missing registered
        # IDs are separately treated as incomplete rather than successful pairs.
        n_expected = expected_replicates or len(replicate_rows)
        complete_campaign = (
            not missing_ids
            and len(primary_values) == n_expected
            and not failed_primary
        )
        primary_test = _mean_test(primary_values, 0.0, "two-sided")
        primary_ci = _interval(primary_values, 1.0 - alpha_primary)
        ni_test = _mean_test(primary_values, effect_margin, "less")
        ni_upper = None
        if len(primary_values) >= 2:
            mean = float(np.mean(primary_values))
            sd = float(np.std(primary_values, ddof=1))
            if sd == 0.0:
                ni_upper = mean
            else:
                ni_upper = mean + float(
                    student_t.ppf(1.0 - alpha_primary, len(primary_values) - 1)
                    * sd / math.sqrt(len(primary_values))
                )

        if not complete_campaign:
            primary_test["p"] = None
            primary_test["t"] = None
            primary_ci = None
            ni_test["p"] = None
            ni_test["t"] = None
            ni_upper = None

        gaussian_cell = cell.endswith("_gaussian")
        equivalence = None
        if gaussian_cell:
            lower_test = _mean_test(primary_values, -effect_margin, "greater")
            upper_test = _mean_test(primary_values, effect_margin, "less")
            if not complete_campaign:
                lower_test["p"] = None
                upper_test["p"] = None
            ci90 = _interval(primary_values, 0.90) if complete_campaign else None
            equivalence = {
                "lower_bound_test_p": lower_test["p"],
                "upper_bound_test_p": upper_test["p"],
                "tost_p": (
                    max(lower_test["p"], upper_test["p"])
                    if lower_test["p"] is not None
                    and upper_test["p"] is not None else None
                ),
                "ci90_log_ratio": ci90,
                "ci90_ratio": (
                    [_exp_or_none(value) for value in ci90]
                    if ci90 is not None else None
                ),
            }

        primary.append({
            "cell": cell,
            "status": (
                "complete"
                if complete_campaign
                else "inconclusive_failures"
                if failed_primary
                else "incomplete"
            ),
            "expected_replicates": n_expected,
            "observed_replicates": len(replicate_rows),
            "missing_replicates": missing_ids,
            "failed_primary_replicates": failed_primary,
            "complete_pair_descriptive": _describe(primary_values),
            "superiority_test": primary_test,
            "superiority_ci_log_ratio_bonferroni": primary_ci,
            "superiority_ci_ratio_bonferroni": (
                [_exp_or_none(value) for value in primary_ci]
                if primary_ci is not None else None
            ),
            "noninferiority_test": ni_test,
            "noninferiority_upper_log_ratio_bonferroni": ni_upper,
            "noninferiority_upper_ratio_bonferroni": (
                _exp_or_none(ni_upper) if ni_upper is not None else None
            ),
            "equivalence": equivalence,
        })

        for metric in ("position_rmse", "velocity_rmse"):
            values, failures = _paired_log_ratios(rows_by_cell, cell, metric)
            test = _mean_test(values, 0.0, "two-sided")
            endpoint_complete = (
                not missing_ids
                and len(values) == n_expected
                and not failures
            )
            if not endpoint_complete:
                test["p"] = None
                test["t"] = None
            ci95 = _interval(values, 0.95) if endpoint_complete else None
            secondary.append({
                "cell": cell,
                "metric": metric,
                "status": "complete" if endpoint_complete else (
                    "inconclusive_failures" if failures else "incomplete"
                ),
                "failed_replicates": failures,
                "descriptive": _describe(values),
                "ci95_log_ratio": ci95,
                "ci95_ratio": (
                    [_exp_or_none(value) for value in ci95]
                    if ci95 is not None else None
                ),
                "test": test,
            })

        descriptive_rows = [
            row for methods in replicate_rows.values()
            if (row := methods.get(DESCRIPTIVE)) is not None
        ]
        for metric in METRICS:
            values = [
                value for row in descriptive_rows
                if _is_usable(row)
                and (value := _float_or_none(row.get(metric))) is not None
            ]
            descriptive.append({
                "cell": cell,
                "method": DESCRIPTIVE,
                "metric": metric,
                "n_usable": len(values),
                "mean": float(np.mean(values)) if values else None,
                "sd": (
                    float(np.std(values, ddof=1)) if len(values) > 1 else None
                ),
                "failed_runs": sum(
                    1 for row in descriptive_rows if not _is_usable(row)
                ),
            })

    primary_p = [
        item["superiority_test"]["p"] for item in primary
    ]
    primary_adjusted = holm_adjust([
        1.0 if value is None else value for value in primary_p
    ])
    ni_p = [item["noninferiority_test"]["p"] for item in primary]
    ni_adjusted = holm_adjust([
        1.0 if value is None else value for value in ni_p
    ])
    gaussian_equivalence_indices = [
        index for index, item in enumerate(primary)
        if item["equivalence"] is not None
    ]
    equivalence_p = [
        primary[index]["equivalence"]["tost_p"]
        for index in gaussian_equivalence_indices
    ]
    equivalence_adjusted = holm_adjust([
        1.0 if value is None else value for value in equivalence_p
    ])
    for index, adjusted in enumerate(primary_adjusted):
        primary[index]["superiority_test"]["p_holm"] = adjusted
    for index, adjusted in enumerate(ni_adjusted):
        primary[index]["noninferiority_test"]["p_holm"] = adjusted
    for index, adjusted in zip(gaussian_equivalence_indices, equivalence_adjusted):
        primary[index]["equivalence"]["tost_p_holm"] = adjusted

    secondary_p = [item["test"]["p"] for item in secondary]
    secondary_adjusted = holm_adjust([
        1.0 if value is None else value for value in secondary_p
    ])
    for item, adjusted in zip(secondary, secondary_adjusted):
        item["test"]["p_holm"] = adjusted

    return {
        "status": (
            "incomplete"
            if missing_trial_rows
            else "complete"
            if all(item["status"] == "complete" for item in primary)
            else "complete_with_failures"
        ),
        "missing_trial_rows": missing_trial_rows,
        "primary_endpoint": "input_rmse",
        "log_ratio_definition": "log(RMSE_robust / RMSE_gaussian)",
        "alpha_family": alpha_family,
        "primary": primary,
        "secondary": secondary,
        "descriptive_aekf_aug": descriptive,
    }


def read_trials(path: Path = TRIALS_PATH) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=TRIALS_PATH)
    parser.add_argument("--expected-replicates", type=int, default=2566)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    result = analyze_trials(
        read_trials(args.trials),
        expected_replicates=args.expected_replicates,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
