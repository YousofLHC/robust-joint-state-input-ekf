"""Recompute Phase 2 primary t-test tails without double-precision underflow.

This is a post-run numerical audit of p-value serialization. It does not alter
the preregistered estimator, endpoint, or analysis decisions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import mpmath as mp
import numpy as np


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
TRIALS_PATH = REPO_ROOT / "data" / "phase2_confirmatory_trials.csv"
OUTPUT_PATH = (
    REPO_ROOT / "data" / "phase2_confirmatory" / "primary_pvalue_audit.json"
)
CELLS = (
    "full_gaussian",
    "full_outlier",
    "position_gaussian",
    "position_outlier",
)


def _two_sided_t_pvalue(t_statistic: mp.mpf, degrees_freedom: int) -> mp.mpf:
    nu = mp.mpf(degrees_freedom)
    x = nu / (nu + t_statistic * t_statistic)
    return mp.betainc(nu / 2, mp.mpf("0.5"), 0, x, regularized=True)


def _one_sided_t_pvalue(
    t_statistic: mp.mpf,
    degrees_freedom: int,
    alternative: str,
) -> mp.mpf:
    two_sided = _two_sided_t_pvalue(t_statistic, degrees_freedom)
    if alternative == "less":
        return two_sided / 2 if t_statistic < 0 else 1 - two_sided / 2
    if alternative == "greater":
        return two_sided / 2 if t_statistic > 0 else 1 - two_sided / 2
    raise ValueError(f"Unknown alternative: {alternative}")


def _holm(values: list[mp.mpf]) -> list[mp.mpf]:
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [mp.mpf(0)] * len(values)
    running_max = mp.mpf(0)
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(values) - rank) * values[index])
        adjusted[index] = min(mp.mpf(1), running_max)
    return adjusted


def _load_primary_log_ratios() -> dict[str, np.ndarray]:
    grouped: dict[str, dict[int, dict[str, dict]]] = {
        cell: defaultdict(dict) for cell in CELLS
    }
    with TRIALS_PATH.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["cell"] not in grouped:
                raise ValueError(f"Unexpected cell: {row['cell']}")
            grouped[row["cell"]][int(row["replicate"])][row["method"]] = row

    output = {}
    for cell, replicates in grouped.items():
        if len(replicates) != 2566:
            raise ValueError(f"Expected 2,566 replicates in {cell}")
        values = []
        for methods in replicates.values():
            if (
                set(methods) != {
                    "RJSI-EKF-robust",
                    "RJSI-EKF-Gaussian",
                    "AEKF-AUG",
                }
                or any(row["status"] != "completed" for row in methods.values())
            ):
                raise ValueError(f"Incomplete or failed replicate in {cell}")
            robust = float(methods["RJSI-EKF-robust"]["input_rmse"])
            gaussian = float(methods["RJSI-EKF-Gaussian"]["input_rmse"])
            values.append(math.log(robust) - math.log(gaussian))
        output[cell] = np.asarray(values, dtype=float)
    return output


def main() -> None:
    mp.mp.dps = 100
    delta = mp.log(mp.mpf("1.05"))
    results = []
    primary_p = []
    noninferiority_p = []
    equivalence_indices = []
    equivalence_p = []

    for cell, values in _load_primary_log_ratios().items():
        n = len(values)
        df = n - 1
        mean = mp.mpf(float(np.mean(values)))
        sd = mp.mpf(float(np.std(values, ddof=1)))
        standard_error = sd / mp.sqrt(n)
        t_superiority = mean / standard_error
        p_superiority = _two_sided_t_pvalue(t_superiority, df)
        t_noninferiority = (mean - delta) / standard_error
        p_noninferiority = _one_sided_t_pvalue(
            t_noninferiority, df, "less"
        )

        equivalence = None
        if cell.endswith("_gaussian"):
            t_lower = (mean + delta) / standard_error
            t_upper = (mean - delta) / standard_error
            p_lower = _one_sided_t_pvalue(t_lower, df, "greater")
            p_upper = _one_sided_t_pvalue(t_upper, df, "less")
            p_tost = max(p_lower, p_upper)
            equivalence = {
                "lower_bound_p": mp.nstr(p_lower, 30),
                "upper_bound_p": mp.nstr(p_upper, 30),
                "tost_p": mp.nstr(p_tost, 30),
            }
            equivalence_indices.append(len(results))
            equivalence_p.append(p_tost)

        primary_p.append(p_superiority)
        noninferiority_p.append(p_noninferiority)
        results.append({
            "cell": cell,
            "n": n,
            "mean_log_ratio": mp.nstr(mean, 18),
            "sd_log_ratio": mp.nstr(sd, 18),
            "t_superiority": mp.nstr(t_superiority, 18),
            "superiority_p_two_sided": mp.nstr(p_superiority, 30),
            "noninferiority_p_one_sided": mp.nstr(p_noninferiority, 30),
            "equivalence_tost": equivalence,
        })

    primary_adjusted = _holm(primary_p)
    ni_adjusted = _holm(noninferiority_p)
    equivalence_adjusted = _holm(equivalence_p)
    for index, result in enumerate(results):
        result["superiority_p_holm"] = mp.nstr(primary_adjusted[index], 30)
        result["noninferiority_p_holm"] = mp.nstr(ni_adjusted[index], 30)
    for index, adjusted in zip(equivalence_indices, equivalence_adjusted):
        results[index]["equivalence_tost"]["tost_p_holm"] = mp.nstr(
            adjusted, 30
        )

    payload = {
        "status": "post_run_high_precision_pvalue_audit",
        "method": "regularized incomplete-beta identity for Student-t tails",
        "precision_decimal_digits": mp.mp.dps,
        "source_trials_sha256": hashlib.sha256(
            TRIALS_PATH.read_bytes()
        ).hexdigest(),
        "cells": results,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": payload["status"],
        "output": str(OUTPUT_PATH),
        "cells": results,
    }, indent=2))


if __name__ == "__main__":
    main()
