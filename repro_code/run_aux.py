"""Auxiliary studies: ablation factorial and sensitivity sweeps.

All use the same paired shared-noise protocol as the main study and the campaign
parameters Qd = 0.005, beta = 0.3.
"""
import os
import csv
import sys
import multiprocessing as mp
from core import (simulate_plant, position_rmse, velocity_rmse, input_rmse,
                  build_scenarios, build_new_scenarios, RJSIEKF,
                  run_filter_with_status)

BASE_SEED = 20260719
QD, BETA = 0.005, 0.3
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SCEN = build_scenarios()
SCEN.update(build_new_scenarios())   # ablation also covers the degraded regimes

# ---------------------------------- ablation -----------------------------------
# 4-component factorial (use_input x use_cross x robust x beta) over clean,
# contaminated, and sensing-degraded regimes. The S-family conditions are the
# ones in which the state-input cross-covariance is structurally necessary
# (with use_cross=0 and rank(HG)<m the input gain vanishes identically).
ABL_SCEN = [("Step", None), ("Sinusoid", None), ("Abrupt", None),
            ("PulseTrain", None), ("Abrupt", (0.10, 8.0)), ("Sinusoid", (0.10, 8.0)),
            ("NoSpeed", None), ("NoSpeed-Glitch", None),
            ("VelDrop-Glitch", None), ("MeasOutage", None)]
ABL_FLAGS = []  # (use_input, use_cross, robust, beta)
for ui in (True, False):
    for uc in (True, False):
        for rb in (True, False):
            for be in (0.3, 1.0):
                ABL_FLAGS.append((ui, uc, rb, be))


def run_abl_trial(args):
    cond, variant, trial = args
    sname, contam = ABL_SCEN[cond]
    d_arr, channel, _ = SCEN[sname]
    ui, uc, rb, be = ABL_FLAGS[variant]
    seed = BASE_SEED + 1000 * (300 + cond) + trial
    data = simulate_plant(d_arr, seed=seed, channel=channel, contamination=contam)
    fl = RJSIEKF(pos_only=channel.get("pos_only", False), Qd=QD, beta=be,
                  robust=rb, use_cross=uc, pd_in_pred=True, use_input=ui)
    res, diagnostics = run_filter_with_status(fl, data)
    row = {"scenario": sname, "cond": cond, "contam": contam is not None,
           "variant": variant, "trial": trial,
           "use_input": int(ui), "use_cross": int(uc), "robust": int(rb),
           "beta": be, "pos_rmse": float("nan"), "vel_rmse": float("nan"),
           "psd_fail": res["npsd_fail"]}
    row.update(diagnostics)
    if diagnostics["usable"]:
        row["pos_rmse"] = position_rmse(data["x_hist"], res["xhat"])
        row["vel_rmse"] = velocity_rmse(data["x_hist"], res["xhat"])
    if fl.estimates_input:
        row["in_rmse"] = (
            input_rmse(data["d_phys"], res["dhat"])
            if diagnostics["usable"] else float("nan")
        )
    return [row]


# --------------------------------- sensitivity ---------------------------------
SENS_SCEN = ["Step", "Sinusoid", "Abrupt", "NoSpeed-Glitch"]
BETA_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
QD_GRID = [1e-4, 1e-3, 5e-3, 1e-2, 5e-2]
GAMMA_GRID = [1.5, 2.0, 2.5, 3.0, 5.0]
EPS_GRID = [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4]


def run_sens_trial(args):
    which, sname, p1, p2, trial = args
    d_arr, channel, _ = SCEN[sname]
    seed = BASE_SEED + 1000 * (400 + SENS_SCEN.index(sname)) + trial
    data = simulate_plant(d_arr, seed=seed, channel=channel)
    kw = dict(Qd=QD, beta=BETA, robust=True,
              pos_only=channel.get("pos_only", False))
    if which == "beta":
        kw["beta"] = p1
    elif which == "qd":
        kw["Qd"] = p1
    elif which == "gamma":
        kw["gamma"] = p1
    fl = RJSIEKF(**kw)
    if which == "eps":
        import core
        old = core.EPS
        core.EPS = p1
        try:
            res, diagnostics = run_filter_with_status(fl, data)
        finally:
            core.EPS = old
    else:
        res, diagnostics = run_filter_with_status(fl, data)
    row = {"param": which, "scenario": sname, "value1": p1, "value2": p2,
           "trial": trial, "pos_rmse": float("nan"),
           "psd_fail": res["npsd_fail"]}
    row.update(diagnostics)
    if diagnostics["usable"]:
        row["pos_rmse"] = position_rmse(data["x_hist"], res["xhat"])
    if fl.estimates_input:
        row["in_rmse"] = (
            input_rmse(data["d_eff"], res["dhat"])
            if diagnostics["usable"] else float("nan")
        )
    return [row]


def run_all(job_list, fn, outname, fields):
    all_rows = []
    with mp.Pool(2) as pool:
        for i, rows in enumerate(pool.imap_unordered(fn, job_list, chunksize=4)):
            all_rows.extend(rows)
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(job_list)}", flush=True)
    out = os.path.join(RESULTS, outname)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print(f"wrote {len(all_rows)} rows -> {out}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"

    if what in ("all", "ablation"):
        jobs = []
        for cond in range(len(ABL_SCEN)):
            for v in range(len(ABL_FLAGS)):
                for j in range(30):
                    jobs.append((cond, v, j))
        run_all(jobs, run_abl_trial, "ablation_trials.csv",
                ["scenario", "cond", "contam", "variant", "trial", "use_input",
                 "use_cross", "robust", "beta", "status", "completed",
                 "diverged", "failure_step", "exception_type",
                 "exception_message", "nonfinite_state", "nonfinite_input",
                 "chol_failure", "psd_violation", "condition_warning",
                 "warning_log", "max_condition_number", "completed_steps",
                 "usable", "pos_rmse", "vel_rmse", "in_rmse", "psd_fail"])

    if what in ("all", "sens"):
        jobs = []
        for s in SENS_SCEN:
            for b in BETA_GRID:
                for j in range(20):
                    jobs.append(("beta", s, b, None, j))
            for q in QD_GRID:
                for j in range(20):
                    jobs.append(("qd", s, q, None, j))
            for dl in GAMMA_GRID:
                for j in range(20):
                    jobs.append(("gamma", s, dl, None, j))
            for ep in EPS_GRID:
                for j in range(20):
                    jobs.append(("eps", s, ep, None, j))
        run_all(jobs, run_sens_trial, "sens_trials.csv",
                ["param", "scenario", "value1", "value2", "trial",
                 "status", "completed", "diverged", "failure_step",
                 "exception_type", "exception_message", "nonfinite_state",
                 "nonfinite_input", "chol_failure", "psd_violation",
                 "condition_warning", "warning_log", "max_condition_number",
                 "completed_steps", "usable", "pos_rmse", "in_rmse",
                 "psd_fail"])
