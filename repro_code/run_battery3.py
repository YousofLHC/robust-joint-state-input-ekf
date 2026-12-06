"""Scenario set 3 runner: 33 scenario points x {30,40} paired trials x nine methods.

Same shared-noise pairing protocol as scenario sets 1/2 (all filters see the same
trajectory, the same noise, the same corrupted measurement sequence, the same
dropout/outage masks within a trial). Family-E dropout masks are redrawn per
trial. Adds an outage-window position metric for families D and X.
"""
import numpy as np
import os
import csv
import sys
import multiprocessing as mp
from core import (simulate_plant, position_rmse, velocity_rmse, input_rmse,
                  detection_delays, sinusoid_lag_amp, input_coverage, make_filter,
                  is_step_profile, run_filter_with_status,
                  trajectory_for_output, expected_step_changes,
                  N_STEPS, DT)
from scenarios3 import build_battery3, BATTERY3_ORDER

BASE_SEED = 20260719
QD, BETA = 0.005, 0.3          # selected during Step pilot; held fixed for this campaign

METHODS = ["RJSI-EKF", "EKF", "UKF", "SR-UKF",
           "Huber-EKF", "MCEKF", "AEKF-AUG", "TS-UMV", "M-UIEKF"]

SCEN = build_battery3()
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TRAJ = os.path.join(RESULTS, "trajs_b3")
os.makedirs(TRAJ, exist_ok=True)


def _window_rmse(x_hist, xh, windows):
    """Position RMSE restricted to [(t0,t1) windows (seconds, time grid of
    state rows r: t = r*DT)."""
    rows = []
    for (t0, t1) in windows:
        r0, r1 = int(round(t0 / DT)), int(round(t1 / DT))
        rows.extend(range(max(1, r0), min(N_STEPS + 1, r1)))
    rows = np.asarray(rows)
    err = x_hist[rows, :2] - xh[rows, :2]
    return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))


def run_trial(args):
    scen_name, trial = args
    spec = SCEN[scen_name]
    channel = dict(spec["channel"])
    mb = channel.pop("mask_builder", None)
    seed = BASE_SEED + 1000 * (400 + BATTERY3_ORDER.index(scen_name)) + trial
    if mb is not None:
        channel["miss"] = mb(seed)
    pos_only = channel.get("pos_only", False)
    d_arr = spec["d"]
    data = simulate_plant(d_arr, seed=seed, channel=channel)
    rows = []
    traj_out = {}
    for mname in METHODS:
        fl = make_filter(mname, pos_only=pos_only, qd=QD, beta=BETA)
        res, diagnostics = run_filter_with_status(fl, data)
        row = {"scenario": scen_name, "family": spec["family"],
               "severity": spec["sev"], "trial": trial, "method": mname,
               "pos_rmse": np.nan, "vel_rmse": np.nan,
               "psd_fail": res["npsd_fail"], "min_eig": res["min_eig"],
               "estimates_input": int(fl.estimates_input)}
        row.update(diagnostics)
        if diagnostics["usable"]:
            row["pos_rmse"] = position_rmse(data["x_hist"], res["xhat"])
            row["vel_rmse"] = velocity_rmse(data["x_hist"], res["xhat"])
        if spec["out_windows"]:
            row["out_rmse"] = (
                _window_rmse(data["x_hist"], res["xhat"], spec["out_windows"])
                if diagnostics["usable"] else np.nan
            )
        if fl.estimates_input:
            row.update({"in_rmse": np.nan, "delay_med": np.nan,
                        "delay_mean": np.nan, "n_changes": 0,
                        "n_changes_expected": (
                            expected_step_changes(d_arr)
                            if is_step_profile(d_arr) else 0
                        ),
                        "detection_rate": np.nan,
                        "plateau_mean": np.nan, "lag_s": np.nan,
                        "amp_ratio": np.nan, "in_cov95": np.nan})
            if not diagnostics["usable"]:
                rows.append(row)
                if trial == 0:
                    traj_out[mname] = trajectory_for_output(res, diagnostics)
                continue
            dh = res["dhat"]
            row["in_rmse"] = input_rmse(data["d_phys"], dh)
            dl = (detection_delays(np.asarray(d_arr), dh,
                                   reference=data["d_phys"])
                  if is_step_profile(d_arr) else [])
            if dl:
                row["delay_med"] = float(np.median(dl))
                row["delay_mean"] = float(np.mean(dl))
                row["n_changes"] = len(dl)
            if row["n_changes_expected"]:
                row["detection_rate"] = (
                    row["n_changes"] / row["n_changes_expected"]
                )
            if spec["plateau"]:
                ratios = []
                for (t0, t1, _) in spec["plateau"]:
                    i0, i1 = int(t0 / DT), int(t1 / DT)
                    ratios.append(float(np.mean(dh[i0 + 1:i1 + 1]) /
                                        np.mean(data["d_phys"][i0:i1])))
                row["plateau_mean"] = float(np.mean(ratios))
            if spec["lag"]:
                lag, amp = sinusoid_lag_amp(data["d_phys"], dh)
                row["lag_s"] = lag * DT
                row["amp_ratio"] = amp
            if "Pd" in res:
                row["in_cov95"] = input_coverage(data["d_phys"], dh, res["Pd"])
        rows.append(row)
        if trial == 0:
            traj_out[mname] = trajectory_for_output(res, diagnostics)
    if trial == 0:
        np.savez_compressed(
            os.path.join(TRAJ, f"{scen_name}.npz"),
            x_true=data["x_hist"], y=data["y"], d_eff=data["d_eff"],
            d_phys=data["d_phys"],
            **{f"traj_{m}": traj_out[m]["xhat"] for m in METHODS},
            **{f"dhat_{m}": (traj_out[m]["dhat"] if traj_out[m]["dhat"] is not None
                             else np.zeros(0)) for m in METHODS},
            **{f"Pd_{m}": (traj_out[m]["Pd"] if traj_out[m]["Pd"] is not None
                           else np.zeros(0)) for m in METHODS})
    return rows


def main():
    i0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    i1 = int(sys.argv[2]) if len(sys.argv) > 2 else len(BATTERY3_ORDER)
    names = BATTERY3_ORDER[i0:i1]
    jobs = [(s, t) for s in names for t in range(SCEN[s]["n_trials"])]

    all_rows = []
    nproc = min(4, os.cpu_count() or 2)
    with mp.Pool(nproc) as pool:
        for i, rows in enumerate(pool.imap_unordered(run_trial, jobs, chunksize=4)):
            all_rows.extend(rows)
            if (i + 1) % 60 == 0:
                print(f"  {i+1}/{len(jobs)} trials done", flush=True)

    fields = ["scenario", "family", "severity", "trial", "method", "estimates_input",
              "status", "completed", "diverged", "failure_step", "exception_type",
              "exception_message", "nonfinite_state", "nonfinite_input",
              "chol_failure", "psd_violation", "condition_warning", "warning_log",
              "max_condition_number", "completed_steps", "usable",
              "pos_rmse", "vel_rmse", "in_rmse", "out_rmse", "delay_med",
              "delay_mean", "n_changes", "n_changes_expected", "detection_rate",
              "plateau_mean", "lag_s", "amp_ratio",
              "in_cov95", "psd_fail", "min_eig"]
    out = os.path.join(RESULTS, f"battery3_trials_{i0}_{i1}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print(f"wrote {len(all_rows)} rows -> {out}")


if __name__ == "__main__":
    main()
